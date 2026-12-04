"""Frozen V7.4 E3/E4 experiment primitives and resumable serial trainer."""
from __future__ import annotations

from collections import deque
import hashlib
import gzip
import json
import os
from pathlib import Path
import random
import shutil
import sqlite3
import time
import zipfile
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from third_party.AlphaZero_Gomoku.game import Board
from .v5_training import _load_game_samples, _run_game, _save_game, augment_reference_data
from .v5_reference import ReferencePolicyValueNet

BOARD_SIZE = 9
N_IN_ROW = 5
SIMULATIONS = 400
C_PUCT = 5.0
BASE_SEED = 590502
E4_OPENING_SEED = 740400
EVAL_OPENING_SEED = 740401
E4_INITIAL_STATE_SHA256 = "e9a44473fe788d095bb72210f9093ff60ede59dcc8e107a55708fd90917c118d"
V6_9_CONFIG_SHA256 = "ed39282807bc1d6a681ffa3afdeb4452587d117b29b18d372e06cb98c079d660"


class ReferenceNetwork(nn.Module):
    """Original 32/64/128 CNN with unchanged policy/value heads."""
    def __init__(self, board_size: int = BOARD_SIZE):
        super().__init__()
        self.board_size = board_size
        self.conv1 = nn.Conv2d(4, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.act_conv1 = nn.Conv2d(128, 4, kernel_size=1)
        self.act_fc1 = nn.Linear(4 * board_size * board_size, board_size * board_size)
        self.val_conv1 = nn.Conv2d(128, 2, kernel_size=1)
        self.val_fc1 = nn.Linear(2 * board_size * board_size, 64)
        self.val_fc2 = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        policy = F.relu(self.act_conv1(x)).flatten(1)
        policy = F.log_softmax(self.act_fc1(policy), dim=1)
        value = F.relu(self.val_conv1(x)).flatten(1)
        value = F.relu(self.val_fc1(value))
        return policy, torch.tanh(self.val_fc2(value))


class ResidualBlock(nn.Module):
    def __init__(self, channels: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = F.relu(self.conv1(x))
        residual = self.conv2(residual)
        return F.relu(x + residual)


class SmallResNet(nn.Module):
    """64-channel stem, three residual blocks, reference policy/value heads."""
    def __init__(self, board_size: int = BOARD_SIZE):
        super().__init__()
        self.board_size = board_size
        self.stem = nn.Conv2d(4, 64, kernel_size=3, padding=1, bias=True)
        self.blocks = nn.Sequential(*(ResidualBlock(64) for _ in range(3)))
        self.act_conv1 = nn.Conv2d(64, 4, kernel_size=1)
        self.act_fc1 = nn.Linear(4 * board_size * board_size, board_size * board_size)
        self.val_conv1 = nn.Conv2d(64, 2, kernel_size=1)
        self.val_fc1 = nn.Linear(2 * board_size * board_size, 64)
        self.val_fc2 = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.blocks(F.relu(self.stem(x)))
        policy = F.relu(self.act_conv1(x)).flatten(1)
        policy = F.log_softmax(self.act_fc1(policy), dim=1)
        value = F.relu(self.val_conv1(x)).flatten(1)
        value = F.relu(self.val_fc1(value))
        return policy, torch.tanh(self.val_fc2(value))


class V74PolicyValue:
    """Adapter compatible with the frozen reference self-play and match engine."""
    def __init__(self, architecture: str, board_size: int = BOARD_SIZE, seed: int | None = None):
        self.board_size = int(board_size)
        self.architecture = architecture
        net_type = ReferenceNetwork if architecture == "cnn32_64_128" else SmallResNet
        if architecture not in {"cnn32_64_128", "resnet64x3"}:
            raise ValueError(f"unknown architecture {architecture}")
        if seed is None:
            self.network = net_type(self.board_size)
        else:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed))
                self.network = net_type(self.board_size)
        self.optimizer = torch.optim.Adam(self.network.parameters(), weight_decay=1e-4)
        self.last_policy_loss = 0.0
        self.last_value_loss = 0.0

    def policy_value_fn(self, board: Board):
        legal = board.availables
        state = np.ascontiguousarray(board.current_state().reshape(1, 4, self.board_size, self.board_size))
        with torch.inference_mode():
            log_probs, value = self.network(torch.from_numpy(state).float())
            probs = torch.exp(log_probs[0]).cpu().numpy()
            val = float(value[0, 0].cpu().item())
        return zip(legal, probs[legal]), val

    def policy_value(self, state_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with torch.inference_mode():
            log_probs, values = self.network(torch.as_tensor(state_batch, dtype=torch.float32))
            return torch.exp(log_probs).cpu().numpy(), values.cpu().numpy()

    def train_step(self, state_batch: np.ndarray, mcts_probs: np.ndarray,
                   winner_batch: np.ndarray, lr: float) -> tuple[float, float]:
        states = torch.as_tensor(np.asarray(state_batch), dtype=torch.float32)
        targets = torch.as_tensor(np.asarray(mcts_probs), dtype=torch.float32)
        winners = torch.as_tensor(np.asarray(winner_batch), dtype=torch.float32)
        self.optimizer.zero_grad(set_to_none=True)
        for group in self.optimizer.param_groups:
            group["lr"] = float(lr)
        log_probs, values = self.network(states)
        value_loss = F.mse_loss(values.view(-1), winners)
        policy_loss = -torch.mean(torch.sum(targets * log_probs, dim=1))
        loss = value_loss + policy_loss
        self.last_policy_loss = float(policy_loss.detach().item())
        self.last_value_loss = float(value_loss.detach().item())
        loss.backward()
        self.optimizer.step()
        entropy = -torch.mean(torch.sum(torch.exp(log_probs) * log_probs, dim=1))
        return float(loss.detach().item()), float(entropy.detach().item())

    def get_policy_param(self) -> dict[str, torch.Tensor]:
        return self.network.state_dict()

    def load_policy_param(self, state_dict: dict[str, torch.Tensor]) -> None:
        self.network.load_state_dict(state_dict, strict=True)


def canonical_d4(board: np.ndarray) -> bytes:
    transformed = []
    for k in range(4):
        rotated = np.rot90(board, k)
        transformed.append(rotated.tobytes())
        transformed.append(np.fliplr(rotated).tobytes())
    return min(transformed)


def _winner(board: np.ndarray, row: int, col: int, color: int) -> bool:
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        count = 1
        for sign in (-1, 1):
            rr, cc = row + sign * dr, col + sign * dc
            while 0 <= rr < BOARD_SIZE and 0 <= cc < BOARD_SIZE and board[rr, cc] == color:
                count += 1
                rr += sign * dr
                cc += sign * dc
        if count >= N_IN_ROW:
            return True
    return False


def _immediate_win_exists(board: np.ndarray, color: int) -> bool:
    for row, col in np.argwhere(board == 0):
        board[row, col] = color
        won = _winner(board, int(row), int(col), color)
        board[row, col] = 0
        if won:
            return True
    return False


def _make_opening(rng: np.random.Generator, target: str | None = None) -> list[dict[str, Any]]:
    """Generate a legal, nonterminal, non-immediate-win six-ply opening."""
    for _ in range(30000):
        grid = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
        coords: list[tuple[int, int]] = []
        if target == "edge":
            side = int(rng.integers(0, 4)); pos = int(rng.integers(0, BOARD_SIZE))
            first = ((0, pos), (BOARD_SIZE - 1, pos), (pos, 0), (pos, BOARD_SIZE - 1))[side]
            coords.append(first)
        for _idx in range(6 - len(coords)):
            if target == "center":
                r, c = int(rng.integers(2, 7)), int(rng.integers(2, 7))
            else:
                r, c = int(rng.integers(0, BOARD_SIZE)), int(rng.integers(0, BOARD_SIZE))
            coords.append((r, c))
        if len(set(coords)) != 6:
            continue
        if target == "dispersed":
            if max(max(r for r, _ in coords) - min(r for r, _ in coords),
                   max(c for _, c in coords) - min(c for _, c in coords)) < 5:
                continue
        opening = []
        valid = True
        for ply, (row, col) in enumerate(coords):
            color = 1 if ply % 2 == 0 else 2
            grid[row, col] = color
            if _winner(grid, row, col, color):
                valid = False
                break
            opening.append({"player": "B" if color == 1 else "W", "row": row, "col": col})
        if not valid or _immediate_win_exists(grid, 1) or _immediate_win_exists(grid, 2):
            continue
        return opening
    raise RuntimeError(f"could not generate a balanced legal opening ({target=})")


def generate_openings(groups: int, seed: int, *, stratified: bool = False,
                      banned_keys: set[bytes] | None = None) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    banned = set(banned_keys or ())
    keys: set[bytes] = set()
    openings = []
    category_names = ("center", "edge", "dispersed")
    target_counts = {name: groups // 3 + (1 if i < groups % 3 else 0)
                     for i, name in enumerate(category_names)} if stratified else {"mixed": groups}
    for category, required in target_counts.items():
        accepted = 0
        while accepted < required:
            moves = _make_opening(rng, None if category == "mixed" else category)
            grid = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
            for move in moves:
                grid[move["row"], move["col"]] = 1 if move["player"] == "B" else 2
            key = canonical_d4(grid)
            if key in keys or key in banned:
                continue
            keys.add(key); accepted += 1
            openings.append({"opening_group_id": f"v7.4-{seed}-{len(openings):04d}",
                             "seed": int(seed + len(openings)), "category": category,
                             "moves": moves})
    return {"seed": int(seed), "groups": groups, "opening_plies": 6,
            "d4_unique_count": len(keys), "opening_schedule_sha256": digest_json(openings),
            "opening_groups": openings}


def digest_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                   ensure_ascii=False).encode()).hexdigest()


def read_json_file(path: Path) -> Any:
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    compressed = Path(str(path) + ".gz")
    if compressed.exists():
        with gzip.open(compressed, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    raise FileNotFoundError(path)


def opening_schedules(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Freeze E4 training openings and one common, history-disjoint eval pool."""
    e4_path = root / "research/g_v7_4_e4/config/training_openings.json"
    eval_path = root / "research/g_v7_4_e4/config/evaluation_openings.json"
    e4_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    if (e4_path.exists() or Path(str(e4_path) + ".gz").exists()) and eval_path.exists():
        return read_json_file(e4_path), read_json_file(eval_path)
    v73_root = Path(os.environ.get("V74_V73_SOURCE_ROOT", root.parent / "WuziQ_V7_3_SERIAL_VS_PARALLEL"))
    history_paths = [
        root / "research/g_v6_8/config/opening_schedule.json",
        root / "research/g_v7_1/config/opening_schedule.json",
        v73_root / "research/g_v7_3/config/e2_opening_schedule.json",
    ]
    banned: set[bytes] = set()
    for path in history_paths:
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text())
        except Exception:
            continue
        candidates = data.get("opening_groups")
        if not isinstance(candidates, list):
            candidates = data.get("openings", [])
        for item in candidates:
            moves = item.get("moves", []) if isinstance(item, dict) else []
            if len(moves) != 6:
                continue
            grid = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
            for move in moves:
                grid[int(move["row"]), int(move["col"])] = 1 if move["player"] == "B" else 2
            banned.add(canonical_d4(grid))
    training = generate_openings(2500, E4_OPENING_SEED, stratified=True, banned_keys=banned)
    train_keys = {canonical_d4(_opening_grid(item["moves"])) for item in training["opening_groups"]}
    eval_schedule = None
    for seed in range(EVAL_OPENING_SEED, EVAL_OPENING_SEED + 100):
        candidate = generate_openings(20, seed, stratified=False, banned_keys=banned | train_keys)
        keys = {canonical_d4(_opening_grid(item["moves"])) for item in candidate["opening_groups"]}
        if len(keys) == 20:
            eval_schedule = candidate
            break
    if eval_schedule is None:
        raise RuntimeError("failed to find a held-out 20-opening evaluation pool")
    training.update({"experiment_id": "wuziq-v7.4-e4-opening-training",
                     "no_teacher_moves": True, "no_strategy_labels": True,
                     "opening_policy": "50% empty board, 50% six-ply random balanced opening",
                     "historical_overlap_d4": 0,
                     "category_counts": {name: sum(x["category"] == name for x in training["opening_groups"])
                                         for name in ("center", "edge", "dispersed")}})
    eval_schedule.update({"experiment_id": "wuziq-v7.4-common-evaluation",
                          "historical_overlap_d4": 0,
                          "training_overlap_d4": 0})
    _atomic_json(e4_path, training); _atomic_json(eval_path, eval_schedule)
    return training, eval_schedule


def _opening_grid(moves: list[dict[str, Any]]) -> np.ndarray:
    grid = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
    for move in moves:
        grid[int(move["row"]), int(move["col"])] = 1 if move["player"] == "B" else 2
    return grid


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8")
    with temp.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temp, path)


def _atomic_torch(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as handle:
        torch.save(payload, handle); handle.flush(); os.fsync(handle.fileno())
    os.replace(temp, path)


def _file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _checkpoint_payload(model: Any, *, arm: str, experiment_config_sha256: str,
                        game_count: int, state_count: int, update_count: int,
                        lr_multiplier: float, replay: deque, base_seed: int,
                        cumulative_cpu_seconds: float, experiment_cpu_seconds: float,
                        source_state_sha256: str | None, next_game_index: int,
                        opening_schedule_sha256: str | None) -> dict[str, Any]:
    return {
        "format_version": 1, "experiment_id": "wuziq-v7.4-e3-e4",
        "arm_id": arm, "architecture": model.architecture,
        "config_sha256": experiment_config_sha256,
        "experiment_config_sha256": experiment_config_sha256,
        "source_state_sha256": source_state_sha256,
        "board_size": model.board_size,
        "model_state": {k: v.detach().cpu() for k, v in model.get_policy_param().items()},
        "optimizer_state": model.optimizer.state_dict(),
        "game_count": int(game_count), "environment_states": int(state_count),
        "update_count": int(update_count), "lr_multiplier": float(lr_multiplier),
        "replay_buffer": list(replay), "base_seed": int(base_seed),
        "cumulative_cpu_seconds": float(cumulative_cpu_seconds),
        "experiment_cpu_seconds": float(experiment_cpu_seconds),
        "next_game_index": int(next_game_index),
        "opening_schedule_sha256": opening_schedule_sha256,
        "python_rng_state": random.getstate(), "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }


def _policy_update(model: Any, replay: deque, *, batch_size: int, epochs: int,
                   learning_rate: float, kl_target: float, lr_multiplier: float) -> tuple[float, float, float]:
    batch = random.sample(replay, int(batch_size))
    states = np.asarray([row[0] for row in batch], dtype=np.float32)
    probs = np.asarray([row[1] for row in batch], dtype=np.float32)
    winners = np.asarray([row[2] for row in batch], dtype=np.float32)
    old_probs, _ = model.policy_value(states)
    kl = 0.0
    loss = entropy = 0.0
    for _ in range(int(epochs)):
        loss, entropy = model.train_step(states, probs, winners,
                                        learning_rate * lr_multiplier)
        new_probs, _ = model.policy_value(states)
        kl = float(np.mean(np.sum(old_probs * (np.log(old_probs + 1e-10)
                                             - np.log(new_probs + 1e-10)), axis=1)))
        if kl > kl_target * 4:
            break
    if kl > kl_target * 2 and lr_multiplier > 0.1:
        lr_multiplier /= 1.5
    elif kl < kl_target / 2 and lr_multiplier < 10:
        lr_multiplier *= 1.5
    return float(loss), float(entropy), float(lr_multiplier)


def _state_db_update(db_path: Path, states: np.ndarray) -> tuple[int, int]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE IF NOT EXISTS state_hashes (hash TEXT PRIMARY KEY)")
    before = conn.total_changes
    conn.executemany("INSERT OR IGNORE INTO state_hashes(hash) VALUES (?)",
                     ((hashlib.sha256(np.asarray(s, dtype=np.float16).tobytes()).hexdigest(),)
                      for s in states))
    inserted = conn.total_changes - before
    conn.commit()
    unique = int(conn.execute("SELECT COUNT(*) FROM state_hashes").fetchone()[0])
    conn.close()
    return inserted, unique


def _make_snapshot(snapshot_path: Path, *, state_path: Path, progress_path: Path,
                   manifest: dict[str, Any], stage_path: Path | None = None) -> None:
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    temp = snapshot_path.with_suffix(snapshot_path.suffix + ".tmp")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        zf.write(state_path, "training_state.pt")
        if progress_path.exists(): zf.write(progress_path, "training_progress.json")
        if stage_path is not None and stage_path.exists(): zf.write(stage_path, "metrics.jsonl")
        zf.writestr("snapshot_manifest.json", json.dumps(manifest, sort_keys=True, indent=2))
    os.replace(temp, snapshot_path)


def train_arm(root: Path, *, experiment: str, arm: str, architecture: str,
              target_games: int, milestones: list[int], seed: int,
              training_config: dict[str, Any], opening_schedule: dict[str, Any] | None = None,
              opening_mode: str = "empty", initial_state_path: Path | None = None,
              expected_initial_sha256: str | None = None) -> dict[str, Any]:
    """Run serial self-play with full-state checkpoints and restartable game ledger."""
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # The CLI may already have initialized PyTorch's inter-op pool.
        pass
    random.seed(int(seed)); np.random.seed(int(seed) & 0xFFFFFFFF); torch.manual_seed(int(seed))
    artifact = root / ("research/g_v7_4_e3" if experiment == "E3" else "research/g_v7_4_e4")
    artifact.mkdir(parents=True, exist_ok=True)
    config_sha = digest_json(training_config)
    training_path = artifact / "checkpoints" / arm / "training_state.pt"
    state_db_path = artifact / "results" / "state_hashes" / f"{arm}.sqlite"
    progress_path = artifact / "results" / "training_progress" / f"{arm}.json"
    history_path = artifact / "results" / "training" / f"{arm}.jsonl"
    stage_path = artifact / "results" / "training" / f"{arm}_milestones.jsonl"
    outbox = artifact / "outbox" / arm
    game_root = artifact / "raw/selfplay" / arm
    for path in (training_path.parent, progress_path.parent, history_path.parent, outbox, game_root):
        path.mkdir(parents=True, exist_ok=True)
    replay = deque(maxlen=int(training_config["buffer_size"]))
    lr_multiplier = 1.0
    source_state_sha = expected_initial_sha256
    if training_path.exists():
        payload = torch.load(training_path, map_location="cpu", weights_only=False)
        if payload.get("experiment_config_sha256") != config_sha or payload.get("arm_id") != arm:
            raise ValueError("checkpoint registration mismatch")
        model = V74PolicyValue(architecture, seed=None)
        model.load_policy_param(payload["model_state"])
        model.optimizer.load_state_dict(payload["optimizer_state"])
        random.setstate(payload["python_rng_state"]); np.random.set_state(payload["numpy_rng_state"])
        torch.set_rng_state(payload["torch_rng_state"])
        replay.extend(payload["replay_buffer"])
        game_count = int(payload["game_count"]); state_count = int(payload["environment_states"])
        update_count = int(payload["update_count"]); lr_multiplier = float(payload["lr_multiplier"])
        total_exp_cpu = float(payload.get("experiment_cpu_seconds", 0.0))
        cumulative_cpu = float(payload.get("cumulative_cpu_seconds", 0.0))
        source_state_sha = payload.get("source_state_sha256")
        seen_milestones = {int(json.loads(line)["milestone_games"]) for line in
                           stage_path.read_text().splitlines() if line.strip()} if stage_path.exists() else set()
    else:
        model = V74PolicyValue(architecture, seed=seed)
        if initial_state_path:
            actual = _file_sha(initial_state_path)
            expected = expected_initial_sha256 or (E4_INITIAL_STATE_SHA256 if experiment == "E4" else None)
            if expected and actual != expected:
                raise ValueError(f"initial full-state SHA mismatch: {actual}")
            initial = torch.load(initial_state_path, map_location="cpu", weights_only=False)
            if initial.get("game_count") != 30000 or initial.get("config_sha256") != V6_9_CONFIG_SHA256:
                raise ValueError("E4 starting checkpoint is not the registered Codex G30000")
            if architecture not in {"reference", "cnn32_64_128"}:
                raise ValueError("E4 must retain the baseline CNN architecture")
            model.load_policy_param(initial["model_state"])
            model.optimizer.load_state_dict(initial["optimizer_state"])
            random.setstate(initial["python_rng_state"]); np.random.set_state(initial["numpy_rng_state"])
            torch.set_rng_state(initial["torch_rng_state"])
            replay.extend(initial["replay_buffer"])
            game_count = int(initial["game_count"]); state_count = int(initial["environment_states"])
            update_count = int(initial["update_count"]); lr_multiplier = float(initial["lr_multiplier"])
            cumulative_cpu = float(initial["cumulative_cpu_seconds"]); total_exp_cpu = 0.0
            source_state_sha = actual
        else:
            game_count = state_count = update_count = cumulative_cpu = total_exp_cpu = 0
            source_state_sha = None
        seen_milestones = set()
    if model.architecture != architecture:
        raise ValueError("network architecture differs from the frozen arm definition")
    base_game_count = 30000 if experiment == "E4" else 0
    base_cumulative_cpu = cumulative_cpu
    if game_count < base_game_count:
        raise ValueError("checkpoint game count precedes the registered base")
    start_exp_game = game_count - base_game_count
    target_global_games = base_game_count + int(target_games)
    last_snapshot_additional = start_exp_game
    last_snapshot_exp_cpu = total_exp_cpu
    batch_rows = 0
    games_started_wall = time.perf_counter()
    stop_file = Path(os.environ.get("V74_STOP_FILE", "/workspace/scratch/cb76ae7319e8/v74_cpu_budget_stop"))
    history_ids = set()
    if history_path.exists():
        for line in history_path.read_text().splitlines():
            if line.strip(): history_ids.add(json.loads(line)["game_id"])
    config = training_config
    while game_count < target_global_games:
        local_index = game_count - base_game_count
        game_id = f"{arm}-G{game_count + 1:05d}"
        game_path = game_root / f"{game_id}.json"
        game_started_cpu = time.process_time()
        game_started_wall = time.perf_counter()
        if game_path.exists() and game_path.with_suffix(".npz").exists():
            record = json.loads(game_path.read_text())
            play_data = _load_game_samples(game_path)
            states = np.stack([x[0] for x in play_data])
            probs = np.stack([x[1] for x in play_data])
            values = np.asarray([x[2] for x in play_data], dtype=np.float32)
        else:
            game_seed = int(seed + game_count * 10007)
            opening: list[dict[str, Any]] = []
            if opening_mode == "random_50" and local_index % 2 == 1:
                if opening_schedule is None:
                    raise ValueError("O2 requires the frozen opening schedule")
                opening = opening_schedule["opening_groups"][local_index // 2]["moves"]
            record, states, probs, values = _run_game(
                size=BOARD_SIZE, n_in_row=N_IN_ROW, simulations=SIMULATIONS,
                model=model, game_id=game_id, seed=game_seed, opening=opening)
            _save_game(root, arm, record, states, probs, values, artifact_dir=artifact)
            play_data = [(states[i], probs[i], float(values[i])) for i in range(len(values))]
        replay.extend(augment_reference_data(play_data))
        loss = entropy = 0.0
        if len(replay) > int(config["batch_size"]):
            loss, entropy, lr_multiplier = _policy_update(
                model, replay, batch_size=int(config["batch_size"]),
                epochs=int(config["epochs"]), learning_rate=float(config["learning_rate"]),
                kl_target=float(config["kl_target"]), lr_multiplier=lr_multiplier)
            update_count += 1
        game_count += 1
        state_count += int(record["training_state_count"])
        new_unique, total_unique = _state_db_update(state_db_path, states)
        total_exp_cpu = float(progress_path.exists() and json.loads(progress_path.read_text()).get("experiment_cpu_seconds", 0.0) or total_exp_cpu)
        total_exp_cpu += time.process_time() - game_started_cpu
        cumulative_cpu = base_cumulative_cpu + total_exp_cpu
        row = {"game_id": game_id, "global_game_count": game_count,
               "added_games": local_index + 1, "opening_mode": "six_ply_random" if record["opening"] else "empty",
               "opening_id": record["opening_id"], "opening": record["opening"],
               "outcome": record["outcome"], "winner_color": record["winner_color"],
               "move_count": record["move_count"], "training_state_count": record["training_state_count"],
               "loss": loss, "policy_loss": model.last_policy_loss,
               "value_loss": model.last_value_loss, "policy_entropy": entropy,
               "lr_multiplier": lr_multiplier, "update_count": update_count,
               "runner_cpu_seconds": record["runner_cpu_seconds"],
               "runner_wall_seconds": record["runner_wall_seconds"],
               "game_plus_update_cpu_seconds": time.process_time() - game_started_cpu,
               "game_wall_seconds": time.perf_counter() - game_started_wall,
               "unique_states_added": new_unique, "unique_states_cumulative": total_unique}
        if game_id not in history_ids:
            with history_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n"); handle.flush(); os.fsync(handle.fileno())
            history_ids.add(game_id)
        completed_added = game_count - base_game_count
        progress = {"experiment_id": f"wuziq-v7.4-{experiment.lower()}", "arm_id": arm,
                    "architecture": architecture, "config_sha256": config_sha,
                    "base_state_sha256": source_state_sha, "game_count": game_count,
                    "added_games": completed_added, "target_added_games": target_games,
                    "environment_states_cumulative": state_count, "update_count": update_count,
                    "replay_rows": len(replay), "cumulative_cpu_seconds": cumulative_cpu,
                    "experiment_cpu_seconds": total_exp_cpu, "last_game_id": game_id,
                    "last_game_cpu_seconds": row["game_plus_update_cpu_seconds"],
                    "completed": False, "phase": "serial_self_play_training",
                    "updated_at_epoch": time.time()}
        _atomic_json(progress_path, progress)
        milestone_due = [m for m in milestones if m not in seen_milestones and
                         ((experiment == "E3" and game_count >= m) or
                          (experiment == "E4" and game_count >= m))]
        snapshot_due = (completed_added - last_snapshot_additional >= 250 or
                        total_exp_cpu - last_snapshot_exp_cpu >= 3 * 3600 or
                        bool(milestone_due) or game_count >= target_global_games or stop_file.exists())
        if snapshot_due:
            payload = _checkpoint_payload(model, arm=arm, experiment_config_sha256=config_sha,
                game_count=game_count, state_count=state_count, update_count=update_count,
                lr_multiplier=lr_multiplier, replay=replay, base_seed=seed,
                cumulative_cpu_seconds=cumulative_cpu, experiment_cpu_seconds=total_exp_cpu,
                source_state_sha256=source_state_sha, next_game_index=local_index + 1,
                opening_schedule_sha256=opening_schedule.get("opening_schedule_sha256") if opening_schedule else None)
            _atomic_torch(training_path, payload)
            hash_file = artifact / "results" / "state_hashes" / f"{arm}.sha256.json"
            conn = sqlite3.connect(state_db_path)
            unique = int(conn.execute("SELECT COUNT(*) FROM state_hashes").fetchone()[0]); conn.close()
            snapshot_manifest = {"experiment_id": progress["experiment_id"], "arm_id": arm,
                "global_game_count": game_count, "added_games": completed_added,
                "environment_states_cumulative": state_count, "update_count": update_count,
                "replay_rows": len(replay), "experiment_cpu_seconds": total_exp_cpu,
                "training_state_sha256": _file_sha(training_path),
                "source_state_sha256": source_state_sha, "config_sha256": config_sha,
                "opening_schedule_sha256": opening_schedule.get("opening_schedule_sha256") if opening_schedule else None,
                "full_training_state": True, "state_hash_unique_count": unique}
            _atomic_json(hash_file, {"unique": unique, "total_new_states": sum(
                int(json.loads(line)["training_state_count"]) for line in history_path.read_text().splitlines() if line.strip()),
                "repeat_rate": 1.0 - unique / max(1, sum(int(json.loads(line)["training_state_count"])
                    for line in history_path.read_text().splitlines() if line.strip()))})
            progress.update({"snapshot_state_sha256": snapshot_manifest["training_state_sha256"],
                             "last_snapshot_added_games": completed_added,
                             "last_snapshot_experiment_cpu_seconds": total_exp_cpu})
            _atomic_json(progress_path, progress)
            name = f"{arm}_rolling_G{game_count:05d}.zip"
            _make_snapshot(outbox / name, state_path=training_path, progress_path=progress_path,
                           manifest={**snapshot_manifest, "kind": "rolling"}, stage_path=history_path)
            for milestone in milestone_due:
                stage_payload = dict(payload)
                stage_path_model = artifact / "checkpoints" / arm / f"G{milestone:05d}.training_state.pt"
                _atomic_torch(stage_path_model, stage_payload)
                model_path = artifact / "models" / f"{arm}_G{milestone:05d}.pt"
                _atomic_torch(model_path, {k: v.detach().cpu() for k, v in model.get_policy_param().items()})
                milestone_row = {"milestone_games": int(milestone), "actual_global_games": game_count,
                    "actual_added_games": completed_added, "environment_states": state_count,
                    "update_count": update_count, "model_sha256": _file_sha(model_path),
                    "training_state_sha256": _file_sha(stage_path_model),
                    "experiment_cpu_seconds": total_exp_cpu, "latest_loss": loss,
                    "latest_policy_loss": model.last_policy_loss, "latest_value_loss": model.last_value_loss,
                    "latest_policy_entropy": entropy, "checkpoint_path": str(stage_path_model)}
                with stage_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(milestone_row, ensure_ascii=False) + "\n"); handle.flush(); os.fsync(handle.fileno())
                seen_milestones.add(int(milestone))
                milestone_zip = outbox / f"{arm}_milestone_G{milestone:05d}.zip"
                milestone_manifest = {**snapshot_manifest, **milestone_row, "kind": "milestone"}
                _make_snapshot(milestone_zip, state_path=stage_path_model,
                               progress_path=progress_path, manifest=milestone_manifest,
                               stage_path=history_path)
            last_snapshot_additional = completed_added
            last_snapshot_exp_cpu = total_exp_cpu
            if stop_file.exists():
                progress.update({"completed": False, "phase": "stopped_at_budget_checkpoint",
                                 "stop_reason": stop_file.read_text(encoding="utf-8").strip()})
                _atomic_json(progress_path, progress)
                break
        if game_count % 25 == 0 or game_count >= target_global_games:
            print(json.dumps({"arm_id": arm, "game_count": game_count,
                "added_games": game_count - base_game_count, "target": target_games,
                "states": state_count, "updates": update_count,
                "experiment_cpu_hours": round(total_exp_cpu / 3600, 3),
                "last_loss": round(loss, 5), "entropy": round(entropy, 5),
                "elapsed_wall_hours": round((time.perf_counter() - games_started_wall) / 3600, 3)},
                ensure_ascii=False), flush=True)
    final_payload = _checkpoint_payload(model, arm=arm, experiment_config_sha256=config_sha,
        game_count=game_count, state_count=state_count, update_count=update_count,
        lr_multiplier=lr_multiplier, replay=replay, base_seed=seed,
        cumulative_cpu_seconds=base_cumulative_cpu + total_exp_cpu,
        experiment_cpu_seconds=total_exp_cpu, source_state_sha256=source_state_sha,
        next_game_index=game_count - base_game_count,
        opening_schedule_sha256=opening_schedule.get("opening_schedule_sha256") if opening_schedule else None)
    _atomic_torch(training_path, final_payload)
    is_complete = game_count >= target_global_games
    final_progress = {"experiment_id": f"wuziq-v7.4-{experiment.lower()}", "arm_id": arm,
        "architecture": architecture, "config_sha256": config_sha,
        "base_state_sha256": source_state_sha, "game_count": game_count,
        "added_games": game_count - base_game_count, "target_added_games": target_games,
        "environment_states_cumulative": state_count, "update_count": update_count,
        "replay_rows": len(replay), "cumulative_cpu_seconds": base_cumulative_cpu + total_exp_cpu,
        "experiment_cpu_seconds": total_exp_cpu, "completed": is_complete,
        "phase": "serial_self_play_training_complete" if is_complete else "paused_at_budget_checkpoint"}
    _atomic_json(progress_path, final_progress)
    return final_progress


def load_initial_g30(zip_path: Path, output_path: Path) -> str:
    """Extract and verify the registered full G30000 training state."""
    actual_archive = _file_sha(zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.endswith("training_state.pt")]
        if len(names) != 1:
            raise ValueError(f"expected one embedded training state, found {len(names)}")
        raw = zf.read(names[0])
    digest = hashlib.sha256(raw).hexdigest()
    if digest != E4_INITIAL_STATE_SHA256:
        raise ValueError(f"G30000 state SHA-256 mismatch: {digest}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(raw)
    state = torch.load(output_path, map_location="cpu", weights_only=False)
    expected = {"game_count": 30000, "update_count": 29999, "board_size": 9,
                "config_sha256": V6_9_CONFIG_SHA256, "arm_id": "reference400_empty"}
    for key, value in expected.items():
        if state.get(key) != value:
            raise ValueError(f"G30000 checkpoint field mismatch: {key}")
    return digest


def inference_benchmark(architecture: str, *, seed: int = BASE_SEED) -> dict[str, Any]:
    torch.set_num_threads(1)
    model = V74PolicyValue(architecture, seed=seed)
    model.network.eval()
    params = sum(p.numel() for p in model.network.parameters())
    states = np.zeros((1, 4, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    with torch.inference_mode():
        for _ in range(20): model.network(torch.from_numpy(states))
        samples = []
        for _ in range(200):
            start = time.perf_counter(); model.network(torch.from_numpy(states)); samples.append(time.perf_counter() - start)
    return {"architecture": architecture, "parameter_count": params,
            "inference_batch1_median_ms": float(np.median(samples) * 1000),
            "inference_batch1_p95_ms": float(np.percentile(samples, 95) * 1000),
            "inference_batch1_mean_ms": float(np.mean(samples) * 1000)}
