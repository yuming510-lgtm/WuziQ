"""V7.4 E3: matched from-scratch CNN/ResNet AlphaZero training.

The original upstream 32/64/128 CNN is kept byte-for-byte as the N1 network.
N2 changes only the shared trunk to a 64-channel, three-block residual trunk;
input planes and policy/value heads keep the same meanings and dimensions.
"""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from third_party.AlphaZero_Gomoku.game import Board
from third_party.AlphaZero_Gomoku.policy_value_net_pytorch import PolicyValueNet as UpstreamNet
from third_party.AlphaZero_Gomoku.policy_value_net_pytorch import set_learning_rate

from .v5_training import (
    _atomic_json, _atomic_torch_save, _load_game_samples, _policy_update,
    _run_game, _save_game, augment_reference_data,
)

ROOT = Path(__file__).resolve().parents[3]
ARTIFACT = Path("research/g_v7_4_e3")
EXPERIMENT_ID = "wuziq-alphazero-g-v7-4-e3-network-codex"
BRANCH = "research/alphazero-g-v7-4-e3-network-codex"
BASE_TRAINING_COMMIT = "ee21194909002628318f7b0bb546aec63e8936d0"
BASE_EVALUATION_COMMIT = "aa6ce6725beb98fb917ccf406db87a67599e69dd"
BOARD_SIZE = 9
N_IN_ROW = 5
SIMULATIONS = 400
CPUCT = 5.0
TARGET_GAMES = 5_000
CHECKPOINT_GAMES = (1_000, 2_000, 3_000, 4_000, 5_000)
SEED = 740_401
SNAPSHOT_GAMES = 250
SNAPSHOT_CPU_SECONDS = 3 * 3600
CPU_BUDGET_HOURS = 80.0


def sha_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_bytes(path: str | Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def atomic_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    with temp.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temp, path)


class ResidualBlock(nn.Module):
    """Two same-width 3x3 convolutions with an identity skip; no BN/dropout."""

    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x + self.conv2(F.relu(self.conv1(x))))


class ResNetPolicyValue(nn.Module):
    """Small 9x9 policy/value ResNet: 4 planes, 64 channels, 3 residual blocks."""

    def __init__(self, board_size: int = BOARD_SIZE) -> None:
        super().__init__()
        cells = board_size * board_size
        self.board_size = int(board_size)
        self.stem = nn.Conv2d(4, 64, kernel_size=3, padding=1)
        self.blocks = nn.Sequential(*(ResidualBlock(64) for _ in range(3)))
        self.act_conv1 = nn.Conv2d(64, 4, kernel_size=1)
        self.act_fc1 = nn.Linear(4 * cells, cells)
        self.val_conv1 = nn.Conv2d(64, 2, kernel_size=1)
        self.val_fc1 = nn.Linear(2 * cells, 64)
        self.val_fc2 = nn.Linear(64, 1)

    def forward(self, state_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.blocks(F.relu(self.stem(state_input)))
        policy = F.relu(self.act_conv1(x)).flatten(1)
        policy = F.log_softmax(self.act_fc1(policy), dim=1)
        value = F.relu(self.val_conv1(x)).flatten(1)
        value = torch.tanh(self.val_fc2(F.relu(self.val_fc1(value))))
        return policy, value


class E3PolicyValueNet:
    """V5-compatible adapter shared by original CNN and E3 ResNet."""

    def __init__(self, board_size: int, architecture: str, seed: int | None = None) -> None:
        self.board_size = int(board_size)
        if architecture not in {"N1_CNN", "N2_ResNet"}:
            raise ValueError(f"unknown architecture {architecture}")
        self.architecture = architecture
        with torch.random.fork_rng(devices=[]):
            if seed is not None:
                torch.manual_seed(int(seed))
            if architecture == "N1_CNN":
                self.upstream = UpstreamNet(self.board_size, self.board_size, use_gpu=False)
                self.network = self.upstream.policy_value_net
                self.optimizer = self.upstream.optimizer
            else:
                self.upstream = None
                self.network = ResNetPolicyValue(self.board_size)
                self.optimizer = torch.optim.Adam(self.network.parameters(), weight_decay=1e-4)
        self.last_policy_loss = 0.0
        self.last_value_loss = 0.0

    def get_policy_param(self) -> dict[str, torch.Tensor]:
        return self.network.state_dict()

    def load_policy_param(self, state_dict: dict[str, torch.Tensor]) -> None:
        self.network.load_state_dict(state_dict, strict=True)

    def policy_value(self, state_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with torch.inference_mode():
            states = torch.as_tensor(np.asarray(state_batch), dtype=torch.float32)
            log_probs, values = self.network(states)
            return log_probs.exp().cpu().numpy(), values.cpu().numpy()

    def policy_value_fn(self, board: Board):
        with torch.inference_mode():
            state = np.ascontiguousarray(board.current_state().reshape(1, 4, self.board_size, self.board_size))
            log_probs, value = self.network(torch.as_tensor(state, dtype=torch.float32))
            probabilities = log_probs.exp().cpu().numpy().reshape(-1)
            priors = [(int(action), float(probabilities[int(action)])) for action in board.availables]
            return priors, float(value.reshape(-1)[0].cpu())

    def train_step(self, state_batch: np.ndarray, mcts_probs: np.ndarray,
                   winner_batch: np.ndarray, lr: float) -> tuple[float, float]:
        states = torch.as_tensor(np.asarray(state_batch), dtype=torch.float32)
        targets = torch.as_tensor(np.asarray(mcts_probs), dtype=torch.float32)
        winners = torch.as_tensor(np.asarray(winner_batch), dtype=torch.float32)
        self.optimizer.zero_grad()
        set_learning_rate(self.optimizer, float(lr))
        log_probs, values = self.network(states)
        value_loss = F.mse_loss(values.view(-1), winners)
        policy_loss = -torch.mean(torch.sum(targets * log_probs, dim=1))
        loss = value_loss + policy_loss
        self.last_policy_loss = float(policy_loss.detach().item())
        self.last_value_loss = float(value_loss.detach().item())
        loss.backward()
        self.optimizer.step()
        entropy = -torch.mean(torch.sum(log_probs.exp() * log_probs, dim=1))
        return float(loss.detach().item()), float(entropy.detach().item())


def parameter_count(model: E3PolicyValueNet) -> int:
    return int(sum(parameter.numel() for parameter in model.network.parameters()))


def _config_path(root: Path = ROOT) -> Path:
    return root / ARTIFACT / "config/experiment.json"


def load_config(root: str | Path = ROOT) -> dict[str, Any]:
    config = json.loads(_config_path(Path(root).resolve()).read_text(encoding="utf-8"))
    supplied_hash = config.pop("config_sha256", None)
    computed = hashlib.sha256(json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    config["config_sha256"] = supplied_hash
    if supplied_hash != computed:
        raise ValueError("registered V7.4 E3 config hash mismatch")
    return config


def build_config() -> dict[str, Any]:
    config: dict[str, Any] = {
        "format_version": 1,
        "experiment_id": EXPERIMENT_ID,
        "branch": BRANCH,
        "training_base_commit": BASE_TRAINING_COMMIT,
        "evaluation_base_commit": BASE_EVALUATION_COMMIT,
        "board_size": BOARD_SIZE,
        "n_in_row": N_IN_ROW,
        "training_games_per_arm": TARGET_GAMES,
        "checkpoint_games": list(CHECKPOINT_GAMES),
        "training_seed": SEED,
        "evaluation_seed": 740_402,
        "network_arms": {
            "N1_CNN": {"initialization": "random", "architecture": "vendored AlphaZero_Gomoku Net, 4-plane input; 32/64/128 3x3 conv trunk; existing policy/value heads"},
            "N2_ResNet": {"initialization": "random", "architecture": "4-plane input; 64-channel 3x3 stem; 3 two-convolution identity residual blocks; policy/value head dimensions/semantics match N1"},
        },
        "training": {
            "simulations_per_move": SIMULATIONS, "c_puct": CPUCT,
            "buffer_size_augmented_samples": 10_000, "batch_size": 512,
            "optimizer": "Adam", "weight_decay": 1e-4, "learning_rate": 0.002,
            "kl_target": 0.02, "maximum_epochs_per_update": 5,
            "root_noise_alpha": 0.3, "root_noise_fraction": 0.25,
            "temperature": 1.0, "augmentations_per_state": 8,
            "opening_policy": "empty board, same network both colors, serial self-play",
            "torch_intraop_threads": 1,
            "update_policy": "one original KL-adaptive policy/value update after each completed game when replay > batch_size",
            "rng_plan": "same base seed for both arms; game seed = base_seed + game_index*10007; no parallel self-play",
        },
        "evaluation": {
            "models": ["N1_CNN_G1000", "N1_CNN_G3000", "N1_CNN_G5000", "N2_ResNet_G1000", "N2_ResNet_G3000", "N2_ResNet_G5000"],
            "opponents": ["A", "B@50ms", "C@50ms", "C@200ms"],
            "opening_groups": 20, "opening_plies": 6,
            "games_per_model_opponent": 40, "total_games": 960,
            "puct_simulations": 400, "root_noise": False, "temperature": 0.001,
            "torch_intraop_threads": 3,
            "B_protocol": {"algorithm": "pure Minimax", "alpha_beta": False, "max_depth": 4, "candidate_radius": 2, "time_limit_seconds": 0.05},
            "C_protocol": {"algorithm": "Minimax + Alpha-Beta", "max_depth": 69, "candidate_radius": 2,
                           "timeout_returns_last_complete_depth": True, "time_limits_seconds": {"C@50ms": 0.05, "C@200ms": 0.2}},
            "paired_ci": "bootstrap paired two-color opening means; 10,000 resamples, deterministic seeds",
        },
        "resources": {"cpu_budget_hours": CPU_BUDGET_HOURS, "snapshot_games": SNAPSHOT_GAMES,
                      "snapshot_cpu_seconds": SNAPSHOT_CPU_SECONDS, "evaluation_snapshot_games": 40,
                      "evaluation_snapshot_cpu_seconds": 2 * 3600},
        "drive_folder": {"name": "WuziQ_V7.4_E3_Network_Codex_Recovery", "id": "1fB2FWpjxJNiIt_ecGFEED5C0bo8QuH2S"},
    }
    config["config_sha256"] = hashlib.sha256(json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return config


def write_registration(root: str | Path = ROOT) -> dict[str, Any]:
    root = Path(root).resolve()
    artifact = root / ARTIFACT
    if not artifact.exists():
        artifact.mkdir(parents=True)
    config = build_config()
    prior_hash = None
    if _config_path(root).exists():
        existing = load_config(root)
        if existing["config_sha256"] != config["config_sha256"]:
            states = list((artifact / "checkpoints").glob("*/training_state.pt"))
            progress = list((artifact / "results").glob("*_progress.json"))
            if states or progress:
                raise ValueError("V7.4 E3 config cannot change after formal training begins")
            prior_hash = existing["config_sha256"]
            atomic_json(_config_path(root), config)
    else:
        atomic_json(_config_path(root), config)
    registration = {
        "experiment_id": EXPERIMENT_ID, "branch": BRANCH,
        "base_commits": {"training": BASE_TRAINING_COMMIT, "evaluation": BASE_EVALUATION_COMMIT},
        "config_sha256": config["config_sha256"], "registered_at_utc": datetime.now(timezone.utc).isoformat(),
        "supersedes_preflight_config_sha256": prior_hash,
        "training_arms": ["N1_CNN", "N2_ResNet"], "frozen_networks_during_evaluation": True,
        "teacher_data": False, "training_evaluation_openings_overlap": False,
        "planned_training_games": 2 * TARGET_GAMES, "planned_evaluation_games": 960,
        "network_structure_is_only_registered_training_variable": True,
    }
    path = root / ARTIFACT / "config/registration.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("config_sha256") != registration["config_sha256"]:
            states = list((artifact / "checkpoints").glob("*/training_state.pt"))
            progress = list((artifact / "results").glob("*_progress.json"))
            if states or progress:
                raise ValueError("V7.4 registration cannot change after formal training begins")
            registration["supersedes_registration_sha256"] = sha_file(path)
            atomic_json(path, registration)
        else:
            for key in ("experiment_id", "training_arms", "planned_training_games", "planned_evaluation_games"):
                if existing.get(key) != registration.get(key):
                    raise ValueError(f"existing V7.4 registration differs at {key}")
    else:
        atomic_json(path, registration)
    return registration


def make_model(arm: str, seed: int = SEED) -> E3PolicyValueNet:
    if arm not in {"N1_CNN", "N2_ResNet"}:
        raise ValueError(f"unknown training arm {arm}")
    model = E3PolicyValueNet(BOARD_SIZE, arm, seed=seed)
    model.network.train()
    return model


def _arm_dir(root: Path, arm: str) -> Path:
    return root / ARTIFACT / "checkpoints" / arm


def _checkpoint_payload(model: E3PolicyValueNet, arm: str, config_hash: str,
                        games: int, states: int, updates: int, lr_multiplier: float,
                        replay: deque, cpu_seconds: float, last_metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "format_version": 1, "experiment_id": EXPERIMENT_ID, "arm_id": arm,
        "architecture": arm, "board_size": BOARD_SIZE, "n_in_row": N_IN_ROW,
        "simulations_per_move": SIMULATIONS, "c_puct": CPUCT,
        "config_sha256": config_hash,
        "model_state": {key: value.detach().cpu() for key, value in model.get_policy_param().items()},
        "optimizer_state": model.optimizer.state_dict(), "game_count": int(games),
        "games_completed": int(games), "environment_states": int(states),
        "update_count": int(updates), "lr_multiplier": float(lr_multiplier),
        "replay_buffer": list(replay), "base_seed": SEED,
        "cumulative_cpu_seconds": float(cpu_seconds), "last_metrics": dict(last_metrics),
        "python_rng_state": random.getstate(), "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }


def validate_training_checkpoint(path: str | Path, *, arm: str | None = None,
                                 expected_games: int | None = None,
                                 root: str | Path = ROOT) -> dict[str, Any]:
    root = Path(root).resolve()
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = load_config(root)
    expected_arm = arm or str(payload.get("arm_id"))
    if payload.get("config_sha256") != config["config_sha256"] or payload.get("arm_id") != expected_arm:
        raise ValueError("checkpoint config or arm identity mismatch")
    if payload.get("architecture") != expected_arm or payload.get("base_seed") != SEED:
        raise ValueError("checkpoint architecture or RNG plan mismatch")
    games = int(payload.get("game_count", -1))
    if expected_games is not None and games != int(expected_games):
        raise ValueError(f"checkpoint game count mismatch: {games} != {expected_games}")
    update_count = int(payload.get("update_count", -1))
    if update_count < 0 or update_count > games:
        raise ValueError("checkpoint optimizer update count is outside the complete-game range")
    # The upstream AlphaZero reference only starts optimizing after the replay
    # buffer contains a full batch. Early complete games can therefore have no
    # optimizer step; validate the counter against durable per-game metrics
    # instead of assuming exactly one update for every game from game zero.
    history_path = root / ARTIFACT / "results/training" / f"{expected_arm}.jsonl"
    if games == 0:
        if update_count != 0:
            raise ValueError("an unplayed checkpoint has optimizer updates")
    else:
        if not history_path.is_file():
            raise ValueError("checkpoint is missing its durable per-game training metrics")
        rows = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines() if line]
        if len(rows) != games:
            raise ValueError(f"checkpoint metric row count mismatch: {len(rows)} != {games}")
        expected_ids = [f"{expected_arm}-game-{index:05d}" for index in range(games)]
        actual_ids = [str(row.get("game_id")) for row in rows]
        if actual_ids != expected_ids or len(set(actual_ids)) != games:
            raise ValueError("checkpoint metrics contain missing, reordered, or duplicate game IDs")
        counters = [int(row.get("optimizer_updates", -1)) for row in rows]
        if any(current < previous or current - previous not in (0, 1)
               for previous, current in zip([0, *counters[:-1]], counters)):
            raise ValueError("per-game optimizer update counter is not monotonic at one update per game")
        if counters[-1] != update_count:
            raise ValueError("checkpoint optimizer update count disagrees with durable per-game metrics")
    model = make_model(expected_arm, SEED)
    model.load_policy_param(payload["model_state"])
    model.optimizer.load_state_dict(payload["optimizer_state"])
    if len(payload.get("replay_buffer", [])) > 10_000:
        raise ValueError("replay buffer exceeds the registered capacity")
    if games > 10_000 and len(payload.get("replay_buffer", [])) != 10_000:
        raise ValueError("full replay buffer is unexpectedly short after 10,000 games")
    if not all(key in payload for key in ("python_rng_state", "numpy_rng_state", "torch_rng_state")):
        raise ValueError("checkpoint lacks RNG state")
    digest = sha_file(path)
    return {"valid": True, "arm": expected_arm, "games": games,
            "environment_states": int(payload["environment_states"]),
            "optimizer_updates": update_count, "replay_rows": len(payload["replay_buffer"]),
            "sha256": digest, "bytes": Path(path).stat().st_size,
            "cumulative_cpu_seconds": float(payload.get("cumulative_cpu_seconds", 0.0))}


def _load_checkpoint(path: Path, model: E3PolicyValueNet, arm: str,
                     config_hash: str) -> tuple[int, int, int, float, deque, float, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("arm_id") != arm or payload.get("config_sha256") != config_hash:
        raise ValueError("resume checkpoint identity/config mismatch")
    model.load_policy_param(payload["model_state"])
    model.optimizer.load_state_dict(payload["optimizer_state"])
    random.setstate(payload["python_rng_state"])
    np.random.set_state(payload["numpy_rng_state"])
    torch.set_rng_state(payload["torch_rng_state"])
    return (int(payload["game_count"]), int(payload["environment_states"]),
            int(payload["update_count"]), float(payload["lr_multiplier"]),
            deque(payload["replay_buffer"], maxlen=10_000),
            float(payload.get("cumulative_cpu_seconds", 0.0)), dict(payload.get("last_metrics", {})))


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _upsert_jsonl(path: Path, row: dict[str, Any], key: str = "game_id") -> None:
    """Keep one durable metric row per game, including after checkpoint replay."""
    rows = []
    if path.is_file():
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    replaced = False
    for index, old in enumerate(rows):
        if old.get(key) == row.get(key):
            rows[index] = row
            replaced = True
            break
    if not replaced:
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for item in rows:
            handle.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def _save_milestone(root: Path, arm: str, payload: dict[str, Any]) -> dict[str, Any]:
    games = int(payload["game_count"])
    checkpoint_dir = _arm_dir(root, arm)
    full = checkpoint_dir / f"training_state_games_{games}.pt"
    _atomic_torch_save(full, payload)
    model_path = root / ARTIFACT / "models" / f"{arm}_G{games}.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_torch_save(model_path, {
        "format_version": 1, "experiment_id": EXPERIMENT_ID,
        "arm_id": arm, "architecture": arm, "board_size": BOARD_SIZE,
        "n_in_row": N_IN_ROW, "games_completed": games,
        "environment_states": int(payload["environment_states"]),
        "simulations_per_move": SIMULATIONS, "c_puct": CPUCT,
        "config_sha256": payload["config_sha256"], "model_state": payload["model_state"],
    })
    return {"arm": arm, "games": games, "training_state_path": str(full.relative_to(root)),
            "model_path": str(model_path.relative_to(root)),
            "training_state_sha256": sha_file(full), "model_sha256": sha_file(model_path),
            "training_state_bytes": full.stat().st_size,
            "environment_states": int(payload["environment_states"]),
            "optimizer_updates": int(payload["update_count"]),
            "cumulative_cpu_seconds": float(payload["cumulative_cpu_seconds"]),
            "replay_rows": len(payload["replay_buffer"])}


def train_batch(root: str | Path = ROOT, *, arm: str, stop_games: int,
                max_games_this_call: int = SNAPSHOT_GAMES) -> dict[str, Any]:
    """Resume exactly and train through one durable batch boundary."""
    root = Path(root).resolve()
    write_registration(root)
    config = load_config(root)
    torch.set_num_threads(int(config["training"]["torch_intraop_threads"]))
    try:
        torch.set_num_interop_threads(int(config["training"]["torch_intraop_threads"]))
    except RuntimeError:
        pass
    if arm not in {"N1_CNN", "N2_ResNet"}:
        raise ValueError("arm must be N1_CNN or N2_ResNet")
    if stop_games < 0 or stop_games > TARGET_GAMES:
        raise ValueError("stop_games is outside 0..5000")
    arm_dir = _arm_dir(root, arm)
    arm_dir.mkdir(parents=True, exist_ok=True)
    current_path = arm_dir / "training_state.pt"
    progress_path = root / ARTIFACT / "results" / f"{arm}_progress.json"
    history_path = root / ARTIFACT / "results/training" / f"{arm}.jsonl"
    model = make_model(arm, SEED)
    process_start = time.process_time()
    if current_path.is_file():
        games, states, updates, lr_multiplier, replay, cpu_base, last_metrics = _load_checkpoint(
            current_path, model, arm, config["config_sha256"])
    else:
        random.seed(SEED)
        np.random.seed(SEED & 0xFFFFFFFF)
        torch.manual_seed(SEED)
        games = states = updates = 0
        lr_multiplier = 1.0
        replay = deque(maxlen=10_000)
        cpu_base = 0.0
        last_metrics = {}
        initial = _checkpoint_payload(model, arm, config["config_sha256"], 0, 0, 0,
                                      lr_multiplier, replay, 0.0, last_metrics)
        _atomic_torch_save(current_path, initial)
        _atomic_torch_save(arm_dir / "node_0.pt", initial)

    # The checkpoint is an after-update boundary. Complete raw games after it are
    # replayed deterministically in order, restoring optimizer/RNG state exactly.
    old_progress_cpu = 0.0
    old_progress_games = games
    if progress_path.is_file():
        try:
            old_progress = json.loads(progress_path.read_text(encoding="utf-8"))
            if old_progress.get("arm") == arm:
                old_progress_cpu = float(old_progress.get("cumulative_cpu_seconds", 0.0))
                old_progress_games = int(old_progress.get("games_completed", games))
        except (ValueError, OSError):
            pass
    cpu_base = max(cpu_base, old_progress_cpu)
    session_recovered_game_cpu = 0.0
    game_history = root / ARTIFACT / "raw/selfplay" / arm
    game_history.mkdir(parents=True, exist_ok=True)
    game_cpu_by_id: dict[str, float] = {}
    if history_path.is_file():
        for line in history_path.read_text(encoding="utf-8").splitlines():
            if line:
                row = json.loads(line)
                game_cpu_by_id[str(row["game_id"])] = float(row.get("game_cpu_seconds", 0.0))

    completed_this_call = 0
    milestones: list[dict[str, Any]] = []
    boundary = min(int(stop_games), games + max(1, int(max_games_this_call)))
    config_training = config["training"]
    while games < boundary:
        game_id = f"{arm}-game-{games:05d}"
        game_path = game_history / f"{game_id}.json"
        sample_path = game_path.with_suffix(".npz")
        replaying_pending = game_path.is_file() and sample_path.is_file()
        if replaying_pending:
            record = json.loads(game_path.read_text(encoding="utf-8"))
            if record.get("game_id") != game_id or int(record.get("seed", -1)) != SEED + games * 10007:
                raise ValueError("pending raw self-play record does not match the deterministic game sequence")
            play_data = _load_game_samples(game_path)
            if games >= old_progress_games:
                # Crash occurred after the raw game was made but before the
                # durable progress JSON counted it. Otherwise its CPU is already
                # represented by old_progress_cpu.
                session_recovered_game_cpu += float(record.get("runner_cpu_seconds", 0.0))
        else:
            # A partial artifact cannot be reused. Remove only this experiment's
            # incomplete file and regenerate it at the same index/seed.
            if game_path.exists():
                game_path.unlink()
            if sample_path.exists():
                sample_path.unlink()
            game_seed = SEED + games * 10007
            record, states_arr, probs_arr, values_arr = _run_game(
                size=BOARD_SIZE, n_in_row=N_IN_ROW, simulations=SIMULATIONS,
                model=model, game_id=game_id, seed=game_seed, opening=[],
            )
            _save_game(root, arm, record, states_arr, probs_arr, values_arr, artifact_dir=ARTIFACT)
            play_data = [(states_arr[i], probs_arr[i], float(values_arr[i])) for i in range(len(values_arr))]
        record_cpu = float(record.get("runner_cpu_seconds", 0.0))
        replay.extend(augment_reference_data(play_data))
        loss = entropy = 0.0
        update_cpu = 0.0
        if len(replay) > int(config_training["batch_size"]):
            update_started = time.process_time()
            loss, entropy, lr_multiplier = _policy_update(
                model, replay, batch_size=int(config_training["batch_size"]),
                epochs=int(config_training["maximum_epochs_per_update"]),
                learning_rate=float(config_training["learning_rate"]),
                kl_target=float(config_training["kl_target"]), lr_multiplier=lr_multiplier,
            )
            update_cpu = time.process_time() - update_started
            updates += 1
        games += 1
        states += int(record["training_state_count"])
        completed_this_call += 1
        metric_row = {
            "experiment_id": EXPERIMENT_ID, "arm": arm, "architecture": arm,
            "game_count": games, "game_id": game_id, "seed": int(record["seed"]),
            "training_state_count": int(record["training_state_count"]),
            "environment_states_cumulative": states, "optimizer_updates": updates,
            "replay_samples": len(replay), "loss": float(loss),
            "policy_loss": float(getattr(model, "last_policy_loss", 0.0)),
            "value_loss": float(getattr(model, "last_value_loss", 0.0)),
            "policy_entropy": float(entropy), "lr_multiplier": float(lr_multiplier),
            "game_cpu_seconds": record_cpu, "update_cpu_seconds": float(update_cpu),
            "game_runner_wall_seconds": float(record.get("runner_wall_seconds", 0.0)),
            "game_move_count": int(record["move_count"]),
            "outcome": str(record["outcome"]), "winner_color": record["winner_color"],
            "cumulative_cpu_seconds": cpu_base + session_recovered_game_cpu + time.process_time() - process_start,
        }
        _upsert_jsonl(history_path, metric_row)
        total_cpu = cpu_base + session_recovered_game_cpu + time.process_time() - process_start
        last_metrics = metric_row
        atomic_json(progress_path, {
            "format_version": 1, "experiment_id": EXPERIMENT_ID, "arm": arm,
            "games_completed": games, "environment_states": states, "optimizer_updates": updates,
            "replay_samples": len(replay), "last_game_id": game_id,
            "cumulative_cpu_seconds": total_cpu, "phase": "training",
            "completed": games == TARGET_GAMES, "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        })

        payload = None
        if games % SNAPSHOT_GAMES == 0 or games in CHECKPOINT_GAMES:
            payload = _checkpoint_payload(model, arm, config["config_sha256"], games, states, updates,
                                          lr_multiplier, replay, total_cpu, last_metrics)
            _atomic_torch_save(current_path, payload)
        if games % 1_000 == 0:
            if payload is None:
                payload = _checkpoint_payload(model, arm, config["config_sha256"], games, states, updates,
                                              lr_multiplier, replay, total_cpu, last_metrics)
                _atomic_torch_save(current_path, payload)
            milestones.append(_save_milestone(root, arm, payload))

    return {
        "arm": arm, "games_before": games - completed_this_call,
        "games_completed": games, "games_in_this_batch": completed_this_call,
        "environment_states": states, "optimizer_updates": updates,
        "replay_rows": len(replay), "cumulative_cpu_seconds": cpu_base + session_recovered_game_cpu + time.process_time() - process_start,
        "last_game": last_metrics, "milestones": milestones,
        "training_state_sha256": sha_file(current_path), "training_state_path": str(current_path),
    }


def preflight(root: str | Path = ROOT) -> dict[str, Any]:
    """Measure environment plus representative 400-simulation self-play costs."""
    root = Path(root).resolve()
    write_registration(root)
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    arms = []
    for arm in ("N1_CNN", "N2_ResNet"):
        model = make_model(arm, SEED + 9_000_000)
        model.network.eval()
        started_cpu = time.process_time()
        record, states, probs, values = _run_game(
            size=BOARD_SIZE, n_in_row=N_IN_ROW, simulations=SIMULATIONS,
            model=model, game_id=f"E3_PREFLIGHT_{arm}", seed=SEED + 9_000_000 + (0 if arm == "N1_CNN" else 1), opening=[],
        )
        selfplay_cpu = time.process_time() - started_cpu
        # One discarded synthetic minibatch measures the real model/optimizer path
        # without adding teacher data or altering the registered training state.
        batch_states = np.repeat(states[:1], 512, axis=0).astype(np.float32)
        batch_probs = np.full((512, BOARD_SIZE * BOARD_SIZE), 1.0 / (BOARD_SIZE * BOARD_SIZE), dtype=np.float32)
        batch_values = np.zeros(512, dtype=np.float32)
        started_update = time.process_time()
        loss, entropy = model.train_step(batch_states, batch_probs, batch_values, 0.002)
        update_cpu = time.process_time() - started_update
        arms.append({
            "arm": arm, "architecture": arm, "parameter_count": parameter_count(model),
            "preflight_game_moves": int(record["move_count"]),
            "preflight_game_states": int(record["training_state_count"]),
            "configured_simulations_per_move": SIMULATIONS,
            "actual_first_root_visits": int(record.get("first_decision_root_action_visits", 0)),
            "mean_search_cpu_seconds": float(record["mean_search_cpu_seconds"]),
            "mean_tree_depth": float(record["mean_tree_depth"]),
            "selfplay_cpu_seconds": float(selfplay_cpu),
            "cpu_seconds_per_training_position": float(selfplay_cpu / max(1, int(record["training_state_count"]))),
            "one_512_batch_update_cpu_seconds": float(update_cpu),
            "discarded_loss": float(loss), "discarded_entropy": float(entropy),
        })
    rates = {item["arm"]: item["selfplay_cpu_seconds"] + item["one_512_batch_update_cpu_seconds"]
             for item in arms}
    projected_arm_hours = {}
    for item in arms:
        expected_moves = 0.5 * (arms[0]["preflight_game_moves"] + arms[1]["preflight_game_moves"])
        per_game = item["selfplay_cpu_seconds"] + item["one_512_batch_update_cpu_seconds"]
        projected_arm_hours[item["arm"]] = per_game * TARGET_GAMES / 3600.0
    total = sum(projected_arm_hours.values())
    result = {
        "experiment_id": EXPERIMENT_ID, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "cpu_count_os": os.cpu_count(), "cpu_count_available": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
            "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
            "memory_bytes": _mem_available_bytes(), "disk_bytes_available": os.statvfs(root).f_bavail * os.statvfs(root).f_frsize,
            "python": __import__("platform").python_version(), "pytorch": torch.__version__,
        },
        "arms": arms, "projected_cpu_hours_by_arm": projected_arm_hours,
        "projected_total_training_cpu_hours": total,
        "optimistic_cpu_hours": total * 0.75,
        "normal_cpu_hours": total,
        "conservative_cpu_hours": total * 1.75,
        "estimate_method": "one actual 9x9 PUCT-400 self-play game and one discarded 512-sample optimizer update per architecture; uses measured per-game CPU as normal and 0.75x/1.75x bounds; periodically recalibrate from completed training games",
        "cpu_budget_hours": CPU_BUDGET_HOURS,
        "selected_training_threads": 1,
        "formal_training_started": False,
    }
    atomic_json(root / ARTIFACT / "results/preflight.json", result)
    return result


def _mem_available_bytes() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="V7.4 E3 CNN/ResNet AlphaZero training")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("preflight")
    train = sub.add_parser("train")
    train.add_argument("--arm", choices=("N1_CNN", "N2_ResNet"), required=True)
    train.add_argument("--stop-games", type=int, required=True)
    train.add_argument("--max-games-this-call", type=int, default=SNAPSHOT_GAMES)
    args = parser.parse_args()
    if args.command == "preflight":
        result = preflight()
    else:
        result = train_batch(arm=args.arm, stop_games=args.stop_games,
                             max_games_this_call=args.max_games_this_call)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

