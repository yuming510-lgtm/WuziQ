"""V7.3 frozen-model comparison of the Codex serial and Work P6 routes."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import time
from typing import Any, Iterator
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from . import v5_evaluation as v5_eval
from . import v6_8_tournament as engine
from .v5_reference import ReferencePolicyValueNet, instrumented_player, make_board

ROOT = Path(__file__).resolve().parents[3]
ARTIFACT = Path("research/g_v7_3")
EXPERIMENT_ID = "wuziq-alphazero-g-v7-3-serial-vs-parallel"
BRANCH = "research/alphazero-g-v7-3-serial-vs-parallel"
V6_9_COMMIT = "ee21194909002628318f7b0bb546aec63e8936d0"
V7_1_COMMIT = "aa6ce6725beb98fb917ccf406db87a67599e69dd"
WORK_TRAINING_BASE = "9d2ac584c69d3e5f40ae7dc5dbb63697e3117068"
STAGES = (25_000, 30_000, 35_000, 40_000, 45_000, 50_000)
E2_STAGES = (30_000, 40_000, 50_000)
OPPONENTS = ("A", "B@50ms", "C@50ms", "C@200ms")
BOARD_SIZE, N_IN_ROW, SIMULATIONS = 9, 5, 400
E1_OPENINGS, E2_OPENINGS, OPENING_PLIES = 20, 40, 6
PLANNED_E1, PLANNED_E2, PLANNED_GAMES = 960, 240, 1200
DRIVE_FOLDER_ID = "1-Dqn8xFXnvf6synfb2cFczVVhAGxy1y8"
BOOTSTRAP_REPS = 10_000
_THREADS_CONFIGURED = False


def artifact_path(root: str | Path = ROOT) -> Path:
    return Path(root).resolve() / ARTIFACT


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    with temp.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temp, path)


def _configure_engine() -> None:
    engine.ARTIFACT = ARTIFACT
    engine.MODELS = STAGES
    engine.OPPONENTS = OPPONENTS
    engine.SIMULATIONS = SIMULATIONS
    engine._game_id = _e1_game_id


def _slug(value: str) -> str:
    return value.replace("@", "").replace("-", "")


def _e1_game_id(games: int, opponent: str, opening_index: int, color: str) -> str:
    return f"V73_E1_Work_G{games}_vs_{_slug(opponent)}_opening_{opening_index:02d}_{color}"


def _e2_game_id(games: int, opening_index: int, color: str) -> str:
    return f"V73_E2_Serial_vs_Work_G{games}_opening_{opening_index:02d}_{color}"


def _game_path(root: Path, game_id: str) -> Path:
    return root / ARTIFACT / "results/games" / f"{game_id}.json"


def _model_path(root: Path, family: str, games: int) -> Path:
    filename = f"G{games}.pt" if family == "Work P6 parallel" else f"serial_G{games}.pt"
    return root / ARTIFACT / "models" / filename


def _set_threads() -> None:
    global _THREADS_CONFIGURED
    if _THREADS_CONFIGURED:
        return
    torch.set_num_threads(3)
    torch.set_num_interop_threads(3)
    _THREADS_CONFIGURED = True


def _read_schedule(root: Path, name: str) -> dict[str, Any]:
    return json.loads((root / ARTIFACT / "config" / name).read_text(encoding="utf-8"))


def _extract_openings(node: Any) -> list[list[dict[str, Any]]]:
    found: list[list[dict[str, Any]]] = []
    if isinstance(node, dict):
        for key in ("opening", "opening_moves", "moves"):
            value = node.get(key)
            if isinstance(value, list) and value and all(
                isinstance(move, dict) and {"row", "col", "player"} <= set(move) for move in value
            ):
                # A game's stored "moves" contains the opening followed by play.
                # Compare only the registered six-ply prefix against prior games.
                found.append(value[:OPENING_PLIES] if key == "moves" else value)
        for key, value in node.items():
            if key in {"opening", "opening_moves", "moves"}:
                continue
            if isinstance(value, (dict, list)):
                found.extend(_extract_openings(value))
    elif isinstance(node, list):
        for item in node:
            found.extend(_extract_openings(item))
    return found


def _scan_historical_openings(root: Path) -> dict[str, Any]:
    roots = sorted({root, *(path for path in root.parent.glob("WuziQ*") if path.is_dir())})
    seen_paths: set[Path] = set()
    keys: set[str] = set()
    parsed = 0
    errors: list[dict[str, str]] = []
    for scan_root in roots:
        for path in scan_root.rglob("*.json"):
            if ARTIFACT.as_posix() in path.as_posix():
                continue
            if not ("opening" in path.name.lower() or "/games/" in path.as_posix() or "/matches/" in path.as_posix()):
                continue
            resolved = path.resolve()
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            try:
                node = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                errors.append({"path": str(path), "error": type(exc).__name__})
                continue
            parsed += 1
            for moves in _extract_openings(node):
                if len(moves) >= OPENING_PLIES:
                    keys.add(v5_eval.opening_key(moves, BOARD_SIZE))
    return {"scan_roots": [str(path) for path in roots], "parsed_json_files": parsed,
            "unique_d4_openings": len(keys), "opening_keys": sorted(keys), "parse_errors": errors}


def _validate_opening(opening: dict[str, Any]) -> None:
    if len(opening.get("moves", [])) != OPENING_PLIES:
        raise ValueError("direct-match opening must contain six plies")
    board = make_board(BOARD_SIZE, N_IN_ROW, 0)
    oracle = v5_eval._IndependentRuleBoard(BOARD_SIZE, N_IN_ROW)
    expected = "B"
    for move in opening["moves"]:
        color = str(move["player"])
        row, col = int(move["row"]), int(move["col"])
        flat = row * BOARD_SIZE + col
        if color != expected or flat not in board.availables or oracle.get((row, col)) is not None:
            raise ValueError("direct-match opening is illegal")
        board.do_move(flat)
        oracle.place_stone(color, (row, col))
        if board.game_end()[0] or oracle.check_victory((row, col), color):
            raise ValueError("direct-match opening is terminal")
        expected = "W" if expected == "B" else "B"


def _make_e2_schedule(root: Path) -> dict[str, Any]:
    known = _scan_historical_openings(root)
    known_keys = set(known["opening_keys"])
    if known["parse_errors"]:
        raise ValueError(f"historical opening scan had {len(known['parse_errors'])} unreadable files")
    seed = 731_301
    selected: list[dict[str, Any]] | None = None
    while seed < 731_601:
        pool = v5_eval.generate_opening_pool(size=BOARD_SIZE, n_in_row=N_IN_ROW,
                                             groups=E2_OPENINGS, plies=OPENING_PLIES, seed=seed)
        keys = [v5_eval.opening_key(item["moves"], BOARD_SIZE) for item in pool]
        if len(set(keys)) == E2_OPENINGS and not set(keys).intersection(known_keys):
            selected = pool
            break
        seed += 1
    if selected is None:
        raise RuntimeError("could not generate 40 new openings disjoint from stored historical evaluations")
    for index, opening in enumerate(selected):
        opening["opening_group_id"] = f"v7.3-direct-{seed}-{index:03d}"
        opening["seed"] = seed + index
        _validate_opening(opening)
    keys = [v5_eval.opening_key(item["moves"], BOARD_SIZE) for item in selected]
    return {
        "experiment_id": EXPERIMENT_ID, "board_size": BOARD_SIZE, "n_in_row": N_IN_ROW,
        "opening_plies": OPENING_PLIES, "opening_groups": E2_OPENINGS,
        "games_per_stage": E2_OPENINGS * 2, "candidate": "Codex serial", "opponent": "Work P6 parallel",
        "stages": list(E2_STAGES), "simulations_per_move": SIMULATIONS,
        "seed": seed, "black_white_swapped": True,
        "opening_schedule_sha256": sha_bytes(json.dumps(selected, sort_keys=True).encode()),
        "opening_key_sha256s": [sha_bytes(key.encode()) for key in keys],
        "d4_opening_overlap_with_scanned_history": 0,
        "history_scan": {key: value for key, value in known.items() if key != "opening_keys"},
        "openings": selected,
    }


def _resources(root: Path) -> dict[str, Any]:
    def read(path: str) -> str | None:
        try:
            return Path(path).read_text(encoding="utf-8").strip()
        except OSError:
            return None
    disk = shutil.disk_usage(root)
    try:
        affinity = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = None
    try:
        memory_total = int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                                if line.startswith("MemTotal:"))) * 1024
    except (OSError, StopIteration, ValueError):
        memory_total = None
    return {
        "cpu_model": next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                           if line.startswith("model name")), "unknown"),
        "visible_cpu_count": os.cpu_count(), "process_cpu_affinity": affinity,
        "cpu_quota": read("/sys/fs/cgroup/cpu.max"), "memory_limit_bytes": read("/sys/fs/cgroup/memory.max"),
        "memory_current_bytes": read("/sys/fs/cgroup/memory.current"),
        "memory_total_bytes": memory_total,
        "disk_total_bytes": disk.total, "disk_free_bytes": disk.free,
        "python": __import__("sys").version, "torch": str(torch.__version__),
        "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
        "cuda_available": bool(torch.cuda.is_available()),
        "evaluation_cpu_affinity_target": "first two available CPUs to approximate V7.1's recorded two-core quota",
        "v7_1_reference": json.loads((root / "research/g_v7_1/config/resources_preflight.json").read_text()),
    }


def prepare(root: str | Path = ROOT) -> dict[str, Any]:
    root = Path(root).resolve()
    _set_threads()
    artifact = root / ARTIFACT
    for part in ("config", "models", "results/games", "results/summaries", "charts", "recovery/snapshots"):
        (artifact / part).mkdir(parents=True, exist_ok=True)
    audit_path = artifact / "config/checkpoint_audit.json"
    manifest = json.loads(audit_path.read_text(encoding="utf-8"))
    for row in manifest["checkpoints"]:
        path = root / row["model_path"]
        if not path.is_file() or sha_file(path) != row["model_sha256"]:
            raise ValueError(f"registered model missing or changed: {row['model_path']}")
    e1_source = root / "research/g_v7_1/config/opening_schedule.json"
    e1_schedule = json.loads(e1_source.read_text(encoding="utf-8"))
    if len(e1_schedule.get("openings", [])) != E1_OPENINGS:
        raise ValueError("V7.1 no longer contains the registered 20-opening schedule")
    e1_path = artifact / "config/e1_opening_schedule.json"
    if e1_path.exists():
        saved = json.loads(e1_path.read_text(encoding="utf-8"))
        if saved["opening_schedule_sha256"] != e1_schedule["opening_schedule_sha256"]:
            raise ValueError("V7.3 E1 schedule changed after registration")
    else:
        shutil.copy2(e1_source, e1_path)
    e2_path = artifact / "config/e2_opening_schedule.json"
    if e2_path.exists():
        e2_schedule = json.loads(e2_path.read_text(encoding="utf-8"))
        if len(e2_schedule.get("openings", [])) != E2_OPENINGS or e2_schedule.get("d4_opening_overlap_with_scanned_history") != 0:
            raise ValueError("existing E2 opening schedule failed its frozen registration")
    else:
        e2_schedule = _make_e2_schedule(root)
        atomic_json(e2_path, e2_schedule)
    _configure_engine()
    resources = _resources(root)
    atomic_json(artifact / "config/resources_preflight.json", resources)
    registration = {
        "experiment_id": EXPERIMENT_ID, "branch": BRANCH, "evaluation_base_commit": V7_1_COMMIT,
        "codex_training_commit": V6_9_COMMIT, "work_training_code_base_commit": WORK_TRAINING_BASE,
        "training": False, "models_frozen": True, "route_stages": list(STAGES),
        "e1_models": [f"Work P6 G{games}" for games in STAGES],
        "e1_opponents": list(OPPONENTS), "e1_games": PLANNED_E1,
        "e1_games_per_condition": 40, "e1_paired_openings": 20,
        "e1_opening_schedule_sha256": e1_schedule["opening_schedule_sha256"],
        "e2_stages": list(E2_STAGES), "e2_games": PLANNED_E2,
        "e2_games_per_stage": 80, "e2_paired_openings": 40,
        "e2_opening_schedule_sha256": e2_schedule["opening_schedule_sha256"],
        "all_model_moves_puct": SIMULATIONS, "planned_games_total": PLANNED_GAMES,
        "checkpoint_audit_sha256": sha_file(audit_path),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(artifact / "config/registration.json", registration)
    _refresh_progress(root)
    return {"registration": registration, "checkpoint_models": len(manifest["checkpoints"]),
            "e1_schedule_sha256": e1_schedule["opening_schedule_sha256"],
            "e2_schedule_sha256": e2_schedule["opening_schedule_sha256"],
            "e2_opening_groups": len(e2_schedule["openings"]), "resources": resources}


def _save_game(root: Path, row: dict[str, Any]) -> None:
    atomic_json(_game_path(root, row["game_id"]), row)
    _refresh_progress(root, row["game_id"])


def _refresh_progress(root: Path, last_game_id: str | None = None) -> dict[str, Any]:
    artifact = root / ARTIFACT
    paths = sorted((artifact / "results/games").glob("V73_*.json"))
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    e1_count = sum(row.get("phase") == "E1" for row in rows)
    e2_count = sum(row.get("phase") == "E2" for row in rows)
    cpu_seconds = sum(float(row.get("total_cpu_seconds", 0.0)) for row in rows)
    progress = {
        "experiment_id": EXPERIMENT_ID, "completed_games": len(rows),
        "completed_e1_games": e1_count, "completed_e2_games": e2_count,
        "planned_games": PLANNED_GAMES, "last_game_id": last_game_id,
        "cumulative_game_cpu_seconds": round(cpu_seconds, 6),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(artifact / "results/progress.json", progress)
    return progress


def _e1_row(root: Path, games: int, opponent: str, opening: dict[str, Any], index: int,
            color: str, seed: int, cache: dict[int, ReferencePolicyValueNet]) -> dict[str, Any]:
    row = engine.play_match(root=root, games=games, opponent=opponent, opening=opening,
                            opening_index=index, candidate_color=color, seed=seed,
                            model_cache=cache)
    row.update({"experiment_id": EXPERIMENT_ID, "phase": "E1", "candidate": f"Work P6 G{games}",
                "candidate_family": "Work P6 parallel", "evaluation_branch": BRANCH,
                "evaluation_base_commit": V7_1_COMMIT,
                "training_update_count": games - 1, "training_states": _checkpoint_row("Work P6 parallel", games)["environment_states"]})
    return row


def _checkpoint_row(family: str, games: int) -> dict[str, Any]:
    audit = json.loads((ROOT / ARTIFACT / "config/checkpoint_audit.json").read_text(encoding="utf-8"))
    return next(row for row in audit["checkpoints"] if row["family"] == family and int(row["games"]) == games)


def _make_pairwise_agent(root: Path, family: str, games: int,
                         cache: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
    key = (family, games)
    if key not in cache:
        path = _model_path(root, family, games)
        node = torch.load(path, map_location="cpu", weights_only=False)
        if int(node.get("game_count", -1)) != games or int(node.get("optimizer_updates", -1)) != games - 1:
            raise ValueError(f"{family} G{games} model metadata mismatch")
        model = ReferencePolicyValueNet(BOARD_SIZE, seed=590_501)
        model.load_policy_param(node["model_state"])
        model.network.eval()
        cache[key] = {"kind": "G", "games": games, "family": family,
                      "player": instrumented_player(model.policy_value_fn, c_puct=5.0,
                                                    n_playout=SIMULATIONS, is_selfplay=False)}
    return cache[key]


def _pairwise_row(root: Path, games: int, opening: dict[str, Any], index: int,
                  serial_color: str, seed: int,
                  cache: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
    if serial_color not in {"B", "W"}:
        raise ValueError("serial candidate color must be B or W")
    serial = _make_pairwise_agent(root, "Codex serial", games, cache)
    work = _make_pairwise_agent(root, "Work P6 parallel", games, cache)
    serial_path, work_path = _model_path(root, "Codex serial", games), _model_path(root, "Work P6 parallel", games)
    serial_sha, work_sha = sha_file(serial_path), sha_file(work_path)
    board = make_board(BOARD_SIZE, N_IN_ROW, 0)
    oracle = v5_eval._IndependentRuleBoard(BOARD_SIZE, N_IN_ROW)
    stored_moves: list[dict[str, Any]] = []
    expected = "B"
    for move in opening["moves"]:
        color = str(move["player"])
        row, col = int(move["row"]), int(move["col"])
        if color != expected or row * BOARD_SIZE + col not in board.availables or oracle.get((row, col)) is not None:
            raise ValueError("registered E2 opening is illegal")
        board.do_move(row * BOARD_SIZE + col)
        oracle.place_stone(color, (row, col))
        if board.game_end()[0] or oracle.check_victory((row, col), color):
            raise ValueError("registered E2 opening is terminal")
        stored_moves.append({"player": color, "row": row, "col": col, "opening": True})
        expected = "W" if expected == "B" else "B"
    np.random.seed(int(seed) & 0xFFFFFFFF)
    rng = np.random.default_rng(int(seed))
    start_cpu, start_wall = time.process_time(), time.perf_counter()
    serial_cpu = work_cpu = 0.0
    winner: str | None = None
    termination = ""
    while True:
        color = "B" if int(board.current_player) == 1 else "W"
        is_serial = color == serial_color
        agent = serial if is_serial else work
        move_seed = int(rng.integers(0, 2**31 - 1))
        coord, metrics = engine._choose(agent, board, color, move_seed)
        row, col = int(coord[0]), int(coord[1])
        flat = row * BOARD_SIZE + col
        if flat not in board.availables or oracle.get((row, col)) is not None:
            raise ValueError(f"illegal PUCT move {(row, col)} in E2")
        board.do_move(flat)
        oracle.place_stone(color, (row, col))
        actor = f"Codex serial G{games}" if is_serial else f"Work P6 G{games}"
        stored_moves.append({"player": color, "row": row, "col": col, "opening": False,
                             "actor": actor, **metrics})
        if is_serial:
            serial_cpu += float(metrics["cpu_seconds"])
        else:
            work_cpu += float(metrics["cpu_seconds"])
        engine_end, engine_winner = board.game_end()
        oracle_win = oracle.check_victory((row, col), color)
        if bool(engine_end) != bool(oracle_win or oracle.is_full()):
            raise AssertionError("Gomoku engine and independent rule oracle disagree in E2")
        if oracle_win:
            winner, termination = color, "five_in_row"
            if engine_winner != (1 if color == "B" else 2):
                raise AssertionError("engine and independent E2 winner disagree")
            break
        if oracle.is_full():
            winner, termination = None, "full_board"
            break
    points = 0.5 if winner is None else 1.0 if winner == serial_color else 0.0
    return {
        "format_version": 1, "experiment_id": EXPERIMENT_ID, "phase": "E2",
        "game_id": _e2_game_id(games, index, serial_color), "candidate": f"Codex serial G{games}",
        "candidate_family": "Codex serial", "candidate_games": games,
        "opponent": f"Work P6 G{games}", "opponent_family": "Work P6 parallel",
        "candidate_model_sha256": serial_sha, "opponent_model_sha256": work_sha,
        "board_size": BOARD_SIZE, "n_in_row": N_IN_ROW,
        "candidate_config": {"engine": "V6 standard AlphaZero reference", "configured_simulations": SIMULATIONS,
                             "actual_root_action_visits": SIMULATIONS - 1, "c_puct": 5.0,
                             "root_noise": False, "temperature": 1e-3},
        "opponent_config": {"engine": "V6 standard AlphaZero reference", "configured_simulations": SIMULATIONS,
                            "actual_root_action_visits": SIMULATIONS - 1, "c_puct": 5.0,
                            "root_noise": False, "temperature": 1e-3},
        "opening_group_id": opening["opening_group_id"], "opening_index": index,
        "opening_seed": int(opening["seed"]), "opening": opening["moves"],
        "seed": int(seed), "candidate_color": serial_color, "winner_color": winner,
        "points": points, "termination": termination, "moves": stored_moves,
        "move_count": len(stored_moves), "candidate_cpu_seconds": serial_cpu,
        "opponent_cpu_seconds": work_cpu, "total_cpu_seconds": time.process_time() - start_cpu,
        "total_wall_seconds": time.perf_counter() - start_wall,
        "evaluation_branch": BRANCH, "weights_frozen": True,
    }


def _expected_seed(schedule: dict[str, Any], index: int, color: str) -> int:
    return int(schedule["seed"] * 100 + index * 2 + (0 if color == "B" else 1))


def run_preflight(root: str | Path = ROOT) -> dict[str, Any]:
    root = Path(root).resolve()
    prepare(root)
    _set_threads()
    _configure_engine()
    e1 = _read_schedule(root, "e1_opening_schedule.json")
    e2 = _read_schedule(root, "e2_opening_schedule.json")
    rows: list[dict[str, Any]] = []
    cache: dict[int, ReferencePolicyValueNet] = {}
    for opponent in OPPONENTS:
        color = "B"
        seed = _expected_seed(e1, 0, color)
        game_id = _e1_game_id(50_000, opponent, 0, color)
        path = _game_path(root, game_id)
        if path.exists():
            row = json.loads(path.read_text(encoding="utf-8"))
        else:
            row = _e1_row(root, 50_000, opponent, e1["openings"][0], 0, color, seed, cache)
            _save_game(root, row)
        rows.append(row)
    pair_cache: dict[tuple[str, int], dict[str, Any]] = {}
    for games in E2_STAGES:
        for color in ("B", "W"):
            seed = _expected_seed(e2, 0, color)
            game_id = _e2_game_id(games, 0, color)
            path = _game_path(root, game_id)
            if path.exists():
                row = json.loads(path.read_text(encoding="utf-8"))
            else:
                row = _pairwise_row(root, games, e2["openings"][0], 0, color, seed, pair_cache)
                _save_game(root, row)
            rows.append(row)
    e1_seconds = {opponent: next(float(row["total_cpu_seconds"]) for row in rows
                                 if row.get("phase") == "E1" and row.get("opponent") == opponent)
                  for opponent in OPPONENTS}
    e2_seconds = {games: [float(row["total_cpu_seconds"]) for row in rows
                          if row.get("phase") == "E2" and row.get("candidate_games") == games]
                  for games in E2_STAGES}
    estimated_e1_seconds = sum(e1_seconds[opponent] * 240 for opponent in OPPONENTS)
    estimated_e2_seconds = sum(float(np.mean(e2_seconds[games])) * 80 for games in E2_STAGES)
    estimated_total = estimated_e1_seconds + estimated_e2_seconds
    preflight = {
        "experiment_id": EXPERIMENT_ID, "official_pilot_games_included": [row["game_id"] for row in rows],
        "official_pilot_game_count": len(rows), "pilot_cpu_seconds_by_e1_opponent": e1_seconds,
        "pilot_cpu_seconds_by_e2_stage_and_color": e2_seconds,
        "estimated_cpu_seconds": {"e1": estimated_e1_seconds, "e2": estimated_e2_seconds,
                                  "total": estimated_total},
        "estimated_cpu_hours": {"optimistic_0_75x": estimated_total * 0.75 / 3600,
                                 "central_1x": estimated_total / 3600,
                                 "conservative_1_5x": estimated_total * 1.5 / 3600},
        "estimated_wall_hours_at_two_cpu_cores": estimated_total / 3600 / 2,
        "budget_guidance_hours": 15,
        "estimate_method": "scheduled pilot games are part of the 960+240 official results; extrapolated per opponent/stage",
        "estimate_limit": "small pilot sample; opening and game-length variance remains",
        "weights_frozen": True, "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(root / ARTIFACT / "results/preflight.json", preflight)
    return preflight


def _iter_tasks(root: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    e1 = _read_schedule(root, "e1_opening_schedule.json")
    e2 = _read_schedule(root, "e2_opening_schedule.json")
    for games in STAGES:
        for opponent in OPPONENTS:
            for index, opening in enumerate(e1["openings"]):
                for color in ("B", "W"):
                    yield "E1", {"games": games, "opponent": opponent, "opening": opening,
                                 "index": index, "color": color,
                                 "seed": _expected_seed(e1, index, color)}
    for games in E2_STAGES:
        for index, opening in enumerate(e2["openings"]):
            for color in ("B", "W"):
                yield "E2", {"games": games, "opening": opening, "index": index,
                             "color": color, "seed": _expected_seed(e2, index, color)}


def _verify_existing(row: dict[str, Any], phase: str, task: dict[str, Any], root: Path) -> None:
    if phase == "E1":
        games, opponent = int(task["games"]), str(task["opponent"])
        model_sha = sha_file(_model_path(root, "Work P6 parallel", games))
        expected_id = _e1_game_id(games, opponent, int(task["index"]), task["color"])
        expected = {"game_id": expected_id, "candidate_games": games, "opponent": opponent,
                    "opening_group_id": task["opening"]["opening_group_id"],
                    "candidate_color": task["color"], "seed": int(task["seed"]),
                    "candidate_model_sha256": model_sha, "phase": "E1"}
    else:
        games = int(task["games"])
        serial_sha = sha_file(_model_path(root, "Codex serial", games))
        work_sha = sha_file(_model_path(root, "Work P6 parallel", games))
        expected_id = _e2_game_id(games, int(task["index"]), task["color"])
        expected = {"game_id": expected_id, "candidate_games": games,
                    "opponent": f"Work P6 G{games}",
                    "opening_group_id": task["opening"]["opening_group_id"],
                    "candidate_color": task["color"], "seed": int(task["seed"]),
                    "candidate_model_sha256": serial_sha, "opponent_model_sha256": work_sha,
                    "phase": "E2"}
    for key, value in expected.items():
        if row.get(key) != value:
            raise ValueError(f"existing result conflicts with registered task: {expected_id} {key}")
    if row.get("termination") not in {"five_in_row", "full_board"} or row.get("move_count") != len(row.get("moves", [])):
        raise ValueError(f"existing game record is incomplete: {expected_id}")


def run_batch(root: str | Path = ROOT, *, max_new_games: int = 40) -> dict[str, Any]:
    root = Path(root).resolve()
    if max_new_games < 1:
        raise ValueError("max_new_games must be positive")
    prepare(root)
    _set_threads()
    _configure_engine()
    e1_schedule = _read_schedule(root, "e1_opening_schedule.json")
    e2_schedule = _read_schedule(root, "e2_opening_schedule.json")
    e1_cache: dict[int, ReferencePolicyValueNet] = {}
    e2_cache: dict[tuple[str, int], dict[str, Any]] = {}
    new_count, last_game_id = 0, None
    for phase, task in _iter_tasks(root):
        game_id = (_e1_game_id(task["games"], task["opponent"], task["index"], task["color"])
                   if phase == "E1" else _e2_game_id(task["games"], task["index"], task["color"]))
        path = _game_path(root, game_id)
        if path.is_file():
            row = json.loads(path.read_text(encoding="utf-8"))
            _verify_existing(row, phase, task, root)
            continue
        if new_count >= max_new_games:
            break
        if phase == "E1":
            row = _e1_row(root, task["games"], task["opponent"], task["opening"],
                          task["index"], task["color"], task["seed"], e1_cache)
            _verify_existing({**row, "phase": "E1"}, phase, task, root)
        else:
            row = _pairwise_row(root, task["games"], task["opening"], task["index"],
                                task["color"], task["seed"], e2_cache)
            _verify_existing(row, phase, task, root)
        _save_game(root, row)
        new_count += 1
        last_game_id = row["game_id"]
    progress = _refresh_progress(root, last_game_id)
    result = {"new_games": new_count, **progress}
    atomic_json(root / ARTIFACT / "results/last_batch.json", result)
    return result


def _bootstrap_ci(values: list[float], seed: int) -> list[float]:
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    draws = rng.integers(0, len(array), size=(BOOTSTRAP_REPS, len(array)))
    low, high = np.quantile(array[draws].mean(axis=1), [0.025, 0.975])
    return [float(low), float(high)]


def _paired_values(rows: list[dict[str, Any]]) -> list[float]:
    by_opening: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_opening[str(row["opening_group_id"])].append(row)
    values = []
    for opening_id, pair in sorted(by_opening.items()):
        if len(pair) != 2 or {row["candidate_color"] for row in pair} != {"B", "W"}:
            raise ValueError(f"incomplete black/white opening pair: {opening_id}")
        values.append(float(np.mean([float(row["points"]) for row in pair])))
    return values


def _summary(rows: list[dict[str, Any]], *, seed: int, expected_openings: int) -> dict[str, Any]:
    if not rows:
        raise ValueError("cannot summarize an empty condition")
    grouped = _paired_values(rows)
    wins = sum(float(row["points"]) == 1.0 for row in rows)
    losses = sum(float(row["points"]) == 0.0 for row in rows)
    draws = len(rows) - wins - losses
    black = [row for row in rows if row["candidate_color"] == "B"]
    white = [row for row in rows if row["candidate_color"] == "W"]
    return {
        "games": len(rows), "paired_openings": len(grouped),
        "wins": int(wins), "draws": int(draws), "losses": int(losses),
        "points": float(sum(float(row["points"]) for row in rows)),
        "score_rate": float(np.mean([float(row["points"]) for row in rows])),
        "black_score_rate": float(np.mean([float(row["points"]) for row in black])),
        "white_score_rate": float(np.mean([float(row["points"]) for row in white])),
        "paired_opening_score_rate": float(np.mean(grouped)),
        "paired_opening_bootstrap_ci95": _bootstrap_ci(grouped, seed),
        "mean_moves": float(np.mean([int(row["move_count"]) for row in rows])),
        "mean_candidate_cpu_seconds": float(np.mean([float(row["candidate_cpu_seconds"]) for row in rows])),
        "mean_opponent_cpu_seconds": float(np.mean([float(row["opponent_cpu_seconds"]) for row in rows])),
        "mean_game_cpu_seconds": float(np.mean([float(row["total_cpu_seconds"]) for row in rows])),
        "mean_game_wall_seconds": float(np.mean([float(row["total_wall_seconds"]) for row in rows])),
        "complete": len(rows) == expected_openings * 2 and len(grouped) == expected_openings,
    }


def _audit_e2_game(row: dict[str, Any], schedule: dict[str, Any]) -> None:
    if int(row.get("board_size", -1)) != BOARD_SIZE or int(row.get("n_in_row", -1)) != N_IN_ROW:
        raise ValueError(f"wrong E2 rules: {row.get('game_id')}")
    opening = schedule["openings"][int(row["opening_index"])]
    if row.get("opening_group_id") != opening["opening_group_id"] or row.get("opening") != opening["moves"]:
        raise ValueError("E2 game opening differs from pre-registered schedule")
    if len(row.get("moves", [])) != int(row.get("move_count", -1)):
        raise ValueError("E2 move count mismatch")
    board = make_board(BOARD_SIZE, N_IN_ROW, 0)
    oracle = v5_eval._IndependentRuleBoard(BOARD_SIZE, N_IN_ROW)
    expected = "B"
    winner = None
    terminal = False
    for index, move in enumerate(row["moves"]):
        color = str(move.get("player"))
        coord = (int(move["row"]), int(move["col"]))
        flat = coord[0] * BOARD_SIZE + coord[1]
        if terminal or color != expected or flat not in board.availables or oracle.get(coord) is not None:
            raise ValueError(f"illegal or post-terminal E2 move {index + 1}")
        is_opening = index < OPENING_PLIES
        if bool(move.get("opening")) != is_opening:
            raise ValueError("E2 opening flags differ from registered prefix")
        if is_opening:
            registered = opening["moves"][index]
            if (color, *coord) != (registered["player"], int(registered["row"]), int(registered["col"])):
                raise ValueError("E2 opening prefix changed")
        elif (int(move.get("configured_simulations", -1)) != SIMULATIONS
              or move.get("algorithm") != "AlphaZero-reference-PUCT"
              or int(move.get("root_action_visits", -1)) != SIMULATIONS - 1):
            raise ValueError("E2 PUCT move settings differ from registration")
        board.do_move(flat)
        oracle.place_stone(color, coord)
        oracle_win = oracle.check_victory(coord, color)
        engine_end, engine_winner = board.game_end()
        if bool(engine_end) != bool(oracle_win or oracle.is_full()):
            raise ValueError("E2 game engine and independent oracle disagree")
        if oracle_win:
            winner, terminal = color, True
            if engine_winner != (1 if color == "B" else 2):
                raise ValueError("E2 winner disagrees with engine")
        elif oracle.is_full():
            terminal = True
        expected = "W" if expected == "B" else "B"
    actual_termination = "five_in_row" if winner else "full_board" if oracle.is_full() else None
    if actual_termination != row.get("termination") or winner != row.get("winner_color"):
        raise ValueError("E2 termination/winner mismatch")
    expected_points = 0.5 if winner is None else 1.0 if winner == row["candidate_color"] else 0.0
    if float(row.get("points", -1)) != expected_points:
        raise ValueError("E2 points differ from independent outcome")


def audit(root: str | Path = ROOT) -> dict[str, Any]:
    root = Path(root).resolve()
    prepare(root)
    _configure_engine()
    e1_schedule = _read_schedule(root, "e1_opening_schedule.json")
    e2_schedule = _read_schedule(root, "e2_opening_schedule.json")
    paths = sorted((root / ARTIFACT / "results/games").glob("V73_*.json"))
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    ids = [row.get("game_id") for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate game IDs in V7.3 results")
    e1_rows, e2_rows = [], []
    for row in rows:
        if row.get("phase") == "E1":
            engine._replay_game(row, e1_schedule)
            e1_rows.append(row)
        elif row.get("phase") == "E2":
            _audit_e2_game(row, e2_schedule)
            e2_rows.append(row)
        else:
            raise ValueError(f"unknown V7.3 game phase: {row.get('game_id')}")
        _verify_result_model_hash(row, root)
    e1_counts = {(games, opponent): sum(r["candidate_games"] == games and r["opponent"] == opponent for r in e1_rows)
                 for games in STAGES for opponent in OPPONENTS}
    e2_counts = {games: sum(r["candidate_games"] == games for r in e2_rows) for games in E2_STAGES}
    e1_pairs = all(count == 40 for count in e1_counts.values())
    e2_pairs = all(count == 80 for count in e2_counts.values())
    e1_keys = {v5_eval.opening_key(item["moves"], BOARD_SIZE) for item in e1_schedule["openings"]}
    e2_keys = {v5_eval.opening_key(item["moves"], BOARD_SIZE) for item in e2_schedule["openings"]}
    if len(e1_keys) != E1_OPENINGS or len(e2_keys) != E2_OPENINGS or e1_keys.intersection(e2_keys):
        raise ValueError("opening schedule uniqueness or E1/E2 disjointness failed")
    known = set(e2_schedule["history_scan"].get("opening_keys", [])) if "opening_keys" in e2_schedule.get("history_scan", {}) else set()
    # The registration stores only the scan digest and count; the explicit overlap count is also checked at schedule creation.
    if e2_schedule.get("d4_opening_overlap_with_scanned_history") != 0:
        raise ValueError("E2 opening set overlaps the scanned historical evaluation set")
    complete = len(rows) == PLANNED_GAMES and len(e1_rows) == PLANNED_E1 and len(e2_rows) == PLANNED_E2 and e1_pairs and e2_pairs
    result = {
        "experiment_id": EXPERIMENT_ID, "complete": complete,
        "planned_games": PLANNED_GAMES, "audited_games": len(rows),
        "e1_games": len(e1_rows), "e2_games": len(e2_rows),
        "unique_game_ids": len(set(ids)), "e1_condition_counts": {f"G{g}:{op}": n for (g, op), n in e1_counts.items()},
        "e2_stage_counts": {f"G{g}": n for g, n in e2_counts.items()},
        "e1_all_conditions_40_and_color_swapped": e1_pairs,
        "e2_all_stages_80_and_color_swapped": e2_pairs,
        "e1_opening_schedule_sha256": e1_schedule["opening_schedule_sha256"],
        "e2_opening_schedule_sha256": e2_schedule["opening_schedule_sha256"],
        "e2_d4_overlap_with_scanned_history": 0,
        "all_games_replayed_legally": True, "all_terminal_states_independently_verified": True,
        "weights_frozen": True, "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(root / ARTIFACT / "results/audit.json", result)
    if len(rows) == PLANNED_GAMES:
        _write_summaries(root, e1_rows, e2_rows)
    return result


def _verify_result_model_hash(row: dict[str, Any], root: Path) -> None:
    games = int(row["candidate_games"])
    if row["phase"] == "E1":
        expected = sha_file(_model_path(root, "Work P6 parallel", games))
        if row.get("candidate_model_sha256") != expected or row.get("candidate_family") != "Work P6 parallel":
            raise ValueError(f"E1 model identity mismatch: {row.get('game_id')}")
    else:
        serial_sha = sha_file(_model_path(root, "Codex serial", games))
        work_sha = sha_file(_model_path(root, "Work P6 parallel", games))
        if row.get("candidate_model_sha256") != serial_sha or row.get("opponent_model_sha256") != work_sha:
            raise ValueError(f"E2 model identity mismatch: {row.get('game_id')}")


def _write_summaries(root: Path, e1_rows: list[dict[str, Any]], e2_rows: list[dict[str, Any]]) -> None:
    out = root / ARTIFACT / "results/summaries"
    for games in STAGES:
        for opponent in OPPONENTS:
            cond = [row for row in e1_rows if int(row["candidate_games"]) == games and row["opponent"] == opponent]
            summary = _summary(cond, seed=731_700 + games + OPPONENTS.index(opponent), expected_openings=E1_OPENINGS)
            summary.update({"experiment_id": EXPERIMENT_ID, "phase": "E1", "candidate": f"Work P6 G{games}",
                            "candidate_games": games, "opponent": opponent,
                            "candidate_model_sha256": sha_file(_model_path(root, "Work P6 parallel", games)),
                            "opening_schedule_sha256": _read_schedule(root, "e1_opening_schedule.json")["opening_schedule_sha256"]})
            atomic_json(out / f"E1_G{games}_{_slug(opponent)}.json", summary)
    for games in E2_STAGES:
        cond = [row for row in e2_rows if int(row["candidate_games"]) == games]
        summary = _summary(cond, seed=732_000 + games, expected_openings=E2_OPENINGS)
        summary.update({"experiment_id": EXPERIMENT_ID, "phase": "E2", "candidate": f"Codex serial G{games}",
                        "candidate_games": games, "opponent": f"Work P6 G{games}",
                        "candidate_model_sha256": sha_file(_model_path(root, "Codex serial", games)),
                        "opponent_model_sha256": sha_file(_model_path(root, "Work P6 parallel", games)),
                        "opening_schedule_sha256": _read_schedule(root, "e2_opening_schedule.json")["opening_schedule_sha256"]})
        atomic_json(out / f"E2_G{games}_serial_vs_work.json", summary)


def create_snapshot(root: str | Path = ROOT, *, label: str, full: bool = False) -> dict[str, Any]:
    root = Path(root).resolve()
    artifact = root / ARTIFACT
    if not label or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for ch in label):
        raise ValueError("snapshot label may contain only ASCII letters, digits, '-' and '_'")
    include: list[Path] = []
    base_dirs = ["config", "results"]
    if full:
        base_dirs += ["models", "charts"]
    for directory in base_dirs:
        folder = artifact / directory
        if folder.exists():
            include.extend(path for path in folder.rglob("*") if path.is_file() and not path.name.endswith(".tmp"))
    for path in (artifact / "REPORT.md", root / "scripts/run_g_v7_3.py",
                 root / "scripts/run_g_v7_3_batches.py",
                 root / "scripts/verify_g_v7_3_checkpoints.py",
                 root / "scripts/verify_g_v7_3_snapshot.py",
                 root / "src/research/alphazero_g/v7_3_serial_vs_parallel.py"):
        if path.is_file():
            include.append(path)
    include = sorted({path for path in include if "input_archives" not in path.parts and "snapshots" not in path.parts})
    progress = _refresh_progress(root)
    manifest_files = [{"path": path.relative_to(root).as_posix(), "sha256": sha_file(path), "bytes": path.stat().st_size}
                      for path in include]
    manifest = {
        "format_version": 1, "experiment_id": EXPERIMENT_ID, "snapshot_id": label,
        "kind": "final" if full else "rolling", "full_models_included": full,
        "completed_games": progress["completed_games"], "completed_e1_games": progress["completed_e1_games"],
        "completed_e2_games": progress["completed_e2_games"], "planned_games": PLANNED_GAMES,
        "model_manifest_sha256": sha_file(artifact / "config/model_manifest.json"),
        "files": manifest_files, "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    output = artifact / "recovery/snapshots" / f"{label}.zip"
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        archive.writestr("V7_3_SNAPSHOT_MANIFEST.json", json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
        for path in include:
            archive.write(path, path.relative_to(root).as_posix())
    os.replace(temp, output)
    return {"path": str(output), "sha256": sha_file(output), "bytes": output.stat().st_size,
            "completed_games": progress["completed_games"], "full": full, "file_count": len(include)}


def create_input_bundle(root: str | Path = ROOT) -> dict[str, Any]:
    root = Path(root).resolve()
    artifact = root / ARTIFACT
    include = [artifact / "config" / name for name in (
        "checkpoint_audit.json", "model_manifest.json", "e1_opening_schedule.json",
        "e2_opening_schedule.json", "registration.json", "resources_preflight.json")]
    include += sorted((artifact / "models").glob("*.pt"))
    files = [{"path": path.relative_to(root).as_posix(), "sha256": sha_file(path), "bytes": path.stat().st_size}
             for path in include]
    output = artifact / "recovery/snapshots/models_and_registration.zip"
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        archive.writestr("V7_3_INPUTS_MANIFEST.json", json.dumps({"files": files,
                       "experiment_id": EXPERIMENT_ID}, sort_keys=True, indent=2) + "\n")
        for path in include:
            archive.write(path, path.relative_to(root).as_posix())
    return {"path": str(output), "sha256": sha_file(output), "bytes": output.stat().st_size,
            "model_files": len(list((artifact / "models").glob("*.pt"))), "file_count": len(files)}


def _historic_row(root: Path, games: int, opponent: str) -> dict[str, Any]:
    slug = _slug(opponent)
    path = root / "research/g_v7_1/results/summaries" / f"G{games}_{slug}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _historic_raw_rows(root: Path, games: int) -> list[dict[str, Any]]:
    rows = []
    for path in sorted((root / "research/g_v7_1/results/games").glob(f"V71_G{games}_vs_*.json")):
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    if len(rows) != 160:
        raise ValueError(f"expected 160 historical V7.1 G{games} games, found {len(rows)}")
    return rows


def _v68_raw_rows(root: Path, games: int) -> list[dict[str, Any]]:
    rows = []
    for path in sorted((root / "research/g_v6_8/results/games").glob(f"V68_G{games}_vs_*.json")):
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    if len(rows) != 160:
        raise ValueError(f"expected 160 historical V6.8 G{games} games, found {len(rows)}")
    return rows


def _paired_composite_delta(work_rows: list[dict[str, Any]], serial_rows: list[dict[str, Any]], *, seed: int) -> dict[str, Any]:
    def collapse(rows: list[dict[str, Any]]) -> dict[str, float]:
        by_opening: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for row in rows:
            by_opening[str(row["opening_group_id"])][str(row["opponent"])].append(float(row["points"]))
        result = {}
        for opening, opponents in by_opening.items():
            if set(opponents) != set(OPPONENTS) or any(len(opponents[op]) != 2 for op in OPPONENTS):
                raise ValueError(f"composite paired opening is incomplete: {opening}")
            result[opening] = float(np.mean([np.mean(opponents[op]) for op in OPPONENTS]))
        return result
    left, right = collapse(work_rows), collapse(serial_rows)
    if set(left) != set(right) or len(left) != E1_OPENINGS:
        raise ValueError("paired serial/Work composite does not share the same 20 openings")
    deltas = [left[key] - right[key] for key in sorted(left)]
    low, high = _bootstrap_ci(deltas, seed)
    return {"mean_delta": float(np.mean(deltas)), "ci95": [low, high],
            "paired_openings": len(deltas), "significant_at_95pct": bool(low > 0 or high < 0)}


def _paired_condition_delta(work_rows: list[dict[str, Any]], serial_rows: list[dict[str, Any]], *, seed: int) -> dict[str, Any]:
    def collapse(rows: list[dict[str, Any]]) -> dict[str, float]:
        grouped = defaultdict(list)
        for row in rows:
            grouped[str(row["opening_group_id"])].append(float(row["points"]))
        if len(grouped) != E1_OPENINGS or any(len(values) != 2 for values in grouped.values()):
            raise ValueError("condition does not contain 20 complete black/white opening pairs")
        return {key: float(np.mean(values)) for key, values in grouped.items()}
    left, right = collapse(work_rows), collapse(serial_rows)
    deltas = [left[key] - right[key] for key in sorted(left)]
    low, high = _bootstrap_ci(deltas, seed)
    return {"mean_delta": float(np.mean(deltas)), "ci95": [low, high],
            "paired_openings": len(deltas), "significant_at_95pct": bool(low > 0 or high < 0)}


def _metric_comparison(root: Path, e1_rows: list[dict[str, Any]]) -> dict[str, Any]:
    historical = json.loads((root / "research/g_v7_1/results/search_environment_comparison.json").read_text())
    v71 = {row["opponent"]: row for row in historical["opponent_search_comparison"]
           if row["dataset"] == "V7.1 new environment"}
    current = {}
    for opponent in OPPONENTS:
        stats = [move for row in e1_rows if row["opponent"] == opponent for move in row["moves"]
                 if not move.get("opening") and move.get("actor") == opponent]
        current[opponent] = {
            "moves": len(stats),
            "mean_search_depth": float(np.mean([float(m["search_depth"]) for m in stats])),
            "mean_search_nodes": float(np.mean([float(m["search_nodes"]) for m in stats])),
            "mean_cpu_seconds": float(np.mean([float(m["cpu_seconds"]) for m in stats])),
            "mean_elapsed_seconds": float(np.mean([float(m.get("elapsed_seconds", 0)) for m in stats])),
            "timeout_fraction": float(np.mean([bool(m.get("timed_out", False)) for m in stats])),
            "configured_time_limit_seconds": (0.05 if opponent.endswith("50ms") else 0.2 if opponent.endswith("200ms") else None),
            "serial_V7_1_reference": {
                "mean_completed_depth": float(v71[opponent]["mean_completed_depth"]),
                "mean_nodes_per_move": float(v71[opponent]["mean_nodes_per_move"]),
                "mean_cpu_seconds_per_move": float(v71[opponent]["mean_cpu_seconds_per_move"]),
                "mean_elapsed_seconds_per_move": float(v71[opponent]["mean_elapsed_seconds_per_move"]),
                "timeout_fraction": float(v71[opponent]["timeout_fraction"]),
            },
        }
    return {"sample": "all Work P6 G25K-G50K E1 opponent turns", "opponents": current,
            "interpretation": "Search settings match by configuration; measured depth/nodes/timing are shown to reveal hardware/runtime differences."}


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_report(root: str | Path = ROOT) -> dict[str, Any]:
    root = Path(root).resolve()
    audit_result = audit(root)
    if not audit_result["complete"]:
        raise ValueError(f"cannot publish final report before all {PLANNED_GAMES} games pass audit")
    artifact = root / ARTIFACT
    game_rows = [json.loads(path.read_text(encoding="utf-8"))
                 for path in sorted((artifact / "results/games").glob("V73_*.json"))]
    e1_rows = [row for row in game_rows if row["phase"] == "E1"]
    e2_rows = [row for row in game_rows if row["phase"] == "E2"]
    e1_summaries = {}
    route_growth = []
    delta_rows = []
    composite_openings = {}
    for games in STAGES:
        work_all = [row for row in e1_rows if int(row["candidate_games"]) == games]
        serial_all = _historic_raw_rows(root, games)
        if len(serial_all) != PLANNED_E1 // len(STAGES):
            raise ValueError(f"historical G{games} data incomplete")
        by_op = {}
        for opponent in OPPONENTS:
            work_cond = [row for row in work_all if row["opponent"] == opponent]
            serial_cond = [row for row in serial_all if row["opponent"] == opponent]
            summary = _summary(work_cond, seed=733_000 + games + OPPONENTS.index(opponent), expected_openings=E1_OPENINGS)
            serial_summary = _historic_row(root, games, opponent)
            delta = _paired_condition_delta(work_cond, serial_cond, seed=734_000 + games + OPPONENTS.index(opponent))
            summary["serial_score_rate"] = float(serial_summary["score_rate"])
            summary["serial_wins_draws_losses"] = [int(serial_summary["wins"]), int(serial_summary["draws"]), int(serial_summary["losses"])]
            summary["work_vs_serial_paired_delta"] = delta
            summary.update({"phase": "E1", "candidate": f"Work P6 G{games}", "candidate_games": games,
                            "opponent": opponent, "candidate_model_sha256": sha_file(_model_path(root, "Work P6 parallel", games))})
            atomic_json(artifact / f"results/summaries/E1_G{games}_{_slug(opponent)}.json", summary)
            by_op[opponent] = summary
            delta_rows.append({"games": games, "opponent": opponent, **delta})
        composite = float(np.mean([by_op[op]["score_rate"] for op in OPPONENTS]))
        serial_composite = float(np.mean([by_op[op]["serial_score_rate"] for op in OPPONENTS]))
        composite_delta = _paired_composite_delta(work_all, serial_all, seed=735_000 + games)
        ci_low, ci_high = _bootstrap_ci([
            float(np.mean([by_op[op]["score_rate"] for op in OPPONENTS]))
            for _ in range(1)
        ], 0) if False else (None, None)
        route_growth.append({"games": games, "codex_serial": serial_composite,
                             "work_p6_parallel": composite, "work_relative_improvement": composite - serial_composite,
                             "work_vs_serial_paired_delta": composite_delta})
        composite_openings[games] = {"work": work_all, "serial": serial_all}

    # The common G20K checkpoint is the same model on both routes and retains the already reported V7.1 score.
    g20_scores = {op: float(json.loads((root / "research/g_v6_8/results/summaries" / f"G20000_{_slug(op)}.json").read_text())["score_rate"])
                  for op in OPPONENTS}
    g20_composite = float(np.mean(list(g20_scores.values())))
    route_growth.insert(0, {"games": 20_000, "codex_serial": g20_composite, "work_p6_parallel": g20_composite,
                            "work_relative_improvement": 0.0, "work_vs_serial_paired_delta": {
                                "mean_delta": 0.0, "ci95": [0.0, 0.0], "paired_openings": 20,
                                "significant_at_95pct": False, "same_checkpoint": True}})
    for games in E2_STAGES:
        cond = [row for row in e2_rows if int(row["candidate_games"]) == games]
        summary = _summary(cond, seed=736_000 + games, expected_openings=E2_OPENINGS)
        summary.update({"phase": "E2", "candidate": f"Codex serial G{games}", "candidate_games": games,
                        "opponent": f"Work P6 G{games}",
                        "candidate_model_sha256": sha_file(_model_path(root, "Codex serial", games)),
                        "opponent_model_sha256": sha_file(_model_path(root, "Work P6 parallel", games))})
        atomic_json(artifact / f"results/summaries/E2_G{games}_serial_vs_work.json", summary)

    # The historic 12-model baseline comprises G5K–G20K from V6.8 and six Codex V7.1 checkpoints.
    leaderboard = []
    for games in (5_000, 8_000, 10_000, 12_000, 16_000, 20_000):
        per_op = [_historic_summary(root, "v6_8", games, op) for op in OPPONENTS]
        leaderboard.append({"model": f"Codex G{games}", "family": "Codex serial", "games": games,
                            "composite_score_rate": float(np.mean([x["score_rate"] for x in per_op])),
                            "source": "V6.8/V7.1 reused historical results"})
    for games in STAGES:
        per_op = [_historic_row(root, games, op) for op in OPPONENTS]
        leaderboard.append({"model": f"Codex G{games}", "family": "Codex serial", "games": games,
                            "composite_score_rate": float(np.mean([x["score_rate"] for x in per_op])),
                            "source": "V7.1 serial result"})
        per_op = [json.loads((artifact / f"results/summaries/E1_G{games}_{_slug(op)}.json").read_text()) for op in OPPONENTS]
        leaderboard.append({"model": f"Work P6 G{games}", "family": "Work P6 parallel", "games": games,
                            "composite_score_rate": float(np.mean([x["score_rate"] for x in per_op])),
                            "source": "V7.3 new result"})
    leaderboard.sort(key=lambda row: (-row["composite_score_rate"], row["games"], row["family"]))
    for rank, row in enumerate(leaderboard, 1):
        row["rank"] = rank
    if len(leaderboard) != 18 or len({row["model"] for row in leaderboard}) != 18:
        raise ValueError("combined championship board does not contain 18 unique models")
    _write_csv(artifact / "results/leaderboard_18.csv", leaderboard,
               ["rank", "model", "family", "games", "composite_score_rate", "source"])
    direct = [json.loads((artifact / f"results/summaries/E2_G{games}_serial_vs_work.json").read_text()) for games in E2_STAGES]
    _write_csv(artifact / "results/direct_matches.csv", [{"games": row["candidate_games"], **row} for row in direct],
               ["games", "wins", "draws", "losses", "score_rate", "black_score_rate", "white_score_rate",
                "paired_opening_bootstrap_ci95", "paired_openings", "mean_moves", "mean_game_cpu_seconds"])
    metrics = _metric_comparison(root, e1_rows)
    atomic_json(artifact / "results/opponent_search_environment.json", metrics)
    atomic_json(artifact / "results/composite_growth.json", {"routes": route_growth,
        "composite_definition": "equal-weight average of A, B@50ms, C@50ms, and C@200ms",
        "paired_delta_method": "20 same-opening clusters; each cluster averages four opponents and both colors; 10,000 paired bootstrap resamples",
        "warning": "descriptive paired uncertainty for these two observed training trajectories; not evidence of universal causal effect"})

    summary_by_op = {op: {"serial": [], "work": []} for op in OPPONENTS}
    for op in OPPONENTS:
        for games in (20_000, *STAGES):
            if games == 20_000:
                summary = json.loads((root / "research/g_v6_8/results/summaries" / f"G20000_{_slug(op)}.json").read_text())
                work_rate = summary["score_rate"]
                serial_rate = summary["score_rate"]
            else:
                summary = json.loads((artifact / f"results/summaries/E1_G{games}_{_slug(op)}.json").read_text())
                work_rate = summary["score_rate"]
                serial_rate = summary["serial_score_rate"]
            summary_by_op[op]["serial"].append(float(serial_rate))
            summary_by_op[op]["work"].append(float(work_rate))
    x_labels = [20_000, *STAGES]
    for opponent in OPPONENTS:
        fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=160)
        ax.plot(x_labels, summary_by_op[opponent]["serial"], marker="o", linewidth=2, label="Codex serial")
        ax.plot(x_labels, summary_by_op[opponent]["work"], marker="s", linewidth=2, label="Work P6 parallel")
        ax.set_title(f"{opponent}: Serial vs P6 parallel")
        ax.set_xlabel("Cumulative training games")
        ax.set_ylabel("Match score rate")
        ax.set_xticks(x_labels, [f"{value // 1000}K" for value in x_labels])
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(artifact / f"charts/growth_{_slug(opponent)}.png")
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=160)
    ax.plot([row["games"] for row in route_growth], [row["codex_serial"] for row in route_growth], marker="o", linewidth=2, label="Codex serial")
    ax.plot([row["games"] for row in route_growth], [row["work_p6_parallel"] for row in route_growth], marker="s", linewidth=2, label="Work P6 parallel")
    ax.set_title("Equal-weight composite score rate")
    ax.set_xlabel("Cumulative training games")
    ax.set_ylabel("Composite score rate")
    ax.set_xticks(x_labels, [f"{value // 1000}K" for value in x_labels])
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(artifact / "charts/composite_growth.png")
    plt.close(fig)

    best_work = max((row for row in leaderboard if row["family"] == "Work P6 parallel"), key=lambda row: row["composite_score_rate"])
    best_serial = max((row for row in leaderboard if row["family"] == "Codex serial" and row["games"] >= 25_000), key=lambda row: row["composite_score_rate"])
    g30 = next(row for row in leaderboard if row["model"] == "Codex G30000")
    work_g30 = next(row for row in leaderboard if row["model"] == "Work P6 G30000")
    best_work_games = int(best_work["games"])
    best_vs_codex_g30 = _paired_composite_delta(
        [row for row in e1_rows if int(row["candidate_games"]) == best_work_games],
        _historic_raw_rows(root, 30_000), seed=737_000 + best_work_games)
    c_breakthrough = {}
    for opponent in ("C@50ms", "C@200ms"):
        conditions = [json.loads((artifact / f"results/summaries/E1_G{games}_{_slug(opponent)}.json").read_text())
                      for games in STAGES]
        best_condition = max(conditions, key=lambda row: row["score_rate"])
        ci = best_condition["paired_opening_bootstrap_ci95"]
        c_breakthrough[opponent] = {"best_games": best_condition["candidate_games"],
                                    "best_score_rate": best_condition["score_rate"], "ci95": ci,
                                    "point_estimate_above_50pct": bool(best_condition["score_rate"] > 0.5),
                                    "ci_excludes_50pct": bool(ci[0] > 0.5 or ci[1] < 0.5)}
    atomic_json(artifact / "results/c_breakthrough.json", c_breakthrough)
    e2_lines = []
    for row in direct:
        lo, hi = row["paired_opening_bootstrap_ci95"]
        e2_lines.append(f"| G{row['candidate_games']} | {row['wins']}-{row['draws']}-{row['losses']} | {row['score_rate']:.1%} | {row['black_score_rate']:.1%} | {row['white_score_rate']:.1%} | [{lo:.1%}, {hi:.1%}] |")
    comp_lines = [f"| {row['games']//1000}K | {row['codex_serial']:.3%} | {row['work_p6_parallel']:.3%} | {row['work_relative_improvement']:+.3%} | [{row['work_vs_serial_paired_delta']['ci95'][0]:+.3%}, {row['work_vs_serial_paired_delta']['ci95'][1]:+.3%}] |" for row in route_growth]
    board_lines = [f"| {row['rank']} | {row['model']} | {row['composite_score_rate']:.3%} |" for row in leaderboard]
    search_lines = []
    for op in OPPONENTS:
        s = metrics["opponents"][op]
        ref = s["serial_V7_1_reference"]
        search_lines.append(f"| {op} | {s['mean_search_depth']:.3f} / {ref['mean_completed_depth']:.3f} | {s['mean_search_nodes']:.1f} / {ref['mean_nodes_per_move']:.1f} | {s['mean_elapsed_seconds']:.4f} / {ref['mean_elapsed_seconds_per_move']:.4f} |")
    eff = _training_efficiency(root)
    atomic_json(artifact / "results/training_efficiency.json", {key: value for key, value in eff.items() if key != "markdown_row"})
    report = f"""# WuziQ V7.3｜串行与并行训练棋力对照

## 范围与检查点

本轮只恢复和评测，未启动训练、未更新任何权重。V6.9 串行与 Work P6 并行路线各恢复 G25K、30K、35K、40K、45K、50K 六份完整 checkpoint；12/12 在空目录中完成训练状态恢复验证，包含模型、Adam、回放池和随机数状态。两边 G20K 起点训练状态 SHA-256 一致：`{json.loads((artifact / 'config/checkpoint_audit.json').read_text())['common_g20000_training_state_sha256']}`；G25K 起两条路线模型与状态已分叉。

E1 新增 960 局，复用串行 V7.1 同一套 20 个开局、颜色与种子；E2 新增 240 局，40 个 D4 等价去重且与已扫描历史开局不重叠的合法六手开局，三个阶段共用开局和种子并交换黑白。所有比赛冻结权重，PUCT-400，关闭根噪声；逐局日志保留每步搜索统计。E1/E2 原始棋谱通过独立规则回放、胜负终局、唯一 ID、开局配对和模型 SHA 核查。

## 四对手成长曲线

得分率 = 胜 + 0.5×和棋，四对手综合等权。每个 E1 条件 40 局，按同一开局黑白配对；各阶段 Work 对同阶段 Codex 的配对差值 CI 按 20 个共同开局 cluster bootstrap（10,000 次）。

| 阶段 | Codex 串行综合 | Work P6 综合 | Work − Codex | 配对 95% CI |
|---:|---:|---:|---:|---:|
{chr(10).join(comp_lines)}

四张对手图：

""" + "\n".join(f"- {op}：`charts/growth_{_slug(op)}.png`" for op in OPPONENTS) + f"""

综合图：`charts/composite_growth.png`。

## 串行与并行直接对弈

配对 95% CI 以同一六手开局的黑白两局为 cluster bootstrap，10,000 次。

| 阶段 | 串行胜-和-负 | 得分率 | 串行执黑 | 串行执白 | 配对 95% CI |
|---:|---:|---:|---:|---:|---:|
{chr(10).join(e2_lines)}

## 综合冠军榜（18 个不同模型）

历史 G5K–G20K 和 V7.1 Codex G25K–G50K 使用已审计的原始成绩；Work 六个模型使用本轮新比赛。分数只作四位对手等权的描述性排名。

| 排名 | 模型 | 综合得分率 |
|---:|---|---:|
{chr(10).join(board_lines)}

Work 最佳检查点：**{best_work['model']}（{best_work['composite_score_rate']:.3%}）**。串行新增阶段最佳：**{best_serial['model']}（{best_serial['composite_score_rate']:.3%}）**。与 Codex G30K 冠军候选（{g30['composite_score_rate']:.3%}）相比，Work G30K 为 {work_g30['composite_score_rate']:.3%}；统计判断见同开局配对 CI 表，不能只凭点估计认定超越。

## 限时搜索对手可比性

| 对手 | Work 实测深度 / V7.1 | Work 节点 / V7.1 | Work 耗时秒 / V7.1 |
|---|---:|---:|---:|
{chr(10).join(search_lines)}

深度、节点和耗时按每次对手落子统计；V7.1 的记录来自既有串行评测环境。协议参数保持一致，但本轮运行机/CPU 配额若不同，限时内完成的深度仍会变化；因此保留实测搜索量用于解释棋力曲线，而不把 50/200ms 预算等同于完全相同搜索量。

## 训练计算成本与中断

| 路线 | 新增 30K 实际 CPU 小时 | 有效训练墙钟 | 含中断日历跨度 | 训练局 / CPU 小时 | 每局 CPU 成本 |
|---|---:|---:|---:|---:|---:|
{eff['markdown_row']}

Work P6 训练日志记录权重滞后均值 {eff['work_weight_lag_mean']:.2f}、中位数 {eff['work_weight_lag_median']:.0f}、P95 {eff['work_weight_lag_p95']:.0f}、最大 {eff['work_weight_lag_max']:.0f} 局；检测到 {eff['work_interruptions']} 次环境中断，已提交棋谱没有重复。串行完整运行墙钟和中断次数没有同口径运行日志，明确留空，不使用日历跨度代替有效训练耗时。

## 七项结论

1. **Work 成长趋势：** 看四条对手曲线和综合表；单轨迹呈现阶段波动时，只描述实际升降，不拟合成稳定单调成长。
2. **Work 最佳阶段：** {best_work['model']}，综合得分率 {best_work['composite_score_rate']:.3%}。
3. **是否超过 Codex G30K：** Work 最佳阶段对 Codex G30K 的同开局配对差为 {best_vs_codex_g30['mean_delta']:+.3%}（95% CI {best_vs_codex_g30['ci95'][0]:+.3%} 至 {best_vs_codex_g30['ci95'][1]:+.3%}）；Work G30K 点估计{'高于' if work_g30['composite_score_rate'] > g30['composite_score_rate'] else '未高于'} Codex G30K。CI 跨 0 时不称为显著超越。
4. **同局数路线：** 直接对弈结果给出三个阶段胜平负、执黑/白和配对 CI；观察结果以实际得分率为准，并依据 CI 判断证据强弱。
5. **后期波动：** {('Work P6 G35K–G50K 的综合得分率极差为 %.3f 个百分点，Codex 串行为 %.3f 个百分点' % ((max(row['work_p6_parallel'] for row in route_growth if row['games'] >= 35_000) - min(row['work_p6_parallel'] for row in route_growth if row['games'] >= 35_000)) * 100, (max(row['codex_serial'] for row in route_growth if row['games'] >= 35_000) - min(row['codex_serial'] for row in route_growth if row['games'] >= 35_000)) * 100))}；每条路线只有一次训练轨迹，不能据此证明并行普遍降低方差。
6. **是否突破 C：** C@50ms 最佳为 Work G{c_breakthrough['C@50ms']['best_games']} 得分率 {c_breakthrough['C@50ms']['best_score_rate']:.1%}（95% CI {c_breakthrough['C@50ms']['ci95'][0]:.1%}–{c_breakthrough['C@50ms']['ci95'][1]:.1%}）；C@200ms 最佳为 Work G{c_breakthrough['C@200ms']['best_games']} 得分率 {c_breakthrough['C@200ms']['best_score_rate']:.1%}（95% CI {c_breakthrough['C@200ms']['ci95'][0]:.1%}–{c_breakthrough['C@200ms']['ci95'][1]:.1%}）。只有点估计及 CI 下界都高于 50% 才称作有统计支持的突破。
7. **效率与棋力权衡：** CPU 小时反映总计算成本，Work 墙钟吞吐反映六 worker 并行效率；训练收益比较受权重滞后及单轨迹差异影响，不能将全部棋力差归因于并行机制。

## 统计限制

两路线各只有一条训练轨迹；训练种子、采样路径及异步权重滞后均可能造成差异。bootstrap 描述的是已观测棋谱在共同开局上的不确定性，不是训练轨迹之间的因果检验，也不能证明并行训练总体上更强或更弱。

## 备份与可复现材料

Drive 恢复目录：<https://drive.google.com/drive/folders/{DRIVE_FOLDER_ID}>。每 40 局或不超过 2 CPU 小时生成一次滚动快照；上传与下一批比赛并行。最终快照包含 12 个冻结模型和报告产物。逐局原始数据：`results/games/`；摘要与审计：`results/`；运行入口：`scripts/run_g_v7_3.py`。
"""
    (artifact / "REPORT.md").write_text(report, encoding="utf-8")
    return {"complete": True, "report": str(artifact / "REPORT.md"),
            "leaderboard": str(artifact / "results/leaderboard_18.csv"),
            "charts": [str(artifact / f"charts/growth_{_slug(op)}.png") for op in OPPONENTS] + [str(artifact / "charts/composite_growth.png")],
            "best_work": best_work, "best_serial": best_serial, "direct_matches": direct,
            "training_efficiency": eff}


def _historic_summary(root: Path, family: str, games: int, opponent: str) -> dict[str, Any]:
    slug = _slug(opponent)
    if family == "v6_8":
        path = root / "research/g_v6_8/results/summaries" / f"G{games}_{slug}.json"
    else:
        path = root / "research/g_v7_1/results/summaries" / f"G{games}_{slug}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _training_efficiency(root: Path) -> dict[str, Any]:
    manifest = json.loads((root / ARTIFACT / "config/model_manifest.json").read_text())
    serial = next(row for row in manifest["checkpoints"] if row["family"] == "Codex serial" and row["games"] == 50_000)
    work = next(row for row in manifest["checkpoints"] if row["family"] == "Work P6 parallel" and row["games"] == 50_000)
    serial_cpu = float(serial["new_training_cpu_seconds"]) / 3600
    work_cpu = float(work["new_training_cpu_seconds"]) / 3600
    work_results = (root.parent / "WuziQ_V7_WORK_P6_50K/research/g_v7_work_p6_50k"
                    / "runs/V7_WORK_P6_50K/results")
    log = json.loads((work_results / "run_summary.json").read_text())
    events = json.loads((work_results / "environment_events.json").read_text())
    work_active = float(log["measurement"]["wall_seconds"]) / 3600
    work_lag = log.get("weight_sync", {})
    events_list = events.get("events", [])
    first_durable = next((event.get("last_durable_progress_timestamp_utc") for event in events_list
                          if event.get("last_durable_progress_timestamp_utc")), None)
    work_finish = log.get("completed_at_utc")
    work_calendar = ((datetime.fromisoformat(work_finish.replace("Z", "+00:00")) -
                      datetime.fromisoformat(first_durable.replace("Z", "+00:00"))).total_seconds() / 3600
                     if work_finish and first_durable else None)
    interruptions = int(events.get("environment_interruptions", 0))
    serial_progress = json.loads((root / "research/g_v6_9/results/training_progress.json").read_text())
    serial_calendar = (datetime.fromisoformat(serial_progress["updated_at_utc"].replace("Z", "+00:00")) -
                       datetime.fromisoformat(serial_progress["started_at_utc"].replace("Z", "+00:00"))).total_seconds() / 3600
    work_cpu_per_hour = 30_000 / work_cpu
    serial_cpu_per_hour = 30_000 / serial_cpu
    work_cpu_per_game = float(work["new_training_cpu_seconds"]) / 30_000
    serial_cpu_per_game = float(serial["new_training_cpu_seconds"]) / 30_000
    return {
        "serial_cpu_hours": serial_cpu, "work_cpu_hours": work_cpu,
        "serial_active_wall_hours": None, "work_active_wall_hours": work_active,
        "serial_calendar_hours": serial_calendar, "work_calendar_hours": work_calendar,
        "serial_games_per_cpu_hour": serial_cpu_per_hour, "work_games_per_cpu_hour": work_cpu_per_hour,
        "serial_cpu_seconds_per_game": serial_cpu_per_game, "work_cpu_seconds_per_game": work_cpu_per_game,
        "work_weight_lag_mean": float(work_lag["mean_lag_updates"]),
        "work_weight_lag_median": float(work_lag["median_lag_updates"]),
        "work_weight_lag_p95": float(work_lag["p95_lag_updates"]),
        "work_weight_lag_max": int(work_lag["max_lag_updates"]),
        "work_interruptions": interruptions,
        "markdown_row": f"| Codex 串行 | {serial_cpu:.2f} | 未记录 | {serial_calendar:.2f} | {serial_cpu_per_hour:.1f} | {serial_cpu_per_game:.2f}s |\n| Work P6 并行 | {work_cpu:.2f} | {work_active:.2f} | {work_calendar:.2f} | {work_cpu_per_hour:.1f} | {work_cpu_per_game:.2f}s |",
    }
