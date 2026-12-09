"""V7.4 E3 frozen-checkpoint tournament and data audit."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ...ai import SearchConfig, choose_move
from ...gomoku import GomokuBoard
from . import v5_evaluation as v5_eval
from . import v6_8_tournament as legacy_engine
from .v5_reference import instrumented_player, make_board
from .v7_4_e3_network import (
    ARTIFACT, BOARD_SIZE, BRANCH, CPUCT, EXPERIMENT_ID, N_IN_ROW, ROOT, SEED,
    SIMULATIONS, E3PolicyValueNet, atomic_json, build_config, load_config,
    parameter_count, sha_file, write_registration,
)

ARMS = ("N1_CNN", "N2_ResNet")
EVAL_GAMES = (1_000, 3_000, 5_000)
OPPONENTS = ("A", "B@50ms", "C@50ms", "C@200ms")
OPENING_GROUPS = 20
GAMES_PER_CONDITION = 40
BOOTSTRAP_REPS = 10_000


def artifact_path(root: str | Path = ROOT) -> Path:
    return Path(root).resolve() / ARTIFACT


def _d4_key(moves: list[dict[str, Any]]) -> str:
    return v5_eval.opening_key(moves, BOARD_SIZE)


def prepare_openings(root: str | Path = ROOT) -> dict[str, Any]:
    """Freeze 20 legal six-ply openings, disjoint under D4 from history."""
    root = Path(root).resolve()
    path = artifact_path(root) / "config/opening_schedule.json"
    if path.is_file():
        schedule = json.loads(path.read_text(encoding="utf-8"))
        if len(schedule.get("openings", [])) != OPENING_GROUPS or schedule.get("opening_plies") != 6:
            raise ValueError("existing V7.4 opening schedule is not the registered 20x6 design")
        digest = schedule.pop("file_sha256", None)
        canonical = hashlib.sha256(json.dumps(schedule, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        schedule["file_sha256"] = digest
        if canonical != digest:
            raise ValueError("V7.4 frozen opening schedule hash mismatch")
        return schedule

    historical = legacy_engine.scan_historical_openings(root)
    history_keys = set(historical["opening_keys"])
    selected_seed = 740_403
    openings = []
    while selected_seed < 740_503:
        candidate = v5_eval.generate_opening_pool(size=9, n_in_row=5, groups=OPENING_GROUPS,
                                                   plies=6, seed=selected_seed)
        keys = [_d4_key(row["moves"]) for row in candidate]
        if len(set(keys)) == OPENING_GROUPS and not (set(keys) & history_keys):
            openings = candidate
            break
        selected_seed += 1
    if not openings:
        raise RuntimeError("failed to find 20 D4-new legal openings disjoint from history")
    for index, opening in enumerate(openings):
        opening["opening_group_id"] = f"v7.4-e3-9x9-{selected_seed}-{index:03d}"
        opening["seed"] = int(selected_seed + index)
        legacy_engine._validate_opening(opening)
    opening_keys = [_d4_key(item["moves"]) for item in openings]
    if set(opening_keys) & history_keys:
        raise AssertionError("new V7.4 openings overlap a historical D4 opening")
    schedule: dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID, "source_evaluation_commit": "aa6ce6725beb98fb917ccf406db87a67599e69dd",
        "board_size": 9, "n_in_row": 5, "opening_plies": 6,
        "pairs_per_model_opponent": OPENING_GROUPS, "games_per_model_opponent": GAMES_PER_CONDITION,
        "puct_simulations": SIMULATIONS, "seed": selected_seed,
        "same_opening_color_and_seed_across_all_six_models": True,
        "historical_d4_overlap": 0,
        "history_scan": {key: value for key, value in historical.items() if key != "opening_keys"},
        "opening_keys_sha256": [hashlib.sha256(key.encode()).hexdigest() for key in opening_keys],
        "openings": openings,
        "opponent_protocol": {
            "A": {"engine": "original rule AI", "artificial_wait": False},
            "B@50ms": {"engine": "pure Minimax", "alpha_beta": False, "max_depth": 4,
                        "candidate_radius": 2, "time_limit_seconds": 0.05},
            "C@50ms": {"engine": "Alpha-Beta", "max_depth": 69, "candidate_radius": 2,
                        "time_limit_seconds": 0.05, "timeout_returns_last_complete_depth": True},
            "C@200ms": {"engine": "Alpha-Beta", "max_depth": 69, "candidate_radius": 2,
                         "time_limit_seconds": 0.2, "timeout_returns_last_complete_depth": True},
        },
    }
    schedule["file_sha256"] = hashlib.sha256(json.dumps(schedule, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    atomic_json(path, schedule)
    return schedule


def _model_manifest(root: Path) -> dict[str, Any]:
    manifest_path = artifact_path(root) / "config/model_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for row in manifest.get("models", []):
            path = root / row["path"]
            if not path.is_file() or sha_file(path) != row["sha256"]:
                raise ValueError(f"frozen model hash mismatch: {path}")
        return manifest
    rows = []
    for arm in ARMS:
        for games in EVAL_GAMES:
            path = artifact_path(root) / "models" / f"{arm}_G{games}.pt"
            if not path.is_file():
                raise FileNotFoundError(f"missing frozen evaluation model: {path}")
            node = torch.load(path, map_location="cpu", weights_only=False)
            if node.get("experiment_id") != EXPERIMENT_ID or node.get("arm_id") != arm or int(node.get("games_completed", -1)) != games:
                raise ValueError(f"model metadata mismatch: {path}")
            model = E3PolicyValueNet(9, arm, seed=SEED)
            model.load_policy_param(node["model_state"])
            model.network.eval()
            rows.append({
                "model_id": f"{arm}_G{games}", "arm": arm, "architecture": arm,
                "games": games, "path": str(path.relative_to(root)), "sha256": sha_file(path),
                "environment_states": int(node["environment_states"]),
                "parameter_count": parameter_count(model),
                "training_cpu_seconds": _find_training_cpu(root, arm, games),
                "simulations_per_move": int(node["simulations_per_move"]),
                "config_sha256": str(node["config_sha256"]),
            })
    manifest = {
        "experiment_id": EXPERIMENT_ID, "models_frozen": True, "network_weights_modified_for_evaluation": False,
        "board_size": 9, "n_in_row": 5, "simulation_budget_per_move": 400,
        "models": rows, "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(manifest_path, manifest)
    return manifest


def _find_training_cpu(root: Path, arm: str, games: int) -> float:
    path = artifact_path(root) / "checkpoints" / arm / f"training_state_games_{games}.pt"
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return float(payload.get("cumulative_cpu_seconds", 0.0))


def _load_model(root: Path, row: dict[str, Any]) -> E3PolicyValueNet:
    path = root / row["path"]
    if sha_file(path) != row["sha256"]:
        raise ValueError("frozen model changed after manifest registration")
    node = torch.load(path, map_location="cpu", weights_only=False)
    model = E3PolicyValueNet(BOARD_SIZE, str(row["arm"]), seed=SEED)
    model.load_policy_param(node["model_state"])
    model.network.eval()
    return model


def _model_game_id(model_id: str, opponent: str, opening_index: int, color: str) -> str:
    slug = opponent.replace("@", "").replace("-", "")
    return f"{model_id}_vs_{slug}_opening_{opening_index:02d}_{color}"


def _project_board(board) -> GomokuBoard:
    project = GomokuBoard(BOARD_SIZE)
    for move, player in board.states.items():
        project.place_stone("B" if int(player) == 1 else "W", divmod(int(move), BOARD_SIZE))
    return project


def _model_agent(model: E3PolicyValueNet) -> dict[str, Any]:
    player = instrumented_player(model.policy_value_fn, c_puct=CPUCT,
                                 n_playout=SIMULATIONS, is_selfplay=False)
    return {"kind": "network", "player": player}


def _choose(agent: dict[str, Any], board, color: str, opponent: str, seed: int) -> tuple[tuple[int, int], dict[str, Any]]:
    started_cpu, started_wall = time.process_time(), time.perf_counter()
    if agent["kind"] == "network":
        move, _ = agent["player"].get_action(board, temp=1e-3, return_prob=1)
        stats = dict(agent["player"].last_search_stats)
        return divmod(int(move), BOARD_SIZE), {
            "algorithm": "AlphaZero-PUCT",
            "configured_simulations": SIMULATIONS,
            "root_action_visits": int(stats.get("root_visits", 0)),
            "search_depth": int(stats.get("tree_depth", 0)),
            "search_nodes": int(stats.get("tree_nodes", 0)),
            "network_root_value": stats.get("root_network_value"),
            "timed_out": False,
            "cpu_seconds": time.process_time() - started_cpu,
            "elapsed_seconds": time.perf_counter() - started_wall,
        }
    project = _project_board(board)
    if opponent == "A":
        config = SearchConfig(max_depth=69, candidate_radius=2, time_limit_seconds=1e9)
        result = choose_move(project, color, "A", config, seed)
    elif opponent == "B@50ms":
        config = SearchConfig(time_limit_seconds=0.05)
        result = choose_move(project, color, "B", config, seed)
    elif opponent == "C@50ms":
        config = SearchConfig(max_depth=69, candidate_radius=2, time_limit_seconds=0.05)
        result = choose_move(project, color, "C", config, seed)
    elif opponent == "C@200ms":
        config = SearchConfig(max_depth=69, candidate_radius=2, time_limit_seconds=0.2)
        result = choose_move(project, color, "C", config, seed)
    else:
        raise ValueError(f"unknown opponent {opponent}")
    return result.move, {
        "algorithm": "original rule AI" if opponent == "A" else "pure Minimax" if opponent == "B@50ms" else "Alpha-Beta",
        "configured_time_limit_seconds": None if opponent == "A" else config.time_limit_seconds,
        "max_depth": config.max_depth, "candidate_radius": config.candidate_radius,
        "search_depth": int(result.completed_depth), "search_nodes": int(result.nodes),
        "cutoffs": int(result.cutoffs), "timed_out": bool(result.timed_out),
        "cpu_seconds": time.process_time() - started_cpu,
        "elapsed_seconds": time.perf_counter() - started_wall,
    }


def play_match(root: Path, model: dict[str, Any], opponent: str,
               opening: dict[str, Any], opening_index: int, candidate_color: str,
               seed: int, model_cache: dict[str, E3PolicyValueNet]) -> dict[str, Any]:
    model_id = str(model["model_id"])
    if model_id not in model_cache:
        model_cache[model_id] = _load_model(root, model)
    candidate_agent = _model_agent(model_cache[model_id])
    board = make_board(BOARD_SIZE, N_IN_ROW, 0)
    oracle = v5_eval._IndependentRuleBoard(BOARD_SIZE, N_IN_ROW)
    moves: list[dict[str, Any]] = []
    current = "B"
    for move in opening["moves"]:
        color = str(move["player"])
        row, col = int(move["row"]), int(move["col"])
        if color != current or row * BOARD_SIZE + col not in board.availables or oracle.get((row, col)) is not None:
            raise ValueError("frozen opening is illegal at match start")
        board.do_move(row * BOARD_SIZE + col)
        oracle.place_stone(color, (row, col))
        if board.game_end()[0] or oracle.check_victory((row, col), color):
            raise ValueError("frozen opening unexpectedly ends the match")
        moves.append({"player": color, "row": row, "col": col, "opening": True, "actor": "opening"})
        current = "W" if current == "B" else "B"

    np.random.seed(int(seed) & 0xFFFFFFFF)
    rng = np.random.default_rng(int(seed))
    started_cpu, started_wall = time.process_time(), time.perf_counter()
    candidate_cpu = opponent_cpu = 0.0
    winner = None
    termination = None
    while True:
        color = "B" if int(board.current_player) == 1 else "W"
        is_candidate = color == candidate_color
        agent = candidate_agent if is_candidate else {"kind": "opponent"}
        move_seed = int(rng.integers(0, 2**31 - 1))
        coord, stats = _choose(agent, board, color, opponent, move_seed)
        row, col = int(coord[0]), int(coord[1])
        if row < 0 or row >= BOARD_SIZE or col < 0 or col >= BOARD_SIZE:
            raise ValueError("an AI returned an out-of-range move")
        flat = row * BOARD_SIZE + col
        if flat not in board.availables or oracle.get((row, col)) is not None:
            raise ValueError(f"illegal move by {model_id if is_candidate else opponent}: {(row, col)}")
        board.do_move(flat)
        oracle.place_stone(color, (row, col))
        if is_candidate:
            candidate_cpu += float(stats["cpu_seconds"])
        else:
            opponent_cpu += float(stats["cpu_seconds"])
        moves.append({"player": color, "row": row, "col": col, "opening": False,
                      "actor": model_id if is_candidate else opponent, **stats})
        engine_end, engine_winner = board.game_end()
        oracle_win = oracle.check_victory((row, col), color)
        if bool(engine_end) != bool(oracle_win or oracle.is_full()):
            raise AssertionError("project rule engine disagrees with independent rule board")
        if oracle_win:
            winner, termination = color, "five_in_row"
            if engine_winner != (1 if color == "B" else 2):
                raise AssertionError("winner disagrees with independent rule board")
            break
        if oracle.is_full():
            winner, termination = None, "full_board"
            break
    points = 0.5 if winner is None else (1.0 if winner == candidate_color else 0.0)
    return {
        "format_version": 1, "experiment_id": EXPERIMENT_ID,
        "game_id": _model_game_id(model_id, opponent, opening_index, candidate_color),
        "model_id": model_id, "architecture": model["architecture"], "candidate_games": int(model["games"]),
        "candidate_model_sha256": model["sha256"], "candidate_color": candidate_color,
        "opponent": opponent, "board_size": BOARD_SIZE, "n_in_row": N_IN_ROW,
        "candidate_config": {"algorithm": "AlphaZero PUCT", "configured_simulations": SIMULATIONS,
                             "root_action_visits_expected": 399, "c_puct": CPUCT,
                             "root_noise": False, "temperature": 0.001},
        "opponent_config": json.loads((root / ARTIFACT / "config/opening_schedule.json").read_text())["opponent_protocol"][opponent],
        "opening_group_id": opening["opening_group_id"], "opening_index": opening_index,
        "opening_seed": int(opening["seed"]), "opening": opening["moves"], "seed": int(seed),
        "winner_color": winner, "points": points, "outcome": "draw" if winner is None else f"{winner}_win",
        "termination": termination, "moves": moves, "move_count": len(moves),
        "candidate_cpu_seconds": candidate_cpu, "opponent_cpu_seconds": opponent_cpu,
        "total_cpu_seconds": time.process_time() - started_cpu,
        "total_wall_seconds": time.perf_counter() - started_wall,
    }


def _game_path(root: Path, game_id: str) -> Path:
    return artifact_path(root) / "results/games" / f"{game_id}.json"


def _verify_match_header(row: dict[str, Any], model: dict[str, Any], opponent: str,
                         opening: dict[str, Any], opening_index: int, color: str, seed: int) -> None:
    expected = {
        "game_id": _model_game_id(str(model["model_id"]), opponent, opening_index, color),
        "experiment_id": EXPERIMENT_ID, "model_id": model["model_id"],
        "candidate_model_sha256": model["sha256"], "opponent": opponent,
        "opening_group_id": opening["opening_group_id"], "opening_index": opening_index,
        "candidate_color": color, "seed": seed,
    }
    for key, value in expected.items():
        if row.get(key) != value:
            raise ValueError(f"existing match disagrees with frozen schedule: {key}")


def _replay_match(row: dict[str, Any], schedule: dict[str, Any]) -> None:
    if int(row.get("board_size", -1)) != BOARD_SIZE or int(row.get("n_in_row", -1)) != N_IN_ROW:
        raise ValueError("game rule metadata mismatch")
    if int(row.get("move_count", -1)) != len(row.get("moves", [])):
        raise ValueError("incomplete move sequence")
    opening = schedule["openings"][int(row["opening_index"])]
    if row.get("opening") != opening["moves"]:
        raise ValueError("game contains a different opening than registered")
    board = make_board(BOARD_SIZE, N_IN_ROW, 0)
    oracle = v5_eval._IndependentRuleBoard(BOARD_SIZE, N_IN_ROW)
    winner = None
    for index, move in enumerate(row["moves"]):
        color = str(move["player"])
        expected = "B" if index % 2 == 0 else "W"
        if color != expected:
            raise ValueError("move-color alternation error")
        row_i, col_i = int(move["row"]), int(move["col"])
        if not (0 <= row_i < BOARD_SIZE and 0 <= col_i < BOARD_SIZE):
            raise ValueError("coordinate out of board")
        flat = row_i * BOARD_SIZE + col_i
        if flat not in board.availables or oracle.get((row_i, col_i)) is not None:
            raise ValueError("replayed move is illegal or duplicated")
        board.do_move(flat)
        oracle.place_stone(color, (row_i, col_i))
        won = oracle.check_victory((row_i, col_i), color)
        if bool(board.game_end()[0]) != bool(won or oracle.is_full()):
            raise ValueError("independent and project terminal checks disagree")
        if won:
            winner = color
            if index != len(row["moves"]) - 1:
                raise ValueError("moves continue after a five-in-row terminal")
            break
        if oracle.is_full() and index != len(row["moves"]) - 1:
            raise ValueError("moves continue after a full-board draw")
    if row.get("termination") != ("five_in_row" if winner else "full_board"):
        raise ValueError("termination label disagrees with replay")
    if row.get("winner_color") != winner:
        raise ValueError("winner label disagrees with replay")
    expected_points = 0.5 if winner is None else (1.0 if winner == row["candidate_color"] else 0.0)
    if float(row.get("points", -1)) != expected_points:
        raise ValueError("candidate points disagree with replayed result")
    for move in row["moves"]:
        if move.get("opening"):
            continue
        if move.get("actor") == row["model_id"]:
            if move.get("algorithm") != "AlphaZero-PUCT" or int(move.get("configured_simulations", -1)) != SIMULATIONS:
                raise ValueError("candidate move used a different search protocol")
            if int(move.get("root_action_visits", -1)) != 399:
                raise ValueError("candidate PUCT root visit count differs from V7.1 (expected 399)")
        elif row["opponent"] == "B@50ms":
            if move.get("algorithm") != "pure Minimax" or move.get("configured_time_limit_seconds") != 0.05 or int(move.get("max_depth", -1)) != 4:
                raise ValueError("B@50ms move has inconsistent protocol metadata")
        elif row["opponent"] in {"C@50ms", "C@200ms"}:
            budget = 0.05 if row["opponent"] == "C@50ms" else 0.2
            if move.get("algorithm") != "Alpha-Beta" or move.get("configured_time_limit_seconds") != budget or int(move.get("max_depth", -1)) != 69 or int(move.get("candidate_radius", -1)) != 2:
                raise ValueError("C move has inconsistent protocol metadata")


def _expected_matches(models: list[dict[str, Any]], schedule: dict[str, Any]):
    for model in models:
        for opponent in OPPONENTS:
            for index, opening in enumerate(schedule["openings"]):
                for color_index, color in enumerate(("B", "W")):
                    seed = int(schedule["seed"] * 100 + index * 2 + color_index)
                    yield model, opponent, opening, index, color, seed


def run_eval_batch(root: str | Path = ROOT, *, max_new_games: int = 40) -> dict[str, Any]:
    root = Path(root).resolve()
    write_registration(root)
    torch.set_num_threads(min(3, os.cpu_count() or 1))
    try:
        torch.set_num_interop_threads(min(3, os.cpu_count() or 1))
    except RuntimeError:
        pass
    schedule = prepare_openings(root)
    manifest = _model_manifest(root)
    models = manifest["models"]
    games_dir = artifact_path(root) / "results/games"
    games_dir.mkdir(parents=True, exist_ok=True)
    progress_path = artifact_path(root) / "results/evaluation_progress.json"
    expected_total = len(models) * len(OPPONENTS) * OPENING_GROUPS * 2
    existing = sorted(games_dir.glob("*.json"))
    done_ids = {p.stem for p in existing}
    if len(done_ids) != len(existing):
        raise ValueError("duplicate evaluation result IDs")
    valid_rows = []
    for path in existing:
        row = json.loads(path.read_text(encoding="utf-8"))
        model = next(m for m in models if m["model_id"] == row.get("model_id"))
        opening = schedule["openings"][int(row["opening_index"])]
        _replay_match(row, schedule)
        valid_rows.append(row)

    model_cache: dict[str, E3PolicyValueNet] = {}
    new_count, last_game_id = 0, None
    for model, opponent, opening, index, color, seed in _expected_matches(models, schedule):
        game_id = _model_game_id(model["model_id"], opponent, index, color)
        path = _game_path(root, game_id)
        if path.is_file():
            row = json.loads(path.read_text(encoding="utf-8"))
            _verify_match_header(row, model, opponent, opening, index, color, seed)
            _replay_match(row, schedule)
            continue
        row = play_match(root, model, opponent, opening, index, color, seed, model_cache)
        _verify_match_header(row, model, opponent, opening, index, color, seed)
        _replay_match(row, schedule)
        atomic_json(path, row)
        new_count += 1
        last_game_id = game_id
        valid_rows.append(row)
        existing.append(path)
        atomic_json(progress_path, {
            "format_version": 1, "experiment_id": EXPERIMENT_ID,
            "planned_games": expected_total, "completed_games": len(valid_rows),
            "unique_game_ids": len({r["game_id"] for r in valid_rows}),
            "last_game_id": game_id,
            "cumulative_cpu_seconds": float(sum(float(r["total_cpu_seconds"]) for r in valid_rows)),
            "cumulative_wall_seconds": float(sum(float(r["total_wall_seconds"]) for r in valid_rows)),
            "phase": "evaluation", "completed": len(valid_rows) == expected_total,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        })
        if new_count >= max_new_games:
            break
    return {"new_games": new_count, "completed_games": len(valid_rows),
            "planned_games": expected_total, "last_game_id": last_game_id,
            "cumulative_cpu_seconds": float(sum(float(r["total_cpu_seconds"]) for r in valid_rows)),
            "cumulative_wall_seconds": float(sum(float(r["total_wall_seconds"]) for r in valid_rows)),
            "complete": len(valid_rows) == expected_total}


def bootstrap_ci(values: list[float], *, seed: int, reps: int = BOOTSTRAP_REPS) -> list[float]:
    array = np.asarray(values, dtype=np.float64)
    if len(array) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    means = np.mean(array[rng.integers(0, len(array), size=(reps, len(array)))], axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def summarize(root: str | Path = ROOT) -> list[dict[str, Any]]:
    root = Path(root).resolve()
    schedule = prepare_openings(root)
    manifest = _model_manifest(root)
    game_paths = sorted((artifact_path(root) / "results/games").glob("*.json"))
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in game_paths]
    expected = len(manifest["models"]) * len(OPPONENTS) * GAMES_PER_CONDITION
    if len(rows) != expected:
        raise ValueError(f"cannot summarize incomplete V7.4 evaluation: {len(rows)}/{expected} games")
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        by_key.setdefault((row["model_id"], row["opponent"]), []).append(row)
    summaries = []
    for model in manifest["models"]:
        for opponent in OPPONENTS:
            condition = by_key.get((model["model_id"], opponent), [])
            if len(condition) != GAMES_PER_CONDITION:
                raise ValueError(f"missing games for {model['model_id']}/{opponent}")
            if sum(row["candidate_color"] == "B" for row in condition) != OPENING_GROUPS:
                raise ValueError("candidate colors are not balanced")
            points = np.asarray([float(row["points"]) for row in condition])
            opening_scores = {}
            for opening in schedule["openings"]:
                pair = [row for row in condition if row["opening_group_id"] == opening["opening_group_id"]]
                if len(pair) != 2 or {row["candidate_color"] for row in pair} != {"B", "W"}:
                    raise ValueError("opening pair does not contain one game per color")
                opening_scores[opening["opening_group_id"]] = float(np.mean([row["points"] for row in pair]))
            wins = sum(row["winner_color"] == row["candidate_color"] for row in condition)
            draws = sum(row["winner_color"] is None for row in condition)
            losses = len(condition) - wins - draws
            black = [row for row in condition if row["candidate_color"] == "B"]
            white = [row for row in condition if row["candidate_color"] == "W"]
            candidate_moves = [move for row in condition for move in row["moves"] if move.get("actor") == model["model_id"]]
            opponent_moves = [move for row in condition for move in row["moves"] if move.get("actor") == opponent]
            pair_seed = int.from_bytes(hashlib.sha256(f"v7.4:{model['model_id']}:{opponent}".encode()).digest()[:4], "big")
            ci = bootstrap_ci(list(opening_scores.values()), seed=pair_seed)
            summary = {
                "experiment_id": EXPERIMENT_ID, "model_id": model["model_id"], "arm": model["arm"],
                "architecture": model["architecture"], "training_games": int(model["games"]),
                "training_cpu_seconds": float(model["training_cpu_seconds"]), "opponent": opponent,
                "games": len(condition), "wins": wins, "draws": draws, "losses": losses,
                "points": wins + draws / 2, "score_rate": float(np.mean(points)),
                "ci95_low": ci[0], "ci95_high": ci[1],
                "paired_opening_scores": opening_scores,
                "black_games": len(black), "black_wins": sum(r["winner_color"] == "B" for r in black),
                "black_draws": sum(r["winner_color"] is None for r in black),
                "black_losses": sum(r["winner_color"] == "W" for r in black),
                "black_score_rate": float(np.mean([r["points"] for r in black])),
                "white_games": len(white), "white_wins": sum(r["winner_color"] == "W" for r in white),
                "white_draws": sum(r["winner_color"] is None for r in white),
                "white_losses": sum(r["winner_color"] == "B" for r in white),
                "white_score_rate": float(np.mean([r["points"] for r in white])),
                "mean_game_moves": float(np.mean([r["move_count"] for r in condition])),
                "mean_candidate_cpu_seconds_per_move": float(np.mean([m["cpu_seconds"] for m in candidate_moves])),
                "mean_candidate_elapsed_seconds_per_move": float(np.mean([m["elapsed_seconds"] for m in candidate_moves])),
                "mean_candidate_nodes_per_move": float(np.mean([m["search_nodes"] for m in candidate_moves])),
                "mean_candidate_depth": float(np.mean([m["search_depth"] for m in candidate_moves])),
                "mean_opponent_cpu_seconds_per_move": float(np.mean([m["cpu_seconds"] for m in opponent_moves])),
                "mean_opponent_depth": float(np.mean([m["search_depth"] for m in opponent_moves])),
                "mean_opponent_nodes_per_move": float(np.mean([m["search_nodes"] for m in opponent_moves])),
                "opponent_timeout_fraction": float(np.mean([bool(m.get("timed_out", False)) for m in opponent_moves])) if opponent_moves else 0.0,
            }
            atomic_json(artifact_path(root) / "results/summaries" / f"{model['model_id']}_vs_{opponent.replace('@','').replace('-','')}.json", summary)
            summaries.append(summary)

    pairwise = []
    for games in EVAL_GAMES:
        for opponent in OPPONENTS:
            cnn = by_key[(f"N1_CNN_G{games}", opponent)]
            resnet = by_key[(f"N2_ResNet_G{games}", opponent)]
            cnn_by_opening = {}
            resnet_by_opening = {}
            for opening in schedule["openings"]:
                cnn_pair = [r for r in cnn if r["opening_group_id"] == opening["opening_group_id"]]
                res_pair = [r for r in resnet if r["opening_group_id"] == opening["opening_group_id"]]
                cnn_by_opening[opening["opening_group_id"]] = float(np.mean([r["points"] for r in cnn_pair]))
                resnet_by_opening[opening["opening_group_id"]] = float(np.mean([r["points"] for r in res_pair]))
            diffs = [resnet_by_opening[k] - cnn_by_opening[k] for k in cnn_by_opening]
            seed = int.from_bytes(hashlib.sha256(f"e3-pair:{games}:{opponent}".encode()).digest()[:4], "big")
            pairwise.append({"games": games, "opponent": opponent,
                             "cnn_score_rate": float(np.mean(list(cnn_by_opening.values()))),
                             "resnet_score_rate": float(np.mean(list(resnet_by_opening.values()))),
                             "resnet_minus_cnn": float(np.mean(diffs)),
                             "paired_ci95": bootstrap_ci(diffs, seed=seed),
                             "same_opening_differences": diffs})
    atomic_json(artifact_path(root) / "results/paired_network_deltas.json", pairwise)
    _write_csv(root, summaries, pairwise)
    draw_charts(root, summaries)
    return summaries


def _write_csv(root: Path, summaries: list[dict[str, Any]], pairwise: list[dict[str, Any]]) -> None:
    import csv
    result_dir = artifact_path(root) / "results"
    fields = [key for key in summaries[0] if key != "paired_opening_scores"]
    with (result_dir / "scores.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{key: row[key] for key in fields} for row in summaries])
    fields = ["games", "opponent", "cnn_score_rate", "resnet_score_rate", "resnet_minus_cnn", "ci95_low", "ci95_high"]
    with (result_dir / "paired_network_deltas.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in pairwise:
            writer.writerow({"games": row["games"], "opponent": row["opponent"],
                             "cnn_score_rate": row["cnn_score_rate"], "resnet_score_rate": row["resnet_score_rate"],
                             "resnet_minus_cnn": row["resnet_minus_cnn"],
                             "ci95_low": row["paired_ci95"][0], "ci95_high": row["paired_ci95"][1]})


def draw_charts(root: Path, summaries: list[dict[str, Any]]) -> list[str]:
    chart_dir = artifact_path(root) / "charts"
    chart_dir.mkdir(parents=True, exist_ok=True)
    # The default DejaVu font lacks the Chinese labels used by these figures.
    plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    colors = {"A": "#2878B5", "B@50ms": "#E07B39", "C@50ms": "#32965A", "C@200ms": "#C94949"}
    by_key = {(row["model_id"], row["opponent"]): row for row in summaries}
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
    for ax, opponent in zip(axes.flat, OPPONENTS):
        for arm, style in (("N1_CNN", "o-"), ("N2_ResNet", "s--")):
            rows = [by_key[(f"{arm}_G{games}", opponent)] for games in EVAL_GAMES]
            ax.plot(EVAL_GAMES, [r["score_rate"] for r in rows], style,
                    color=colors[opponent], label=arm, linewidth=1.7, markersize=6)
        ax.axhline(0.5, color="#888888", linestyle=":", linewidth=0.8)
        ax.set_title(opponent)
        ax.set_xlabel("训练局数")
        ax.set_ylabel("得分率")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle("CNN 与 ResNet 棋力成长（真实 1K/3K/5K 检查点）")
    fig.tight_layout()
    growth = chart_dir / "cnn_resnet_growth.png"
    fig.savefig(growth, dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    markers = {"A": "o", "B@50ms": "s", "C@50ms": "^", "C@200ms": "D"}
    for arm, linestyle in (("N1_CNN", "-"), ("N2_ResNet", "--")):
        for opponent in OPPONENTS:
            rows = [by_key[(f"{arm}_G{games}", opponent)] for games in EVAL_GAMES]
            ax.plot([r["training_cpu_seconds"] / 3600 for r in rows],
                    [r["score_rate"] for r in rows], linestyle + markers[opponent],
                    label=f"{arm} · {opponent}", markersize=5, linewidth=1.4)
    ax.axhline(0.5, color="#888888", linestyle=":", linewidth=0.8)
    ax.set_xlabel("训练累计 CPU 小时（真实检查点）")
    ax.set_ylabel("得分率")
    ax.set_title("累计 CPU 投入与棋力（不插值）")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    cpu = chart_dir / "cpu_investment_vs_score.png"
    fig.savefig(cpu, dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, games in zip(axes, (3_000, 5_000)):
        x = np.arange(len(OPPONENTS))
        width = 0.34
        for j, arm in enumerate(ARMS):
            values = [by_key[(f"{arm}_G{games}", opponent)]["score_rate"] for opponent in OPPONENTS]
            ax.bar(x + (j - .5) * width, values, width, label=arm,
                   color="#3878c6" if arm == "N1_CNN" else "#dd7d37")
        ax.set_xticks(x, OPPONENTS)
        ax.set_title(f"{games // 1000}K 检查点")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
    axes[0].set_ylabel("得分率")
    fig.suptitle("CNN 与 ResNet 对四位传统 AI 的比较")
    fig.tight_layout()
    comparison = chart_dir / "four_opponent_comparison.png"
    fig.savefig(comparison, dpi=170)
    plt.close(fig)
    return [str(growth), str(cpu), str(comparison)]


def audit(root: str | Path = ROOT) -> dict[str, Any]:
    root = Path(root).resolve()
    schedule = prepare_openings(root)
    manifest = _model_manifest(root)
    expected = list(_expected_matches(manifest["models"], schedule))
    expected_ids = {_model_game_id(model["model_id"], opponent, index, color)
                    for model, opponent, _, index, color, _seed in expected}
    if len(expected_ids) != 960:
        raise ValueError(f"expected schedule IDs are not 960 unique: {len(expected_ids)}")
    games_dir = artifact_path(root) / "results/games"
    found = sorted(games_dir.glob("*.json")) if games_dir.exists() else []
    actual = {path.stem for path in found}
    if actual != expected_ids:
        raise ValueError(f"evaluation result set mismatch: missing={len(expected_ids-actual)} extra={len(actual-expected_ids)}")
    model_by_id = {row["model_id"]: row for row in manifest["models"]}
    seen = set()
    for path in found:
        row = json.loads(path.read_text(encoding="utf-8"))
        if row["game_id"] in seen:
            raise ValueError("duplicate game ID")
        seen.add(row["game_id"])
        model = model_by_id[row["model_id"]]
        opening = schedule["openings"][int(row["opening_index"])]
        color_index = 0 if row["candidate_color"] == "B" else 1
        seed = int(schedule["seed"] * 100 + int(row["opening_index"]) * 2 + color_index)
        _verify_match_header(row, model, row["opponent"], opening, int(row["opening_index"]), row["candidate_color"], seed)
        _replay_match(row, schedule)
    summary_count = len(summarize(root))
    result = {
        "complete": len(found) == 960 and len(seen) == 960 and summary_count == 24,
        "experiment_id": EXPERIMENT_ID, "audited_games": len(found), "unique_game_ids": len(seen),
        "legal_replays": len(found), "model_opponent_conditions": summary_count,
        "opening_groups": len(schedule["openings"]), "opening_schedule_sha256": schedule["file_sha256"],
        "models_sha256": {row["model_id"]: row["sha256"] for row in manifest["models"]},
        "game_ids_disjoint": True, "color_swap_pairs_complete": True,
        "audit_completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(artifact_path(root) / "results/audit.json", result)
    return result


def build_report(root: str | Path = ROOT) -> str:
    root = Path(root).resolve()
    artifact = artifact_path(root)
    config = load_config(root)
    schedule = prepare_openings(root)
    manifest = _model_manifest(root)
    eval_progress_path = artifact / "results/evaluation_progress.json"
    eval_progress = json.loads(eval_progress_path.read_text(encoding="utf-8")) if eval_progress_path.is_file() else {"completed_games": 0, "planned_games": 960}
    summaries_path = artifact / "results/scores.csv"
    summaries: list[dict[str, Any]] = []
    if summaries_path.is_file():
        import csv
        with summaries_path.open(encoding="utf-8", newline="") as handle:
            summaries = list(csv.DictReader(handle))
    complete = len(summaries) == 24 and int(eval_progress.get("completed_games", 0)) == 960

    preflight = json.loads((artifact / "results/preflight.json").read_text(encoding="utf-8"))
    thread3_path = artifact / "results/preflight_threads3.json"
    old_eval_preflight_path = root / "research/g_v7_1/results/preflight.json"
    old_eval_preflight = json.loads(old_eval_preflight_path.read_text(encoding="utf-8")) if old_eval_preflight_path.is_file() else None

    training_rows: dict[str, list[dict[str, Any]]] = {}
    for arm in ARMS:
        rows = []
        log = artifact / "results/training" / f"{arm}.jsonl"
        if log.is_file():
            rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line]
        training_rows[arm] = rows
    model_rows = manifest.get("models", [])
    by_model = {row["model_id"]: row for row in model_rows}

    score_table = []
    score_map = {}
    for row in summaries:
        key = (row["model_id"], row["opponent"])
        score_map[key] = row
    for arm in ARMS:
        for games in EVAL_GAMES:
            line = [f"{arm} G{games // 1000}K"]
            for opponent in OPPONENTS:
                row = score_map.get((f"{arm}_G{games}", opponent))
                if row:
                    line.append(f"{float(row['score_rate']):.1%} [{float(row['ci95_low']):.1%}, {float(row['ci95_high']):.1%}] ({int(float(row['wins']))}-{int(float(row['draws']))}-{int(float(row['losses']))})")
                else:
                    line.append("未完成")
            score_table.append("| " + " | ".join(line) + " |")

    paired_path = artifact / "results/paired_network_deltas.json"
    paired = json.loads(paired_path.read_text(encoding="utf-8")) if paired_path.is_file() else []
    paired_lines = []
    for row in paired:
        ci = row["paired_ci95"]
        paired_lines.append(f"| {row['games'] // 1000}K | {row['opponent']} | {row['cnn_score_rate']:.1%} | {row['resnet_score_rate']:.1%} | {row['resnet_minus_cnn']:+.1%} | [{ci[0]:+.1%}, {ci[1]:+.1%}] |")

    model_lines = []
    for row in model_rows:
        move_rows = [summary for summary in summaries if summary["model_id"] == row["model_id"]]
        if move_rows:
            inference = float(np.mean([float(item["mean_candidate_cpu_seconds_per_move"]) for item in move_rows]))
        else:
            inference = float("nan")
        model_lines.append(f"| {row['model_id']} | {row['parameter_count']:,} | {row['environment_states']:,} | {row['training_cpu_seconds']/3600:.2f} | {inference:.4f} | `{row['sha256']}` |")

    opponent_protocol = [
        "| A | 原规则 AI，自然思考，不人为等待 |",
        "| B@50ms | 纯 Minimax，无 Alpha-Beta；深度 4、候选半径 2、50ms/步 |",
        "| C@50ms | Alpha-Beta；max_depth=69、candidate_radius=2、50ms/步 |",
        "| C@200ms | Alpha-Beta；max_depth=69、candidate_radius=2、200ms/步 |",
    ]

    per_arm_summary = []
    for arm in ARMS:
        progress_path = artifact / "results" / f"{arm}_progress.json"
        progress = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.is_file() else {}
        if progress:
            per_arm_summary.append(f"- **{arm}**：{progress.get('games_completed',0):,}/5,000 局，{progress.get('environment_states',0):,} 个训练状态，{progress.get('optimizer_updates',0):,} 次更新，累计 {float(progress.get('cumulative_cpu_seconds',0))/3600:.2f} CPU 小时，回放池 {progress.get('replay_samples',0):,}/10,000。")
        else:
            per_arm_summary.append(f"- **{arm}**：尚无已保存进度。")
        if training_rows[arm]:
            first, last = training_rows[arm][0], training_rows[arm][-1]
            per_arm_summary.append(f"  - 最近损失 {last['loss']:.4f}，策略熵 {last['policy_entropy']:.4f}；首末记录不作为棋力结论。")

    actual_eval_cpu = sum(float(row["total_cpu_seconds"]) for p in (artifact / "results/games").glob("*.json") for row in [json.loads(p.read_text(encoding="utf-8"))])
    actual_eval_wall = sum(float(row["total_wall_seconds"]) for p in (artifact / "results/games").glob("*.json") for row in [json.loads(p.read_text(encoding="utf-8"))])
    train_cpu = sum(float(json.loads(p.read_text(encoding="utf-8")).get("cumulative_cpu_seconds", 0.0)) for p in (artifact / "results").glob("*_progress.json") if p.name != "evaluation_progress.json")

    cpu_match_lines = []
    cnn_rows = [row for row in model_rows if row["arm"] == "N1_CNN"]
    res_rows = [row for row in model_rows if row["arm"] == "N2_ResNet"]
    used_res: set[str] = set()
    match_pairs = []
    for cnn_row in cnn_rows:
        candidates = [row for row in res_rows if row["model_id"] not in used_res]
        if not candidates:
            break
        res_row = min(candidates, key=lambda row: abs(row["training_cpu_seconds"] - cnn_row["training_cpu_seconds"]))
        used_res.add(res_row["model_id"])
        gap = abs(res_row["training_cpu_seconds"] - cnn_row["training_cpu_seconds"])
        match_pairs.append((cnn_row, res_row, gap))
        cpu_match_lines.append(f"| {cnn_row['model_id']} | {cnn_row['training_cpu_seconds']/3600:.2f} | {res_row['model_id']} | {res_row['training_cpu_seconds']/3600:.2f} | {gap/3600:.2f} |")

    lines = [
        "# WuziQ V7.4 E3：CNN 与 ResNet 网络结构敏感性实验",
        "",
        f"- 实验分支：`{BRANCH}`",
        f"- 训练基线：`{config['training_base_commit']}`；评测基线：`{config['evaluation_base_commit']}`",
        f"- 实验配置 SHA-256：`{config['config_sha256']}`",
        f"- 开局表 SHA-256（规范化内容）：`{schedule['file_sha256']}`；新开局 D4 历史重叠：{schedule['historical_d4_overlap']}",
        f"- 报告生成时间：{datetime.now(timezone.utc).isoformat()}",
        "",
        "## 执行状态与资源",
        "",
        f"训练为每个模型从零开始，均使用 9×9 自由连五、PUCT-400、c_puct=5、10,000 条增强样本回放池、batch 512、Adam、lr=0.002、KL 目标 0.02、最多 5 epochs、8 倍对称增强和空盘开局。两组共用种子计划并串行自我对弈。训练时 PyTorch 单线程，减少小型棋盘卷积的线程调度成本；评测统一 3 线程。没有教师棋谱、蒸馏或规则补丁。",
        "",
        *per_arm_summary,
        "",
        f"预检环境为 {preflight['hardware']['cpu_count_available']} 个可用 CPU，{preflight['hardware']['memory_bytes']/1024**3:.1f} GiB 可用内存、{preflight['hardware']['disk_bytes_available']/1024**3:.2f} GiB 可用磁盘。单线程真实 PUCT-400 完整局预检为 CNN {preflight['arms'][0]['selfplay_cpu_seconds']:.1f}s/{preflight['arms'][0]['preflight_game_moves']} 手、ResNet {preflight['arms'][1]['selfplay_cpu_seconds']:.1f}s/{preflight['arms'][1]['preflight_game_moves']} 手；每个网络另测一轮 batch-512 更新 {preflight['arms'][0]['one_512_batch_update_cpu_seconds']:.2f}s / {preflight['arms'][1]['one_512_batch_update_cpu_seconds']:.2f}s。训练 CPU 估计为 {preflight['optimistic_cpu_hours']:.1f}/{preflight['normal_cpu_hours']:.1f}/{preflight['conservative_cpu_hours']:.1f} 小时（乐观/中性/保守）。V7.1 的 960 局历史评测预估为 {old_eval_preflight['estimated_cpu_hours']['normal']:.2f} CPU 小时；本轮 ResNet 评测计算可能更重，须以实测更新估计。",
        f"目前累计训练 CPU {train_cpu/3600:.2f} 小时；评测 CPU {actual_eval_cpu/3600:.2f} 小时，记录的逐局 wall 时间合计 {actual_eval_wall/3600:.2f} 小时。评测完成 {eval_progress.get('completed_games',0)}/960 局。",
        "",
        "## 网络与模型检查点",
        "",
        "N1 精确保留上游 4-plane CNN 32/64/128 主干和原策略/价值头；N2 使用 4-plane 输入、64 通道 stem、3 个双卷积残差块，后接相同维度和语义的策略/价值头。N2 未使用 BatchNorm、dropout 或额外特征，避免加入第二个结构变量。每个数字为已保存权重实际测量值。",
        "",
        "| 检查点 | 参数量 | 训练状态 | 累计训练 CPU 小时 | 平均每步推理 CPU 秒 | 权重 SHA-256 |",
        "|---|---:|---:|---:|---:|---|",
        *model_lines,
        "",
        "## 对 A/B/C 的正式评测",
        "",
        "每个模型与每个对手 40 局，20 组相同六手开局交换黑白。六个模型使用同一冻结开局表和每组相同种子。区间基于 20 个换色开局配对得分的 bootstrap 95% CI，故描述开局间不确定性；每个模型/对手仍只有 40 局。括号为胜-平-负。",
        "",
        "| 模型 | A | B@50ms | C@50ms | C@200ms |",
        "|---|---:|---:|---:|---:|",
        *score_table,
        "",
        "| 对手 | 评测设置 |",
        "|---|---|",
        *opponent_protocol,
        "",
        "## 同训练局数下的配对 CNN/ResNet 差异",
        "",
        "差值为 ResNet − CNN，同一训练局数、同一对手和同一开局的两色平均配对；正值表示 ResNet 得分更高。",
        "",
        "| 训练局数 | 对手 | CNN 得分率 | ResNet 得分率 | 配对差 | 配对 95% CI |",
        "|---:|---|---:|---:|---:|---:|",
        *paired_lines,
        "",
        "## 同 CPU 投入的实测检查点",
        "",
        "训练速度不同，1K/3K/5K 的累计 CPU 小时不完全相同。下表只配对真实保存的检查点，不插值；CPU 差列展示每对时间并非完全相等。棋力仍按前表同条件实战得分率读取。",
        "",
        "| CNN 检查点 | CNN CPU 小时 | ResNet 检查点 | ResNet CPU 小时 | CPU 差小时 |",
        "|---|---:|---|---:|---:|",
        *cpu_match_lines,
        "",
        "## 图表",
        "",
        "![CNN 与 ResNet 棋力成长](charts/cnn_resnet_growth.png)",
        "",
        "![CPU 投入与棋力](charts/cpu_investment_vs_score.png)",
        "",
        "![四位传统 AI 成绩](charts/four_opponent_comparison.png)",
        "",
        "## 解释与局限",
        "",
        "本实验只用一个共同随机种子分别训练一条 CNN 和 ResNet 轨迹；换色开局配对降低了局面偏差，但不能估计不同训练随机种子的方差。每个条件 40 局是结构初筛，不足以将小差距解释为架构普遍优劣。网络参数量不同，网络结构是本轮唯一训练变量；实战 PUCT 次数保持 400，因而搜索预算不会被误记为学习收益。",
        "",
        "报告不以训练 loss 下降作为棋力提升。针对 C 系列的成绩来自统一限时引擎，C 的实际完成深度/节点/耗时按每步记录；限时搜索受运行环境性能影响，应结合本报告环境设置解释。",
        "",
        f"数据审计：{'960 局完整' if complete else '未完整，当前阶段结果不得宣称全部验收'}；完整逐局 JSON 位于 `results/games/`，汇总 CSV 位于 `results/scores.csv`，配对差异为 `results/paired_network_deltas.csv`。",
        "",
    ]
    content = "\n".join(lines)
    path = artifact / "REPORT.md"
    path.write_text(content, encoding="utf-8")
    return content


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="V7.4 E3 frozen evaluation")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("openings")
    batch = sub.add_parser("eval")
    batch.add_argument("--max-new-games", type=int, default=40)
    sub.add_parser("audit")
    sub.add_parser("summarize")
    sub.add_parser("report")
    args = parser.parse_args()
    if args.command == "openings":
        result = prepare_openings()
    elif args.command == "eval":
        result = run_eval_batch(max_new_games=args.max_new_games)
    elif args.command == "audit":
        result = audit()
    elif args.command == "summarize":
        result = summarize()
    else:
        result = {"report_path": str(artifact_path() / "REPORT.md"), "characters": len(build_report())}
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()

