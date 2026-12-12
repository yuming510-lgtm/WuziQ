"""V7.5 unified AlphaZero/C-engine calibration and evaluation.

No model weights are trained or changed here.  The fixed-node mode is provided
by the optional SearchConfig.node_limit field in src.ai and uses the existing
candidate generation, evaluation, ordering and Alpha-Beta recursion.
"""
from __future__ import annotations

from datetime import datetime, timezone
from collections import Counter
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import time
import shutil
import zipfile
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ...ai import SearchConfig, choose_move
from ...gomoku import GomokuBoard
from . import v5_evaluation, v6_8_tournament
from .v5_reference import instrumented_player, make_board
from .v7_4_e3_network import E3PolicyValueNet

ROOT = Path(__file__).resolve().parents[3]
ARTIFACT = Path("research/g_v7_5_calibration")
BRANCH = "research/alphazero-g-v7-5-evaluation-calibration"
BASE_V71 = "aa6ce6725beb98fb917ccf406db87a67599e69dd"
BASE_E3 = "839391773f1fd50ec317a2c6cf1749854262903c"
EXPERIMENT_ID = "wuziq-alphazero-g-v7-5-evaluation-calibration"
SEED = 750_501
BOARD_SIZE = 9
N_IN_ROW = 5
SIMULATIONS = 400
CPUCT = 5.0
OPENING_GROUPS = 20
GAMES_PER_CONDITION = 40
NODE_BUDGETS = (300, 600, 1500, 3000)
CALIBRATION_POSITIONS = 200
SAFETY_SECONDS = 30.0
BOOTSTRAP_REPS = 10_000
OPPONENTS_TIME = ("C@50ms", "C@200ms")
MODEL_SPECS: tuple[dict[str, Any], ...] = (
    {"model_id": "M1", "label": "原始串行 CNN G5K", "architecture": "N1_CNN",
     "games": 5000, "environment_states": 87999, "optimizer_updates": 4999,
     "source_commit": "ed7890e61034455c19b2c3bb37d6c6f3b7c8df6a",
     "source": "V6.8", "source_path": "research/g_v6_8/models/G5000.pt",
     "path": "research/g_v7_5_calibration/models/M1_original_CNN_G5000.pt",
     "sha256": "cc383f0667cfe02b8e8ccbaecf51eccc2c4f088d56c836a4e91e016cfae3ee97",
     "history_C50": 0.40, "history_C200": 0.10},
    {"model_id": "M2", "label": "原始串行 CNN G30K", "architecture": "N1_CNN",
     "games": 30000, "environment_states": 522270, "optimizer_updates": 29999,
     "source_commit": "ee21194909002628318f7b0bb546aec63e8936d0",
     "source": "V6.9 serial", "source_path": "research/g_v7_1/models/G30000.pt",
     "path": "research/g_v7_5_calibration/models/M2_original_CNN_G30000.pt",
     "sha256": "fe8bfbac45ba1dcce090c48aedcbf7b1cac457ad3c21621192ad6f2dabc2cb2c",
     "history_C50": 0.50, "history_C200": 0.2125},
    {"model_id": "M3", "label": "E3 CNN G3K", "architecture": "N1_CNN",
     "games": 3000, "environment_states": 53519, "optimizer_updates": 2998,
     "source_commit": BASE_E3, "source": "V7.4 E3", "source_path": "research/g_v7_4_e3/models/N1_CNN_G3000.pt",
     "path": "research/g_v7_5_calibration/models/M3_E3_CNN_G3000.pt",
     "sha256": "6f55b2a59b1b9d90d534446abb044e8eb6c2f9fa940fd4355c31f4fc3a02e7f9",
     "history_C50": 0.65, "history_C200": 0.10},
    {"model_id": "M4", "label": "E3 CNN G5K", "architecture": "N1_CNN",
     "games": 5000, "environment_states": 87923, "optimizer_updates": 4998,
     "source_commit": BASE_E3, "source": "V7.4 E3", "source_path": "research/g_v7_4_e3/models/N1_CNN_G5000.pt",
     "path": "research/g_v7_5_calibration/models/M4_E3_CNN_G5000.pt",
     "sha256": "1a108d88e4ff63dc125acdcab69ed83c3a3aee291fccb7c854014980f239be74",
     "history_C50": 0.675, "history_C200": 0.0125},
    {"model_id": "M5", "label": "E3 ResNet G5K", "architecture": "N2_ResNet",
     "games": 5000, "environment_states": 89603, "optimizer_updates": 4998,
     "source_commit": BASE_E3, "source": "V7.4 E3", "source_path": "research/g_v7_4_e3/models/N2_ResNet_G5000.pt",
     "path": "research/g_v7_5_calibration/models/M5_E3_ResNet_G5000.pt",
     "sha256": "f7b6cf324ea3474222e57243c92f75bf6d928b756bc7b59713e327ddf857876e",
     "history_C50": 0.70, "history_C200": 0.10},
)


def artifact_path(root: str | Path = ROOT) -> Path:
    return Path(root).resolve() / ARTIFACT


def sha_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _configure_torch() -> dict[str, int]:
    """Constrain every evaluation process to one deterministic Torch thread."""
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # PyTorch only permits setting interop threads before its first parallel op.
        pass
    return {"torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads()}


def atomic_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    with temp.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temp, path)


def canonical_sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def initialize(root: str | Path = ROOT) -> dict[str, Any]:
    root = Path(root).resolve()
    branch = subprocess.run(["git", "branch", "--show-current"], cwd=root,
                            check=True, capture_output=True, text=True).stdout.strip()
    if branch != BRANCH:
        raise ValueError(f"V7.5 must run on {BRANCH}, found {branch}")
    art = artifact_path(root)
    for name in ("config", "models", "results/games", "results/calibration",
                 "results/summaries", "charts", "recovery"):
        (art / name).mkdir(parents=True, exist_ok=True)
    model_rows: list[dict[str, Any]] = []
    for spec in MODEL_SPECS:
        target = root / spec["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        source = root / spec["source_path"]
        if not target.exists():
            target.write_bytes(source.read_bytes())
        digest = sha_file(target)
        if digest != spec["sha256"]:
            raise ValueError(f"frozen model SHA-256 mismatch for {spec['model_id']}: {digest}")
        checkpoint = torch.load(target, map_location="cpu", weights_only=False)
        if int(checkpoint.get("games_completed", -1)) != int(spec["games"]):
            raise ValueError(f"training count mismatch for {spec['model_id']}")
        if int(checkpoint.get("board_size", -1)) != BOARD_SIZE or int(checkpoint.get("n_in_row", -1)) != N_IN_ROW:
            raise ValueError(f"rule/network metadata mismatch for {spec['model_id']}")
        architecture = str(spec["architecture"])
        model = E3PolicyValueNet(BOARD_SIZE, architecture, seed=SEED)
        model.load_policy_param(checkpoint["model_state"])
        model.network.eval()
        model_rows.append({**spec, "parameter_count": sum(p.numel() for p in model.network.parameters()),
                           "model_sha256": digest, "board_size": BOARD_SIZE, "n_in_row": N_IN_ROW,
                           "simulations_per_move": SIMULATIONS, "weights_frozen": True})
    manifest = {"experiment_id": EXPERIMENT_ID, "frozen": True, "models": model_rows,
                "no_training": True}
    atomic_json(art / "config/model_manifest.json", manifest)

    source_schedule_path = root / "research/g_v7_1/config/opening_schedule.json"
    schedule_path = art / "config/opening_schedule.json"
    schedule = json.loads(source_schedule_path.read_text(encoding="utf-8"))
    if len(schedule.get("opening_groups", [])) != OPENING_GROUPS:
        raise ValueError("V7.1 opening schedule must contain 20 pairs")
    source_registration = json.loads((root / "research/g_v7_1/config/registration.json").read_text(encoding="utf-8"))
    opening_sha = source_registration["opening_schedule_sha256"]
    if schedule.get("opening_schedule_sha256") != opening_sha:
        raise ValueError("V7.1 opening schedule and registration SHA disagree")
    if schedule_path.exists() and schedule_path.read_bytes() != source_schedule_path.read_bytes():
        raise ValueError("V7.5 registered opening schedule differs from V7.1 source")
    schedule_path.write_bytes(source_schedule_path.read_bytes())

    base_ai = subprocess.run(["git", "show", f"{BASE_E3}:src/ai.py"], cwd=root,
                             check=True, capture_output=True).stdout
    registration = {
        "experiment_id": EXPERIMENT_ID, "branch": BRANCH,
        "base_v71_evaluation_commit": BASE_V71, "base_v74_e3_commit": BASE_E3,
        "drive_recovery_folder_id": "1E3xqqVslM4as32h7fFcIw_op8gqloWTj",
        "base_ai_py_sha256": hashlib.sha256(base_ai).hexdigest(),
        "current_ai_py_sha256_after_optional_node_cap": sha_file(root / "src/ai.py"),
        "model_manifest_sha256": sha_file(art / "config/model_manifest.json"),
        "opening_schedule_source": "research/g_v7_1/config/opening_schedule.json",
        "opening_schedule_sha256": opening_sha,
        "opening_groups": OPENING_GROUPS, "games_per_pair": GAMES_PER_CONDITION,
        "seed": SEED, "board_size": BOARD_SIZE, "n_in_row": N_IN_ROW,
        "model_simulations": SIMULATIONS, "c_puct": CPUCT, "root_noise": False,
        "time_search": {"algorithm": "unchanged src.ai C Alpha-Beta", "max_depth": 69,
                        "candidate_radius": 2, "budgets_seconds": [0.05, 0.2],
                        "timeout_returns_last_complete_depth": True},
        "node_search": {"algorithm": "same src.ai C Alpha-Beta", "node_budgets": list(NODE_BUDGETS),
                        "node_definition": "one recursive _minimax_value invocation; cumulative across iterative-deepening passes; root candidates excluded",
                        "max_depth": 69, "candidate_radius": 2,
                        "safety_timeout_seconds": SAFETY_SECONDS,
                        "safety_timeout_invalidates_sample": True,
                        "result_on_budget": "return last fully completed iterative-deepening layer"},
        "t1_games": 400, "t3_positions": CALIBRATION_POSITIONS, "t4_games": 400,
        "training": False, "weights_modified": False,
        "v73_artifacts_available": False,
    }
    registration["config_sha256"] = canonical_sha(registration)
    path = art / "config/registration.json"
    if path.exists():
        current = json.loads(path.read_text(encoding="utf-8"))
        if current.get("config_sha256") != registration["config_sha256"]:
            raise ValueError("V7.5 registration already exists and differs; refusing to rewrite")
    else:
        atomic_json(path, registration)
    _write_case_schedule(root)
    return {"registration": registration, "models": model_rows,
            "opening_groups": len(schedule["opening_groups"]), "opening_schedule_sha256": opening_sha}


def _write_case_schedule(root: Path) -> None:
    art = artifact_path(root)
    schedule = json.loads((art / "config/opening_schedule.json").read_text(encoding="utf-8"))
    cases = []
    for phase, opponents in (("time", OPPONENTS_TIME),):
        for spec in MODEL_SPECS:
            for opponent in opponents:
                for index in range(OPENING_GROUPS):
                    for color in ("B", "W"):
                        cases.append({"phase": phase, "model_id": spec["model_id"],
                                      "opponent": opponent, "opening_index": index,
                                      "candidate_color": color})
    random.Random(SEED).shuffle(cases)
    for index, row in enumerate(cases):
        row["case_index"] = index
        opening = schedule["opening_groups"][row["opening_index"]]
        row["opening_group_id"] = opening.get("opening_group_id", f"v7.1-{row['opening_index']:02d}")
        row["opening_seed"] = int(opening.get("seed", SEED + row["opening_index"]))
        row["seed"] = int(SEED + row["opening_index"] * 10_000 + (0 if row["candidate_color"] == "B" else 1))
        row["game_id"] = _game_id(row)
    path = art / "config/t1_case_schedule.json"
    payload = {
        "experiment_id": EXPERIMENT_ID, "phase": "T1-time-limits", "cases": cases,
        "case_count": len(cases), "schedule_sha256": canonical_sha(cases),
    }
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != payload:
            raise ValueError("T1 schedule already exists with different cases")
    else:
        atomic_json(path, payload)


def _game_id(case: dict[str, Any]) -> str:
    if case["phase"] == "time":
        opponent = case["opponent"].replace("@", "")
        return f"{case['model_id']}_{opponent}_opening_{int(case['opening_index']):02d}_{case['candidate_color']}"
    return f"{case['model_id']}_{case['opponent']}_opening_{int(case['opening_index']):02d}_{case['candidate_color']}"


def _load_model(root: Path, spec: dict[str, Any], cache: dict[str, E3PolicyValueNet]) -> E3PolicyValueNet:
    if spec["model_id"] in cache:
        return cache[spec["model_id"]]
    _configure_torch()
    path = root / spec["path"]
    if sha_file(path) != spec["sha256"]:
        raise ValueError(f"frozen model changed after registration: {spec['model_id']}")
    data = torch.load(path, map_location="cpu", weights_only=False)
    model = E3PolicyValueNet(BOARD_SIZE, str(spec["architecture"]), seed=SEED)
    model.load_policy_param(data["model_state"])
    model.network.eval()
    cache[spec["model_id"]] = model
    return model


def _player_color(board) -> str:
    return "B" if int(board.current_player) == 1 else "W"


def _project_board(board) -> GomokuBoard:
    result = GomokuBoard(BOARD_SIZE)
    for move, player in board.states.items():
        result.place_stone("B" if int(player) == 1 else "W", divmod(int(move), BOARD_SIZE))
    return result


def _opponent_config(opponent: str, *, node_budget: int | None = None) -> dict[str, Any]:
    if node_budget is not None:
        return {"algorithm": "Alpha-Beta", "node_limit": node_budget,
                "node_definition": "recursive _minimax_value calls; cumulative per move",
                "max_depth": 69, "candidate_radius": 2,
                "safety_timeout_seconds": SAFETY_SECONDS}
    budget = 0.05 if opponent == "C@50ms" else 0.2
    return {"algorithm": "Alpha-Beta", "time_limit_seconds": budget,
            "max_depth": 69, "candidate_radius": 2,
            "timeout_returns_last_complete_depth": True}


def _choose(model_agent: dict[str, Any] | None, board, color: str,
            opponent: str, seed: int, node_budget: int | None = None) -> tuple[tuple[int, int], dict[str, Any]]:
    started_cpu, started_wall = time.process_time(), time.perf_counter()
    if model_agent is not None:
        move, _ = model_agent["player"].get_action(board, temp=1e-3, return_prob=1)
        stats = dict(model_agent["player"].last_search_stats)
        return divmod(int(move), BOARD_SIZE), {
            "algorithm": "AlphaZero-PUCT", "configured_simulations": SIMULATIONS,
            "c_puct": CPUCT, "root_noise": False,
            "root_action_visits": int(stats.get("root_visits", 0)),
            "search_depth": int(stats.get("tree_depth", 0)),
            "search_nodes": int(stats.get("tree_nodes", 0)),
            "root_candidates": int(stats.get("root_children", 0)),
            "timed_out": False, "cpu_seconds": time.process_time() - started_cpu,
            "elapsed_seconds": time.perf_counter() - started_wall,
        }
    project = _project_board(board)
    if node_budget is not None:
        config = SearchConfig(max_depth=69, candidate_radius=2,
                              time_limit_seconds=SAFETY_SECONDS, node_limit=node_budget)
    else:
        config = SearchConfig(max_depth=69, candidate_radius=2,
                              time_limit_seconds=0.05 if opponent == "C@50ms" else 0.2)
    result = choose_move(project, color, "C", config, seed)
    return result.move, {
        "algorithm": "Alpha-Beta", "configured_time_limit_seconds": config.time_limit_seconds if node_budget is None else None,
        "configured_node_limit": node_budget, "max_depth": config.max_depth,
        "candidate_radius": config.candidate_radius,
        "search_depth": int(result.completed_depth), "search_nodes": int(result.nodes),
        "cutoffs": int(result.cutoffs), "node_budget_exhausted": bool(result.node_budget_exhausted),
        "timed_out": bool(result.timed_out), "root_value": int(result.root_value),
        "cpu_seconds": time.process_time() - started_cpu,
        "elapsed_seconds": time.perf_counter() - started_wall,
    }


def play_match(root: Path, spec: dict[str, Any], opponent: str,
               opening: dict[str, Any], opening_index: int, candidate_color: str,
               seed: int, *, node_budget: int | None = None) -> dict[str, Any]:
    model = _load_model(root, spec, _MODEL_CACHE)
    model_player = instrumented_player(model.policy_value_fn, c_puct=CPUCT,
                                       n_playout=SIMULATIONS, is_selfplay=False)
    candidate_agent = {"player": model_player}
    board = make_board(BOARD_SIZE, N_IN_ROW, 0)
    rule = GomokuBoard(BOARD_SIZE)
    opening_moves = list(opening["moves"])
    current = "B"
    moves: list[dict[str, Any]] = []
    for item in opening_moves:
        color, row, col = str(item["player"]), int(item["row"]), int(item["col"])
        if color != current or rule.get((row, col)) is not None:
            raise ValueError("V7.1 opening is illegal")
        board.do_move(row * BOARD_SIZE + col)
        rule.place_stone(color, (row, col))
        if rule.check_victory((row, col), color):
            raise ValueError("V7.1 opening unexpectedly ends in a win")
        moves.append({"player": color, "row": row, "col": col,
                      "opening": True, "actor": "opening"})
        current = "W" if current == "B" else "B"
    if current != "B":
        raise ValueError("registered opening must contain an even number of plies")
    np.random.seed(seed & 0xFFFFFFFF)
    started_cpu, started_wall = time.process_time(), time.perf_counter()
    candidate_cpu = opponent_cpu = 0.0
    winner: str | None = None
    termination: str | None = None
    node_timeout = False
    while True:
        color = _player_color(board)
        is_candidate = color == candidate_color
        agent = candidate_agent if is_candidate else None
        move_seed = int(seed + len(moves) * 31)
        coord, stats = _choose(agent, board, color, opponent, move_seed, node_budget)
        row, col = map(int, coord)
        if row < 0 or row >= BOARD_SIZE or col < 0 or col >= BOARD_SIZE or rule.get((row, col)) is not None:
            raise ValueError("AI produced an illegal move")
        board.do_move(row * BOARD_SIZE + col)
        rule.place_stone(color, (row, col))
        stats.update({"actor": spec["model_id"] if is_candidate else "C",
                      "player": color, "row": row, "col": col,
                      "opening": False})
        moves.append(stats)
        if is_candidate:
            candidate_cpu += float(stats["cpu_seconds"])
        else:
            opponent_cpu += float(stats["cpu_seconds"])
            if node_budget is not None:
                node_timeout = node_timeout or bool(stats.get("timed_out"))
        if rule.check_victory((row, col), color):
            winner, termination = color, "five_in_row"
            break
        if board.game_end()[0]:
            termination = "draw"
            break
    points = 0.5 if winner is None else (1.0 if winner == candidate_color else 0.0)
    model_id = str(spec["model_id"])
    if node_budget is None:
        game_id = f"{model_id}_{opponent.replace('@','')}_opening_{opening_index:02d}_{candidate_color}"
        phase = "time"
    else:
        game_id = f"{model_id}_N{node_budget}_opening_{opening_index:02d}_{candidate_color}"
        phase = "fixed"
    return {
        "experiment_id": EXPERIMENT_ID, "format_version": 1,
        "board_size": BOARD_SIZE, "n_in_row": N_IN_ROW,
        "phase": phase, "game_id": game_id, "model_id": model_id,
        "model_label": spec["label"], "candidate": model_id,
        "candidate_games": int(spec["games"]), "candidate_model_sha256": spec["sha256"],
        "candidate_architecture": spec["architecture"],
        "opponent": opponent if node_budget is None else f"C-N{node_budget}",
        "candidate_color": candidate_color,
        "opening_group_id": opening.get("opening_group_id", f"v7.1-{opening_index:02d}"),
        "opening_index": opening_index,
        "opening_seed": int(opening.get("seed", SEED + opening_index)),
        "seed": int(seed), "opening": opening_moves,
        "candidate_config": {"engine": "AlphaZero reference PUCT", "simulations": SIMULATIONS,
                             "c_puct": CPUCT, "root_noise": False, "temperature": 0.001},
        "opponent_config": _opponent_config(opponent, node_budget=node_budget),
        "moves": moves, "move_count": len(moves), "winner_color": winner,
        "termination": termination, "points": points,
        "candidate_cpu_seconds": candidate_cpu, "opponent_cpu_seconds": opponent_cpu,
        "total_cpu_seconds": time.process_time() - started_cpu,
        "total_wall_seconds": time.perf_counter() - started_wall,
        "has_fixed_node_timeout": node_timeout,
        "valid_for_score": not (phase == "fixed" and node_timeout),
        "completed": True,
    }


_MODEL_CACHE: dict[str, E3PolicyValueNet] = {}


def build_match_cases(root: str | Path, phase: str) -> list[dict[str, Any]]:
    root = Path(root).resolve()
    art = artifact_path(root)
    schedule = json.loads((art / "config/opening_schedule.json").read_text(encoding="utf-8"))
    if phase == "time":
        cases = [case for case in json.loads((art / "config/t1_case_schedule.json").read_text(encoding="utf-8"))["cases"]]
    elif phase == "fixed":
        selected = json.loads((art / "results/calibration/selection.json").read_text(encoding="utf-8"))
        budgets = [int(selected["low_node_budget"]), int(selected["high_node_budget"])]
        schedule_path = art / "config/t4_case_schedule.json"
        if schedule_path.exists():
            frozen = json.loads(schedule_path.read_text(encoding="utf-8"))
            if frozen["node_budgets"] != budgets:
                raise ValueError("T4 node budgets differ from frozen schedule")
            cases = frozen["cases"]
        else:
            cases = []
            for node_budget in budgets:
                for spec in MODEL_SPECS:
                    for index in range(OPENING_GROUPS):
                        for color in ("B", "W"):
                            case = {"phase": "fixed", "model_id": spec["model_id"],
                                    "opponent": f"C-N{node_budget}", "node_budget": node_budget,
                                    "opening_index": index, "candidate_color": color,
                                    "opening_group_id": schedule["opening_groups"][index].get("opening_group_id", f"v7.1-{index:02d}"),
                                    "opening_seed": int(schedule["opening_groups"][index].get("seed", SEED + index)),
                                    "seed": int(SEED + index * 10_000 + (0 if color == "B" else 1))}
                            case["game_id"] = f"{case['model_id']}_N{node_budget}_opening_{index:02d}_{color}"
                            cases.append(case)
            random.Random(SEED + 4).shuffle(cases)
            for index, row in enumerate(cases):
                row["case_index"] = index
            atomic_json(schedule_path, {"experiment_id": EXPERIMENT_ID, "phase": "T4-fixed-node",
                                        "node_budgets": budgets, "cases": cases,
                                        "case_count": len(cases), "schedule_sha256": canonical_sha(cases)})
    else:
        raise ValueError("phase must be time or fixed")
    return cases


def run_matches(root: str | Path = ROOT, *, phase: str, max_new_games: int = 40) -> dict[str, Any]:
    root = Path(root).resolve()
    torch_settings = _configure_torch()
    art = artifact_path(root)
    cases = build_match_cases(root, phase)
    # Check every existing scheduled record before it can be skipped on resume.
    audit_matches(root, phase=phase)
    game_dir = art / "results/games"
    done: set[str] = set()
    for path in game_dir.glob("*.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if record.get("phase") == phase and record.get("completed") is True and record.get("game_id") == path.stem:
            if record.get("valid_for_score", True):
                done.add(path.stem)
    pending = [case for case in cases if case["game_id"] not in done]
    batch = pending[:max_new_games]
    opening_schedule = json.loads((art / "config/opening_schedule.json").read_text(encoding="utf-8"))
    for case in batch:
        spec = next(row for row in MODEL_SPECS if row["model_id"] == case["model_id"])
        opening = opening_schedule["opening_groups"][int(case["opening_index"])]
        result = play_match(root, spec, case["opponent"], opening,
                            int(case["opening_index"]), str(case["candidate_color"]),
                            int(case["seed"]), node_budget=case.get("node_budget"))
        path = game_dir / f"{case['game_id']}.json"
        if path.is_file():
            prior = json.loads(path.read_text(encoding="utf-8"))
            if prior.get("valid_for_score") is False:
                invalid_dir = art / "results/invalid"
                invalid_dir.mkdir(parents=True, exist_ok=True)
                archived = invalid_dir / f"{case['game_id']}.attempt-{int(time.time())}.json"
                shutil.copyfile(path, archived)
        atomic_json(path, result)
        if result.get("valid_for_score", True):
            done.add(str(case["game_id"]))
        progress = {"experiment_id": EXPERIMENT_ID, "phase": phase,
                    "completed_games": len(done), "planned_games": len(cases),
                    "last_game_id": case["game_id"], "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                    "unique_game_ids": len(done), "torch_settings": torch_settings,
                    "cpu_quota": Path("/sys/fs/cgroup/cpu.max").read_text().strip() if Path("/sys/fs/cgroup/cpu.max").exists() else None}
        atomic_json(art / f"results/{phase}_progress.json", progress)
    progress_path = art / f"results/{phase}_progress.json"
    if not batch and not progress_path.exists():
        atomic_json(progress_path, {"experiment_id": EXPERIMENT_ID, "phase": phase,
                                    "completed_games": len(done), "planned_games": len(cases),
                                    "unique_game_ids": len(done), "completed": len(done) == len(cases)})
    return {"phase": phase, "completed_games": len(done), "planned_games": len(cases),
            "new_games_this_run": len(batch), "remaining": max(0, len(cases) - len(done)),
            "latest_game_id": batch[-1]["game_id"] if batch else None}


def replay_game(record: dict[str, Any]) -> dict[str, Any]:
    if int(record.get("board_size", -1)) != BOARD_SIZE or int(record.get("n_in_row", -1)) != N_IN_ROW:
        raise ValueError("game rule metadata mismatch")
    if record.get("candidate_color") not in ("B", "W"):
        raise ValueError("invalid candidate color")
    board = GomokuBoard(BOARD_SIZE)
    expected_color = "B"
    winner = None
    replayed = 0
    for index, move in enumerate(record.get("moves", [])):
        color = str(move["player"])
        coord = (int(move["row"]), int(move["col"]))
        if color != expected_color or board.get(coord) is not None:
            raise ValueError(f"illegal/alternating move failure in {record.get('game_id')} at ply {index}")
        board.place_stone(color, coord)
        replayed += 1
        if board.check_victory(coord, color):
            winner = color
            if index != len(record["moves"]) - 1:
                raise ValueError("moves continue after a terminal win")
        expected_color = "W" if color == "B" else "B"
    if record.get("termination") == "five_in_row" and (winner is None or record.get("winner_color") != winner):
        raise ValueError("winner does not match replayed five-in-row")
    if record.get("termination") == "draw" and (winner is not None or not board.is_full()):
        raise ValueError("reported draw is not a full-board draw")
    if record.get("termination") not in ("five_in_row", "draw"):
        raise ValueError("game has no accepted terminal condition")
    if record.get("move_count") != len(record.get("moves", [])):
        raise ValueError("move_count does not match complete record")
    expected_points = 0.5 if winner is None else (1.0 if winner == record["candidate_color"] else 0.0)
    if abs(float(record.get("points", -1)) - expected_points) > 1e-9:
        raise ValueError("candidate points disagree with replay result")
    return {"game_id": record["game_id"], "replayed_plies": replayed,
            "winner_color": winner, "points": expected_points,
            "has_fixed_node_timeout": bool(record.get("has_fixed_node_timeout", False))}


def audit_matches(root: str | Path = ROOT, *, phase: str) -> dict[str, Any]:
    root = Path(root).resolve()
    art = artifact_path(root)
    cases = build_match_cases(root, phase)
    game_dir = art / "results/games"
    ids: set[str] = set()
    rows = []
    missing = []
    paired: dict[tuple[str, str, int], set[str]] = {}
    for case in cases:
        game_id = str(case["game_id"])
        if game_id in ids:
            raise ValueError(f"duplicate scheduled game ID: {game_id}")
        ids.add(game_id)
        path = game_dir / f"{game_id}.json"
        if not path.is_file():
            missing.append(game_id)
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("phase") != phase or record.get("game_id") != game_id or not record.get("completed"):
            raise ValueError(f"incomplete or mismatched result: {game_id}")
        if record["candidate_model_sha256"] != next(m["sha256"] for m in MODEL_SPECS if m["model_id"] == case["model_id"]):
            raise ValueError(f"wrong model hash in match: {game_id}")
        if record["opening_group_id"] != case["opening_group_id"] or record["seed"] != case["seed"]:
            raise ValueError(f"opening or seed mismatch: {game_id}")
        if record.get("candidate_color") != case["candidate_color"]:
            raise ValueError(f"candidate color mismatch: {game_id}")
        candidate_config = record.get("candidate_config", {})
        if (candidate_config.get("simulations") != SIMULATIONS or
                candidate_config.get("c_puct") != CPUCT or candidate_config.get("root_noise") is not False):
            raise ValueError(f"candidate search protocol mismatch: {game_id}")
        if record.get("board_size") != BOARD_SIZE or record.get("n_in_row") != N_IN_ROW:
            raise ValueError(f"rule metadata mismatch: {game_id}")
        opening_schedule = json.loads((art / "config/opening_schedule.json").read_text(encoding="utf-8"))
        expected_opening = opening_schedule["opening_groups"][int(case["opening_index"])]["moves"]
        if record.get("opening") != expected_opening:
            raise ValueError(f"opening move sequence mismatch: {game_id}")
        actual_opening = [{k: move[k] for k in ("player", "row", "col")}
                          for move in record["moves"][:len(expected_opening)]]
        if actual_opening != expected_opening:
            raise ValueError(f"replayed opening differs from registered opening: {game_id}")
        paired.setdefault((case["model_id"], str(case["opponent"]), int(case["opening_index"])), set()).add(str(case["candidate_color"]))
        for move in record["moves"]:
            if move.get("algorithm") == "AlphaZero-PUCT":
                if (move.get("configured_simulations") != SIMULATIONS or
                        move.get("c_puct") != CPUCT or move.get("root_noise") is not False or
                        move.get("root_action_visits") != SIMULATIONS - 1):
                    raise ValueError(f"candidate move search mismatch: {game_id}")
            if move.get("algorithm") == "Alpha-Beta":
                if phase == "time":
                    budget = 0.05 if case["opponent"] == "C@50ms" else 0.2
                    if move.get("configured_time_limit_seconds") != budget or move.get("max_depth") != 69 or move.get("candidate_radius") != 2:
                        raise ValueError(f"time C protocol mismatch: {game_id}")
                else:
                    if move.get("configured_node_limit") != case["node_budget"] or move.get("max_depth") != 69 or move.get("candidate_radius") != 2:
                        raise ValueError(f"node C protocol mismatch: {game_id}")
                    if move.get("search_nodes", 0) > case["node_budget"]:
                        raise ValueError(f"node budget exceeded: {game_id}")
        replay = replay_game(record)
        rows.append({**record, "replay": replay})
    if missing:
        return {"phase": phase, "complete": False, "audited_games": len(rows),
                "planned_games": len(cases), "missing_game_ids": missing}
    incomplete_pairs = [key for key, colors in paired.items() if colors != {"B", "W"}]
    if incomplete_pairs:
        raise ValueError(f"unpaired opening/color assignments: {incomplete_pairs[:5]}")
    bad_fixed = [row["game_id"] for row in rows if phase == "fixed" and row["has_fixed_node_timeout"]]
    result = {"experiment_id": EXPERIMENT_ID, "phase": phase, "complete": not bad_fixed,
              "planned_games": len(cases), "audited_games": len(rows),
              "unique_game_ids": len(ids), "all_replays_legal": True,
              "fixed_node_timeout_games": bad_fixed,
              "opening_groups": OPENING_GROUPS, "colors_paired": True,
              "completed_at_utc": datetime.now(timezone.utc).isoformat()}
    atomic_json(art / f"results/{phase}_audit.json", result)
    return result


def create_recovery_snapshot(root: str | Path = ROOT, *, label: str = "progress") -> dict[str, Any]:
    """Write and locally restore-test a compact cumulative V7.5 recovery ZIP."""
    root = Path(root).resolve()
    art = artifact_path(root)
    snapshot_dir = art / "recovery/snapshots"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    game_records = []
    for path in sorted((art / "results/games").glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if record.get("completed") is True and record.get("game_id") == path.stem:
            game_records.append(record)
    phase_counts = {phase: sum(r.get("phase") == phase and r.get("valid_for_score", True) for r in game_records)
                    for phase in ("time", "fixed")}
    stem = f"v7_5_{label}_t1-{phase_counts['time']:04d}_t4-{phase_counts['fixed']:04d}"
    target = snapshot_dir / f"{stem}.zip"
    temp = target.with_suffix(".zip.tmp")
    candidates = [p for p in art.rglob("*") if p.is_file()
                  and "recovery/snapshots" not in p.as_posix()]
    for rel in ("src/ai.py", "src/research/alphazero_g/v7_5_calibration.py",
                "src/research/alphazero_g/v7_5_positions.py",
                "src/research/alphazero_g/v7_5_analysis.py",
                "src/research/alphazero_g/v7_5_benchmark.py",
                "src/research/alphazero_g/v7_5_reserve.py", "tests/test_v7_5_node_budget.py",
                "tests/test_v7_5_benchmark.py"):
        path = root / rel
        if path.is_file():
            candidates.append(path)
    unique = {p.resolve() for p in candidates}
    files = sorted(unique)
    manifest = {"experiment_id": EXPERIMENT_ID, "label": label,
                "phase_counts": phase_counts, "files": {str(p.relative_to(root)): sha_file(p) for p in files},
                "frozen_models": {row["model_id"]: row["sha256"] for row in MODEL_SPECS},
                "created_at_utc": datetime.now(timezone.utc).isoformat()}
    manifest["manifest_sha256"] = canonical_sha(manifest)
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            archive.write(path, str(path.relative_to(root)))
        archive.writestr(f"{ARTIFACT}/recovery_snapshot_manifest.json",
                         json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    with temp.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temp, target)
    # Verify full ZIP integrity and restore all entries into a fresh empty dir.
    with zipfile.ZipFile(target) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"snapshot ZIP CRC failed at {bad}")
        restore_dir = snapshot_dir / f".restore_{stem}"
        if restore_dir.exists():
            shutil.rmtree(restore_dir)
        restore_dir.mkdir()
        archive.extractall(restore_dir)
    restored_manifest_path = restore_dir / f"{ARTIFACT}/recovery_snapshot_manifest.json"
    restored_manifest = json.loads(restored_manifest_path.read_text(encoding="utf-8"))
    for relative, digest in restored_manifest["files"].items():
        if sha_file(restore_dir / relative) != digest:
            raise ValueError(f"local empty-directory restore hash mismatch: {relative}")
    shutil.rmtree(restore_dir)
    atomic_json(target.with_suffix(".local.json"), {"phase_counts": phase_counts,
                                                     "manifest_sha256": manifest["manifest_sha256"],
                                                     "restored_files": len(files)})
    return {"path": str(target), "sha256": sha_file(target), "size_bytes": target.stat().st_size,
            "phase_counts": phase_counts, "restored_files": len(files),
            "empty_directory_restore": True, "manifest_sha256": manifest["manifest_sha256"]}


def record_drive_snapshot(root: str | Path = ROOT, *, filename: str, file_id: str,
                          url: str, expected_sha256: str, restored_sha256: str,
                          empty_restore_passed: bool) -> dict[str, Any]:
    """Record a Drive upload only after a local downloaded-copy check passed."""
    root = Path(root).resolve()
    art = artifact_path(root)
    path = art / "recovery/snapshots" / filename
    if not path.is_file() or sha_file(path) != expected_sha256 or restored_sha256 != expected_sha256:
        raise ValueError("Drive snapshot upload/readback checksum verification failed")
    if not empty_restore_passed:
        raise ValueError("Drive snapshot empty-directory restoration was not verified")
    manifest_path = art / "recovery/drive_backup_manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {
        "experiment_id": EXPERIMENT_ID, "folder_id": "1E3xqqVslM4as32h7fFcIw_op8gqloWTj", "snapshots": []}
    rows = [row for row in data["snapshots"] if row.get("file_id") != file_id]
    local = json.loads((art / "recovery/snapshots" / filename).with_suffix(".local.json").read_text(encoding="utf-8")) if (art / "recovery/snapshots" / filename).with_suffix(".local.json").exists() else {}
    rows.append({"filename": filename, "file_id": file_id, "url": url, "sha256": expected_sha256,
                 "size_bytes": path.stat().st_size, "verified_download_sha256": restored_sha256,
                 "empty_directory_restore": True, "phase_counts": local.get("phase_counts"),
                 "verified_at_utc": datetime.now(timezone.utc).isoformat()})
    data["snapshots"] = rows
    atomic_json(manifest_path, data)
    return {"recorded": True, "snapshots": len(rows), "file_id": file_id}


def forget_drive_snapshot(root: str | Path = ROOT, *, file_id: str) -> dict[str, Any]:
    """Remove a trashed V7.5 file from the local inventory after Drive confirms it."""
    path = artifact_path(root) / "recovery/drive_backup_manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    before = len(data["snapshots"])
    data["snapshots"] = [row for row in data["snapshots"] if row.get("file_id") != file_id]
    atomic_json(path, data)
    return {"removed": before - len(data["snapshots"]), "remaining": len(data["snapshots"])}


def _score(record: dict[str, Any]) -> float:
    return float(record["points"])


def _bootstrap_ci(pair_scores: list[float], seed: int) -> tuple[float, float]:
    array = np.asarray(pair_scores, dtype=float)
    if len(array) < 2:
        return float(array.mean()) if len(array) else 0.0, float(array.mean()) if len(array) else 0.0
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(array), size=(BOOTSTRAP_REPS, len(array)))
    means = array[indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summarize_matches(root: str | Path = ROOT, *, phase: str) -> list[dict[str, Any]]:
    root = Path(root).resolve()
    art = artifact_path(root)
    cases = build_match_cases(root, phase)
    records = []
    for case in cases:
        path = art / "results/games" / f"{case['game_id']}.json"
        if not path.exists():
            continue
        records.append(json.loads(path.read_text(encoding="utf-8")))
    keys = sorted({(r["model_id"], r["opponent"]) for r in records})
    summaries = []
    for model_id, opponent in keys:
        all_bucket = [r for r in records if r["model_id"] == model_id and r["opponent"] == opponent]
        bucket = [r for r in all_bucket if r.get("valid_for_score", True)]
        wins = sum(r["points"] == 1.0 for r in bucket)
        draws = sum(r["points"] == 0.5 for r in bucket)
        losses = sum(r["points"] == 0.0 for r in bucket)
        by_opening: dict[int, list[dict[str, Any]]] = {}
        for row in bucket:
            by_opening.setdefault(int(row["opening_index"]), []).append(row)
        pair_scores = [sum(_score(r) for r in by_opening[i]) / 2.0
                       for i in sorted(by_opening) if len(by_opening[i]) == 2]
        ci_low, ci_high = _bootstrap_ci(pair_scores, SEED + sum(ord(ch) for ch in model_id + opponent))
        black = [r["points"] for r in bucket if r["candidate_color"] == "B"]
        white = [r["points"] for r in bucket if r["candidate_color"] == "W"]
        opponent_moves = [m for r in bucket for m in r["moves"] if m.get("algorithm") == "Alpha-Beta"]
        # Earlier T1 raw records set this field for the ordinary clock deadline.
        # It is a fixed-node safety failure only in the fixed phase.
        fixed_invalid = sum(bool(r.get("has_fixed_node_timeout")) for r in all_bucket) if phase == "fixed" else 0
        summaries.append({
            "model_id": model_id, "opponent": opponent, "games": len(bucket),
            "wins": wins, "draws": draws, "losses": losses,
            "score_rate": sum(_score(r) for r in bucket) / max(1, len(bucket)),
            "score_ci95_low": ci_low, "score_ci95_high": ci_high,
            "black_score_rate": sum(black) / max(1, len(black)), "black_games": len(black),
            "white_score_rate": sum(white) / max(1, len(white)), "white_games": len(white),
            "paired_openings": len(pair_scores),
            "mean_candidate_cpu_seconds": float(np.mean([r["candidate_cpu_seconds"] for r in bucket])) if bucket else 0.0,
            "mean_opponent_cpu_seconds": float(np.mean([r["opponent_cpu_seconds"] for r in bucket])) if bucket else 0.0,
            "mean_game_wall_seconds": float(np.mean([r["total_wall_seconds"] for r in bucket])) if bucket else 0.0,
            "mean_C_depth": float(np.mean([m["search_depth"] for m in opponent_moves])) if opponent_moves else 0.0,
            "median_C_depth": float(np.median([m["search_depth"] for m in opponent_moves])) if opponent_moves else 0.0,
            "mean_C_nodes": float(np.mean([m["search_nodes"] for m in opponent_moves])) if opponent_moves else 0.0,
            "median_C_nodes": float(np.median([m["search_nodes"] for m in opponent_moves])) if opponent_moves else 0.0,
            "C_timeout_fraction": float(np.mean([m["timed_out"] for m in opponent_moves])) if opponent_moves else 0.0,
            "fixed_node_invalid_games": fixed_invalid,
            "invalid_attempts_excluded": len(all_bucket) - len(bucket),
        })
    path = art / "results" / f"{phase}_summaries.json"
    atomic_json(path, {"experiment_id": EXPERIMENT_ID, "phase": phase,
                       "summaries": summaries,
                       "computed_at_utc": datetime.now(timezone.utc).isoformat()})
    if summaries:
        csv_path = art / "results" / f"{phase}_summaries.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summaries[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(summaries)
    return summaries


def write_preflight(root: str | Path = ROOT) -> dict[str, Any]:
    root = Path(root).resolve()
    art = artifact_path(root)
    existing = art / "results/preflight.json"
    if existing.exists():
        # The recorded preflight is part of the original experimental evidence.
        return json.loads(existing.read_text(encoding="utf-8"))
    torch_settings = _configure_torch()
    registration = json.loads((art / "config/registration.json").read_text(encoding="utf-8"))
    preflight = {"experiment_id": EXPERIMENT_ID, "started_at_utc": datetime.now(timezone.utc).isoformat(),
                 "cpu_logical": os.cpu_count(), "memory_available_bytes": None,
                 "disk_available_bytes": os.statvfs(root).f_bavail * os.statvfs(root).f_frsize,
                 "cpu_quota": None, "models_loaded": [], "actual_benchmarks": [],
                 "torch_settings": torch_settings, "evaluation_processes": 1,
                 "historical_reference": {"v7_4_e3_eval_cpu_hours_960_games": 6.22,
                                           "projected_puct_games_800_cpu_hours": 5.2}}
    try:
        preflight["memory_available_bytes"] = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) * 1024
    except Exception:
        pass
    try:
        preflight["cpu_quota"] = Path("/sys/fs/cgroup/cpu.max").read_text().strip()
    except Exception:
        pass
    # Load every frozen checkpoint and time one controlled PUCT-32 move.
    schedule = json.loads((art / "config/opening_schedule.json").read_text(encoding="utf-8"))
    opening = schedule["opening_groups"][0]
    for spec in MODEL_SPECS:
        model = _load_model(root, spec, _MODEL_CACHE)
        board = make_board(BOARD_SIZE, N_IN_ROW, 0)
        for item in opening["moves"]:
            board.do_move(int(item["row"]) * BOARD_SIZE + int(item["col"]))
        player = instrumented_player(model.policy_value_fn, c_puct=CPUCT,
                                     n_playout=32, is_selfplay=False)
        started_cpu, started_wall = time.process_time(), time.perf_counter()
        player.get_action(board, temp=1e-3, return_prob=1)
        preflight["models_loaded"].append(spec["model_id"])
        preflight["actual_benchmarks"].append({"model_id": spec["model_id"], "mode": "PUCT-32",
                                               "cpu_seconds": time.process_time() - started_cpu,
                                               "wall_seconds": time.perf_counter() - started_wall})
    # Representative C time and fixed-node calls on the same legal historical state.
    position = GomokuBoard(BOARD_SIZE)
    for item in opening["moves"]:
        position.place_stone(str(item["player"]), (int(item["row"]), int(item["col"])))
    for name, config in (("C50", SearchConfig(max_depth=69, candidate_radius=2, time_limit_seconds=.05)),
                         ("C200", SearchConfig(max_depth=69, candidate_radius=2, time_limit_seconds=.2)),
                         *((f"C-N{budget}", SearchConfig(max_depth=69, candidate_radius=2,
                                                         time_limit_seconds=SAFETY_SECONDS,
                                                         node_limit=budget)) for budget in NODE_BUDGETS)):
        started_cpu, started_wall = time.process_time(), time.perf_counter()
        result = choose_move(position, "B", "C", config, SEED)
        preflight["actual_benchmarks"].append({"model_id": name, "move": list(result.move),
                                               "nodes": result.nodes, "depth": result.completed_depth,
                                               "timed_out": result.timed_out,
                                               "cpu_seconds": time.process_time() - started_cpu,
                                               "wall_seconds": time.perf_counter() - started_wall})
    # 800-game estimate is based on V7.4 E3's observed 960-game cost and measured C node jobs.
    e3_seconds = 6.22 * 3600
    puct_share = 0.72
    t1_est = e3_seconds * (400 / 960) * puct_share + 400 * 18 * .125
    fixed_eval_seconds = sum(row["cpu_seconds"] for row in preflight["actual_benchmarks"] if str(row["model_id"]).startswith("C-N"))
    t3_est = fixed_eval_seconds * CALIBRATION_POSITIONS * 4 / 4.0 + 200 * 2 * .125
    t4_est = e3_seconds * (400 / 960) * puct_share + 400 * 18 * .25
    estimates = {"optimistic_cpu_hours": (t1_est + t3_est + t4_est) / 3600 * .8,
                 "central_cpu_hours": (t1_est + t3_est + t4_est) / 3600,
                 "conservative_cpu_hours": (t1_est + t3_est + t4_est) / 3600 * 1.8,
                 "budget_limit_cpu_hours": 15.0}
    preflight["estimate"] = estimates
    preflight["cpu_seconds_estimate_components"] = {"t1": t1_est, "t3": t3_est, "t4": t4_est,
                                                    "t3_fixed_node_measured_per_position_bundle": fixed_eval_seconds}
    preflight["configuration_sha256"] = registration["config_sha256"]
    preflight["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    atomic_json(art / "results/preflight.json", preflight)
    return preflight


def write_charts(root: str | Path = ROOT) -> list[str]:
    root = Path(root).resolve()
    matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    art = artifact_path(root)
    chart_dir = art / "charts"
    chart_dir.mkdir(parents=True, exist_ok=True)
    t1_doc = json.loads((art / "results/time_summaries.json").read_text(encoding="utf-8"))
    t4_doc = json.loads((art / "results/fixed_summaries.json").read_text(encoding="utf-8"))
    t3 = json.loads((art / "results/calibration/summary.json").read_text(encoding="utf-8"))
    t1 = {(row["model_id"], row["opponent"]): row for row in t1_doc["summaries"]}
    t4 = {(row["model_id"], row["opponent"]): row for row in t4_doc["summaries"]}
    labels = [row["model_id"] for row in MODEL_SPECS]
    names = [row["label"] for row in MODEL_SPECS]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(12, 6))
    series = [("历史 C@50ms", [row["history_C50"] for row in MODEL_SPECS], "#8da0cb"),
              ("本轮 C@50ms", [t1.get((m, "C@50ms"), {}).get("score_rate", np.nan) for m in labels], "#1b9e77"),
              ("历史 C@200ms", [row["history_C200"] for row in MODEL_SPECS], "#fc8d62"),
              ("本轮 C@200ms", [t1.get((m, "C@200ms"), {}).get("score_rate", np.nan) for m in labels], "#d95f02")]
    width = .19
    for i, (name, values, color) in enumerate(series):
        ax.bar(x + (i - 1.5) * width, values, width, label=name, color=color)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("得分率")
    ax.set_title("五模型历史与统一环境限时评测")
    ax.legend(ncol=2)
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(chart_dir / "history_vs_timed.png", dpi=160)
    plt.close(fig)

    historical = [("V7.1", 1.47, 300), ("V7.2", 1.91, 356),
                  ("V7.3", 1.87, 361), ("V7.4 E3 CNN G5K", 1.04, 251)]
    current = t1
    time_rows = [
        ("V7.5 C50", float(np.mean([current.get((m, "C@50ms"), {}).get("mean_C_depth", np.nan) for m in labels])),
         float(np.mean([current.get((m, "C@50ms"), {}).get("mean_C_nodes", np.nan) for m in labels]))),
        ("V7.5 C200", float(np.mean([current.get((m, "C@200ms"), {}).get("mean_C_depth", np.nan) for m in labels])),
         float(np.mean([current.get((m, "C@200ms"), {}).get("mean_C_nodes", np.nan) for m in labels]))),
    ]
    all_engine = historical + time_rows
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ix = np.arange(len(all_engine))
    axes[0].bar(ix, [r[1] for r in all_engine], color=["#7570b3"] * 4 + ["#1b9e77", "#d95f02"])
    axes[0].set_xticks(ix, [r[0] for r in all_engine], rotation=28, ha="right")
    axes[0].set_ylabel("平均完成深度")
    axes[0].set_title("不同评测环境的 C 搜索深度")
    axes[1].bar(ix, [r[2] for r in all_engine], color=["#7570b3"] * 4 + ["#1b9e77", "#d95f02"])
    axes[1].set_xticks(ix, [r[0] for r in all_engine], rotation=28, ha="right")
    axes[1].set_ylabel("平均节点数")
    axes[1].set_title("计时搜索节点吞吐量")
    for axis in axes:
        axis.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(chart_dir / "search_depth_nodes.png", dpi=160)
    plt.close(fig)

    variants = t3["variant_summary"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot([r["mean_nodes"] for r in variants], [r["mean_depth"] for r in variants], "o-")
    for row in variants:
        axes[0].annotate(row["variant"], (row["mean_nodes"], row["mean_depth"]), xytext=(4, 5), textcoords="offset points")
    axes[0].set_xlabel("平均递归节点数")
    axes[0].set_ylabel("平均完成深度")
    axes[0].set_title("节点预算与搜索深度")
    axes[1].plot([r["mean_nodes"] for r in variants], [r["mean_cpu_seconds"] for r in variants], "o-", color="#d95f02")
    for row in variants:
        axes[1].annotate(row["variant"], (row["mean_nodes"], row["mean_cpu_seconds"]), xytext=(4, 5), textcoords="offset points")
    axes[1].set_xlabel("平均递归节点数")
    axes[1].set_ylabel("平均 CPU 秒/局面")
    axes[1].set_title("节点预算计算成本")
    for axis in axes:
        axis.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(chart_dir / "fixed_node_budget_profile.png", dpi=160)
    plt.close(fig)

    selected = t3["selection"]
    budgets = [selected["low_node_budget"], selected["high_node_budget"]]
    fig, ax = plt.subplots(figsize=(10, 6))
    width = .36
    for i, budget in enumerate(budgets):
        values = [t4.get((model, f"C-N{budget}"), {}).get("score_rate", np.nan) for model in labels]
        ax.bar(x + (i - .5) * width, values, width, label=f"C-N{budget}")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("得分率")
    ax.set_title("五模型在固定节点预算下的成绩")
    ax.legend()
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(chart_dir / "fixed_node_scores.png", dpi=160)
    plt.close(fig)

    time_mean = [np.mean([t1.get((model, opponent), {}).get("score_rate", np.nan)
                          for opponent in OPPONENTS_TIME]) for model in labels]
    fixed_mean = [np.mean([t4.get((model, f"C-N{budget}"), {}).get("score_rate", np.nan)
                           for budget in budgets]) for model in labels]
    fig, ax = plt.subplots(figsize=(10, 6))
    width = .36
    ax.bar(x - width / 2, time_mean, width, label="C@50/200ms 等权均值", color="#1b9e77")
    ax.bar(x + width / 2, fixed_mean, width, label="低/高固定节点等权均值", color="#7570b3")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("得分率")
    ax.set_title("计时赛与固定节点赛的描述性排序（预算不同，非绝对棋力）")
    ax.legend()
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(chart_dir / "timed_vs_fixed_rank.png", dpi=160)
    plt.close(fig)
    return [p.name for p in sorted(chart_dir.glob("*.png"))]


def write_report(root: str | Path = ROOT) -> str:
    root = Path(root).resolve()
    art = artifact_path(root)
    t1 = summarize_matches(root, phase="time")
    t4 = summarize_matches(root, phase="fixed")
    t3_path = art / "results/calibration/summary.json"
    t3 = json.loads(t3_path.read_text(encoding="utf-8")) if t3_path.exists() else {}
    manifest = json.loads((art / "config/model_manifest.json").read_text(encoding="utf-8"))
    pre = json.loads((art / "results/preflight.json").read_text(encoding="utf-8"))
    game_records = [json.loads(p.read_text(encoding="utf-8")) for p in (art / "results/games").glob("*.json")]
    game_records = [r for r in game_records if r.get("phase") in ("time", "fixed") and r.get("valid_for_score", True)]
    game_cpu = sum(float(r.get("total_cpu_seconds", 0)) for r in game_records)
    game_wall = sum(float(r.get("total_wall_seconds", 0)) for r in game_records)
    def calibration_cpu(folder: Path) -> float:
        return sum(sum(float(v.get("cpu_seconds", 0)) for v in json.loads(p.read_text(encoding="utf-8"))["variants"])
                   for p in folder.glob("*.json"))
    final_t3_cpu = calibration_cpu(art / "results/calibration/positions")
    pilot_t3_cpu = calibration_cpu(art / "results/calibration/pilot_two_source/positions")
    preflight_cpu = sum(float(row.get("cpu_seconds", 0)) for row in pre.get("actual_benchmarks", []))
    charts = write_charts(root) if t3 and (art / "results/fixed_summaries.json").exists() else []
    rows_by = {(r["model_id"], r["opponent"]): r for r in t1 + t4}
    lines = [
        "# WuziQ V7.5：统一棋力评测与 C 系列基准校准",
        "",
        f"- 分支：`{BRANCH}`；V7.1 基线 `{BASE_V71}`；V7.4 E3 基线 `{BASE_E3}`。",
        f"- 配置 SHA-256：`{json.loads((art / 'config/registration.json').read_text())['config_sha256']}`。",
        f"- 开局计划：V7.1 原始20组，SHA-256 `{json.loads((art / 'config/registration.json').read_text())['opening_schedule_sha256']}`。",
        "- 本轮只评测，模型权重冻结，没有新增训练。",
        "",
        "## 冻结模型",
        "",
        "|编号|模型|训练局数/状态|结构|SHA-256|来源|历史 C50/C200|",
        "|---|---|---:|---|---|---|---:|",
    ]
    for row in manifest["models"]:
        lines.append(f"|{row['model_id']}|{row['label']}|{row['games']:,}/{row['environment_states']:,}|{row['architecture']}|`{row['sha256']}`|{row['source']}|{row['history_C50']:.1%}/{row['history_C200']:.2%}|")
    lines += ["", "## 预检与资源估算", "",
              f"- 环境：{pre.get('cpu_logical')} CPU，内存可用 {pre.get('memory_available_bytes')} bytes，磁盘可用 {pre.get('disk_available_bytes')} bytes；cgroup CPU quota `{pre.get('cpu_quota')}`。",
              f"- 预计 CPU 小时：乐观 {pre['estimate']['optimistic_cpu_hours']:.2f}，中性 {pre['estimate']['central_cpu_hours']:.2f}，保守 {pre['estimate']['conservative_cpu_hours']:.2f}，硬预算15小时。",
              "- 成本模型结合V7.4 E3实测960局CPU耗时、各网络PUCT-32预检和C固定节点实际调用；完成后以实际消耗替换估算。",
              "", "## 五模型统一成绩总表", "",
              "|模型|历史C50|本轮C50|历史C200|本轮C200|固定节点低阶|固定节点高阶|参数量|",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    selection = t3.get("selection", {})
    for spec in MODEL_SPECS:
        t50 = rows_by.get((spec["model_id"], "C@50ms"), {})
        t200 = rows_by.get((spec["model_id"], "C@200ms"), {})
        low = rows_by.get((spec["model_id"], f"C-N{selection.get('low_node_budget','?')}"), {})
        high = rows_by.get((spec["model_id"], f"C-N{selection.get('high_node_budget','?')}"), {})
        lines.append(f"|{spec['model_id']} {spec['label']}|{spec['history_C50']:.1%}|{_format_summary_cell(t50)}|{spec['history_C200']:.2%}|{_format_summary_cell(t200)}|{_format_summary_cell(low)}|{_format_summary_cell(high)}|{next(x['parameter_count'] for x in manifest['models'] if x['model_id']==spec['model_id']):,}|")
    lines += [
              "", "## 搜索节点定义与复现性", "",
              "- 节点定义：每次进入递归 `_minimax_value` 计1节点；根候选集合生成不计节点，报告候选数；迭代加深各层重复访问累计计入每步预算。",
              "- 固定节点 C 使用同一Alpha-Beta、评估函数、候选半径2、排序和深度69。预算耗尽后仅采用最后完整迭代层；安全超时样本标记无效。",
              "- 同一局面和预算在不同 PyTorch 线程数、外部 CPU 负载下的单测比较走法、节点、完成深度；C 搜索本身不调用 Torch。固定预算按递归节点数而非墙钟时间截止，安全超时样本剔除，不当作有效结果。",
              "- 原始计时模式保留V7.4 E3基线中的Alpha-Beta、候选半径2、最大深度69与完整层回退；本轮改变的是执行环境，不是搜索算法。",
              "", "## 搜索环境差异", "",
              "|评测版本|C@50ms平均深度|C@50ms平均节点|数据来源|",
              "|---|---:|---:|---|"]
    historical_engine = [("V7.1", 1.47, 300, "用户提供的历史校准值"),
                         ("V7.2", 1.91, 356, "用户提供的历史校准值"),
                         ("V7.3", 1.87, 361, "用户提供的历史值；逐局材料未定位"),
                         ("V7.4 E3 CNN G5K", 1.04, 251, "用户提供的历史校准值")]
    for name, depth, nodes, source in historical_engine:
        lines.append(f"|{name}|{depth:.2f}|{nodes}|{source}|")
    for opponent, label in (("C@50ms", "本轮T1 C@50ms"), ("C@200ms", "本轮T1 C@200ms")):
        items = [r for r in t1 if r["opponent"] == opponent]
        depths = [r["mean_C_depth"] for r in items]
        nodes = [r["mean_C_nodes"] for r in items]
        lines.append(f"|{label}|{float(np.mean(depths)) if depths else 0:.2f}|{float(np.mean(nodes)) if nodes else 0:.1f}|五模型同环境均值|")
    lines += [
              "", "## T1：统一环境限时赛", "",
              "|模型|C@50ms W-D-L/得分率 (95%配对CI)|C@200ms W-D-L/得分率 (95%配对CI)|",
              "|---|---|---|"]
    for spec in MODEL_SPECS:
        a=rows_by.get((spec["model_id"],"C@50ms"),{})
        b=rows_by.get((spec["model_id"],"C@200ms"),{})
        def cell(x):
            if not x:return "未完成"
            return f"{x['wins']}-{x['draws']}-{x['losses']} / {x['score_rate']:.2%} [{x['score_ci95_low']:.2%},{x['score_ci95_high']:.2%}]"
        lines.append(f"|{spec['model_id']} {spec['label']}|{cell(a)}|{cell(b)}|")
    old_pairs = art / "results/historical_same_opening.json"
    if old_pairs.exists():
        lines += ["", "### 与历史相同模型、相同开局的观察差异", "",
                  "M1与V6.8、M2与V7.1的棋谱按开局及颜色配对，模型哈希和开局完全一致；随机种子及执行环境不同，差异不能单独归因于CPU速度。", "",
                  "|模型|对手|历史得分|本轮得分|本轮减历史（百分点）|配对95%区间（百分点）|",
                  "|---|---|---:|---:|---:|---:|"]
        for row in json.loads(old_pairs.read_text(encoding="utf-8"))["comparisons"]:
            lines.append(f"|{row['model_id']}|{row['opponent']}|{row['historical_score']:.2%}|{row['current_score']:.2%}|{row['current_minus_historical']*100:+.2f}|[{row['paired_ci95_low']*100:+.2f}, {row['paired_ci95_high']*100:+.2f}]|")
    t3_positions = json.loads((art / "config/t3_positions.json").read_text(encoding="utf-8")) if (art / "config/t3_positions.json").exists() else {}
    protocol = json.loads((art / "config/t3_protocol.json").read_text(encoding="utf-8")) if (art / "config/t3_protocol.json").exists() else {}
    drive_manifest_path = art / "recovery/drive_backup_manifest.json"
    drive_manifest = json.loads(drive_manifest_path.read_text(encoding="utf-8")) if drive_manifest_path.exists() else {"snapshots": []}
    lines += ["", "## T3：固定节点校准", "",
              f"- 预注册规则 SHA-256：`{protocol.get('protocol_sha256','未登记')}`；位置池 SHA-256：`{t3_positions.get('schedule_sha256','未生成')}`。",
              f"- 校准位置：{t3.get('positions',0)}；来源分层：`{json.dumps(t3_positions.get('sample_summary',{}),ensure_ascii=False)}`。",
              "- V7.1、V7.2 和 V7.4 的部分逐手搜索记录可与本次抽样局面匹配；匹配数量及同局面比较列于下表。V7.3逐局材料未定位，只引用用户提供的版本均值。",
              f"- 固定节点选择：低阶 N{selection.get('low_node_budget','?')} 对齐 C@50ms，高阶 N{selection.get('high_node_budget','?')} 对齐 C@200ms。选择同时使用完成深度与同局走法一致率，不按平均节点数直接认定等价。",
              "- 先进行的两来源试跑（V7.1/V7.4）保存在 `results/calibration/pilot_two_source/`，仅验证流程，不用于正式节点预算选择或T1/T4成绩。最终校准在发现V7.2 E1原始日志后改为三来源样本；选择规则在三来源校准开始前冻结。",
              "", "|搜索模式|局面数|均值节点|中位节点|均值深度|均值CPU秒|相对 C50 一致率|相对 C200 一致率|无效超时数|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in t3.get("variant_summary",[]):
        lines.append(f"|{row['variant']}|{row['valid_positions']}|{row['mean_nodes']:.1f}|{row['median_nodes']:.1f}|{row['mean_depth']:.2f}|{row['mean_cpu_seconds']:.3f}|{row.get('agreement_C50',0):.1%}|{row.get('agreement_C200',0):.1%}|{row['invalid_timeouts']}|")
    lines += ["", "### 相同历史局面上的逐局搜索对照", "",
              "|历史来源|时间档|匹配局面数|历史均深/节点|本轮同局面均深/节点|深度差|节点差|历史超时比例|",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in t3.get("historical_same_position_search", []):
        lines.append(f"|{row['version']}|{row['time_limit_seconds']*1000:.0f}ms|{row['matched_positions']}|{row['historical_mean_depth']:.2f}/{row['historical_mean_nodes']:.1f}|{row['current_same_state_mean_depth']:.2f}/{row['current_same_state_mean_nodes']:.1f}|{row['depth_difference']:+.2f}|{row['node_difference']:+.1f}|{row['historical_timeout_fraction']:.1%}|")
    if not any(row.get("version") == "V7.3" for row in t3.get("historical_same_position_search", [])):
        lines.append("|V7.3|原始逐局搜索记录不可用|0|—|—|—|—|")
    lines += ["", "## T4：固定节点评测", "",
              "|模型|固定节点低阶|固定节点高阶|", "|---|---|---|"]
    selection = t3.get("selection",{})
    for spec in MODEL_SPECS:
        low=rows_by.get((spec['model_id'],f"C-N{selection.get('low_node_budget','?')}"),{})
        high=rows_by.get((spec['model_id'],f"C-N{selection.get('high_node_budget','?')}"),{})
        lines.append(f"|{spec['model_id']}|{_format_summary_cell(low)}|{_format_summary_cell(high)}|")
    lines += ["", "## 逐条件黑白成绩与 C 搜索统计", "",
              "每个完整条件均为20组开局换色40局；区间以开局对为单位进行百分位 bootstrap。计时档截止比例是正常的迭代加深预算用尽比例，固定节点档才把安全超时排除。", "",
              "|模型|对手|胜/平/负|得分率及95%区间|执黑|执白|C均深/均节点|C截止比例|",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in t1 + t4:
        lines.append(f"|{row['model_id']}|{row['opponent']}|{row['wins']}/{row['draws']}/{row['losses']}|{row['score_rate']:.2%} [{row['score_ci95_low']:.2%}, {row['score_ci95_high']:.2%}]|{row['black_score_rate']:.2%}|{row['white_score_rate']:.2%}|{row['mean_C_depth']:.2f}/{row['mean_C_nodes']:.1f}|{row['C_timeout_fraction']:.1%}|")
    lines += ["", "### 所有模型合并后的C逐步搜索分布", "",
              "|对手|落子数|完成0层|完成1层|完成2层|完成3层及以上|节点中位数|平均CPU/墙钟秒|",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for opponent in ("C@50ms", "C@200ms", f"C-N{selection.get('low_node_budget','?')}", f"C-N{selection.get('high_node_budget','?')}"):
        moves = [m for r in game_records if r.get("opponent") == opponent for m in r["moves"] if m.get("algorithm") == "Alpha-Beta"]
        if not moves:
            continue
        depths = Counter(int(m["search_depth"]) for m in moves)
        n = len(moves)
        lines.append(f"|{opponent}|{n}|{depths[0]/n:.1%}|{depths[1]/n:.1%}|{depths[2]/n:.1%}|{sum(v for k,v in depths.items() if k>=3)/n:.1%}|{np.median([m['search_nodes'] for m in moves]):.0f}|{np.mean([m['cpu_seconds'] for m in moves]):.4f}/{np.mean([m['elapsed_seconds'] for m in moves]):.4f}|")
    lines += ["", "### 各对手下的观察排序", "", "每个排序只描述该条件的样本得分，不是稳定的综合棋力等级。", ""]
    for opponent in ("C@50ms", "C@200ms", f"C-N{selection.get('low_node_budget','?')}", f"C-N{selection.get('high_node_budget','?')}"):
        condition = [row for row in t1 + t4 if row["opponent"] == opponent]
        if len(condition) == len(MODEL_SPECS):
            ranked = sorted(condition, key=lambda row: (-row["score_rate"], row["model_id"]))
            lines.append(f"- {opponent}：" + "；".join(f"{row['model_id']} {row['score_rate']:.2%}" for row in ranked))
    timed_node_path = art / "results/time_vs_fixed_paired.json"
    if timed_node_path.exists():
        lines += ["", "### 固定节点与计时赛的同开局差异", "",
                  "下表为固定节点赛得分减计时赛得分，按相同开局及颜色配对。两种对手的搜索过程不同，这些差异不代表独立的训练收益。", "",
                  "|模型|比较|固定节点减计时（百分点）|配对95%区间（百分点）|",
                  "|---|---|---:|---:|"]
        for row in json.loads(timed_node_path.read_text(encoding="utf-8"))["comparisons"]:
            lines.append(f"|{row['model_id']}|{row['node_opponent']} − {row['timed_opponent']}|{100*row['node_minus_timed']:+.2f}|[{100*row['paired_ci95_low']:+.2f}, {100*row['paired_ci95_high']:+.2f}]|")
    comparisons_path = art / "results/paired_model_differences.json"
    if comparisons_path.exists():
        comparisons = json.loads(comparisons_path.read_text(encoding="utf-8"))["comparisons"]
        lines += ["", "## 与历史 CNN G30K 的同开局差异", "",
                  "差值为所列模型得分率减 M2，按相同开局的两色平均得分之差成对重采样；正值表示前者观察得分较高。这里只列重点对照，全部两两比较见 `results/paired_model_differences.csv`。区间未作多重比较校正，仅供探索。", "",
                  "|模型|对手|得分差（百分点）|配对95%区间（百分点）|", "|---|---|---:|---:|"]
        for model in ("M1", "M3", "M4", "M5"):
            for opponent in ("C@50ms", "C@200ms", f"C-N{selection.get('low_node_budget','?')}", f"C-N{selection.get('high_node_budget','?')}"):
                match = next((r for r in comparisons if r["opponent"] == opponent and {r["model_a"],r["model_b"]} == {model,"M2"}), None)
                if match:
                    sign = 1 if match["model_a"] == model else -1
                    d = sign * match["difference_a_minus_b"]
                    lo = match["paired_ci95_low"] if sign == 1 else -match["paired_ci95_high"]
                    hi = match["paired_ci95_high"] if sign == 1 else -match["paired_ci95_low"]
                    lines.append(f"|{model} − M2|{opponent}|{100*d:+.2f}|[{100*lo:+.2f}, {100*hi:+.2f}]|")
    lines += ["", "- 每条件的C节点分位数、完整深度频数、逐手平均CPU与墙钟时间以及模型搜索时间见 `results/search_profiles.csv`；原始逐步统计可由棋谱复算。", ""]
    lines += ["", "## 图表", ""]
    for chart in charts:
        lines.append(f"![{chart}](charts/{chart})")
    lines += [
              "", "## 结论和限制", "",
              "- 同环境C50下，历史CNN G30K（M2）得分63.75%，E3 CNN G3K、G5K及ResNet G5K分别为50.00%、55.00%及57.50%。E3此前65%–70%的C50表现没有在这套开局与环境下重现，不能据此确认E3模型更强；环境、开局和随机种子都可能影响跨实验差异。",
              "- 固定N300下M4得分28.75%、M2为27.50%，M4减M2的配对差为+1.25个百分点，95%区间为[-17.50, +20.00]；这不足以区分两者。M5减M4的N300差为-2.50个百分点，区间[-22.50, +16.25]，也不能据此确认ResNet优势。每个结构只有一个训练实例，这些结果不代表整个网络架构。",
              "- 本轮观察排序随条件改变：C50和N1500以M2样本得分最高，N300则M4略高。原始CNN G5K与G30K在N300上的得分分别为12.50%与27.50%，其配对差区间包含0；只检验了两个历史阶段，无法据此验证训练越多是否持续退化或成长。",
              "- N300虽在200个校准局面上与C50有86%走法一致率，正式比赛中五模型的得分却分别下降26.25–45.00个百分点。N300在正式对局中的C达到至少2层约59.8%，C50约16.2%；较小节点差可能跨越完整搜索层阈值并影响后续局面，但不能从本次对局单独证明这一机制就是全部原因。N1500与C200在本样本内得分接近，不等于两者普遍等价。",
              "- T1中五个模型使用完全相同的20组V7.1开局、颜色、种子与PUCT-400；限时C对手在本轮同一CPU配额内交错执行。各模型间成绩差主要反映固定权重在同协议下的对局差异；T1与历史成绩差还混有传统C在不同环境下每毫秒能搜索多少节点的影响。",
              "- 固定节点基准消除了C引擎运行吞吐量变化导致的节点数差异，但其预算仍是本项目明确定义的递归调用口径；它不等同于C@50ms或C@200ms。",
              "- 计时赛 C 的普通截止通常会触发 timed_out，以返回上一完整层；这与固定节点模式的安全超时无效样本不同。已保存的 T1 原始记录中 `has_fixed_node_timeout` 曾错误地记录普通计时截止，统计按赛道纠正，逐步 `timed_out` 和棋谱保留原值。",
              "- 每个条件40局、20个配对开局；bootstrap 95%区间描述这些开局的配对抽样不确定性，不包含训练随机种子方差。小幅差异且区间重叠时，只报告观察趋势，不声称显著排名。",
              "- 百分位bootstrap在观测全胜、全负或各配对差值完全相同时可能产生零宽区间，不能解释为总体不确定性为零；全部两两差异未进行多重检验校正。",
              "- 用户给出的历史模型得分仅作背景；若V7.1记录的精确配置或开局协议不完全一致，不能作严格因果比较。没有进行训练，因此结果不表示模型训练成长。",
              "- 本轮 T1 在中断前完成；T4 在40局后保存快照，环境中断前本地完成80局，2026-12-12恢复后逐局回放并继续。恢复前后CPU配额均为2核、评测进程与Torch线程均为1；中断前处理器型号未记录，无法独立证明物理CPU完全相同，跨阶段耗时解释须保留这一限制。",
              "", "## 数据和验收", "",
              f"- T1：{sum(r['games'] for r in t1)}个有效局已汇总；T4：{sum(r['games'] for r in t4)}个有效局已汇总；计划分别为400和400。",
              f"- 800局累计实际对弈CPU {game_cpu:.1f} 秒（{game_cpu/3600:.3f}小时），逐局墙钟累计 {game_wall:.1f} 秒；正式T3的搜索CPU {final_t3_cpu:.1f} 秒，两来源试跑搜索CPU {pilot_t3_cpu:.1f} 秒，预检各项计时CPU {preflight_cpu:.1f} 秒。此合计不含模型首次加载、审计、绘图、备份及其他未单独计时的开销，不能冒充进程总CPU。",
              "- 原始完整棋谱、固定节点逐局数据、200个校准局面、模型清单和恢复状态均保存在 `research/g_v7_5_calibration/`；`results/final_integrity.json` 记录逐局模型、PUCT、节点及回放验收。",
              "- 保留独立未用于本轮比赛及选模的40组开局 `config/reserve_blind_openings.json`；扫描范围只覆盖可访问的本地历史JSON，未归档历史无法核实。该文件公开后不应再把同一开局反复当成保密盲测。",
              "- 长期基准由 `config/benchmark_standard.json` 冻结源码哈希、N300/N1500、开局文件与统计口径；`v7_5_benchmark.py` 提供后续模型的可恢复评测入口。",
              "- 最终相关测试59项通过（`results/test_subprocess_isolation.log`）。早期合并运行中，既有限时50ms战术或15×15 MCTS测试曾出现超时导致的失败；这些测试单独运行通过。线程和负载对照现改在子进程中执行并回收，之后合并运行通过；这不证明限时测试在所有负载下都稳定。早期失败日志保留在 `results/test_run*.log` 与 `results/test_final_after_isolation.log`。",
              "- V7.3 的原始逐局记录在当前仓库/远端分支未找到，报告只保留已获得的用户提供均值，不生成伪造的逐局交叉比较。",
              f"- Google Drive独立恢复目录：`https://drive.google.com/drive/folders/{drive_manifest.get('folder_id','1E3xqqVslM4as32h7fFcIw_op8gqloWTj')}`；已记录并通过回下载哈希与空目录恢复验证的快照数：{len(drive_manifest.get('snapshots',[]))}。",
              ""]
    report = "\n".join(lines)
    (art / "REPORT.md").write_text(report, encoding="utf-8")
    return report


def _format_summary_cell(row: dict[str, Any]) -> str:
    if not row:
        return "未完成"
    return f"{row['wins']}-{row['draws']}-{row['losses']} / {row['score_rate']:.2%} [{row['score_ci95_low']:.2%},{row['score_ci95_high']:.2%}]"


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="WuziQ V7.5 evaluation calibration")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init")
    sub.add_parser("preflight")
    positions = sub.add_parser("register-positions")
    positions.add_argument("--force", action="store_true")
    calibrate = sub.add_parser("calibrate")
    calibrate.add_argument("--max-new-positions", type=int, default=20)
    sub.add_parser("select-node-budgets")
    run = sub.add_parser("run")
    run.add_argument("--phase", choices=("time", "fixed"), required=True)
    run.add_argument("--max-new-games", type=int, default=40)
    audit = sub.add_parser("audit")
    audit.add_argument("--phase", choices=("time", "fixed"), required=True)
    summary = sub.add_parser("summarize")
    summary.add_argument("--phase", choices=("time", "fixed"), required=True)
    snapshot = sub.add_parser("snapshot")
    snapshot.add_argument("--label", default="progress")
    drive_record = sub.add_parser("record-drive-snapshot")
    drive_record.add_argument("--filename", required=True)
    drive_record.add_argument("--file-id", required=True)
    drive_record.add_argument("--url", required=True)
    drive_record.add_argument("--sha256", required=True)
    drive_record.add_argument("--readback-sha256", required=True)
    drive_record.add_argument("--empty-restore-passed", action="store_true")
    drive_forget = sub.add_parser("forget-drive-snapshot")
    drive_forget.add_argument("--file-id", required=True)
    sub.add_parser("report")
    args = parser.parse_args()
    if args.command == "init":
        result = initialize()
    elif args.command == "preflight":
        result = write_preflight()
    elif args.command == "register-positions":
        from .v7_5_positions import register_positions
        result = register_positions(force=args.force)
    elif args.command == "calibrate":
        from .v7_5_positions import run_calibration
        result = run_calibration(max_new_positions=args.max_new_positions)
    elif args.command == "select-node-budgets":
        from .v7_5_positions import summarize_calibration
        result = summarize_calibration()
        # Freeze the resulting T4 game schedule once; later resume reads it verbatim.
        cases = build_match_cases(ROOT, "fixed")
        result["t4_schedule_sha256"] = json.loads((artifact_path() / "config/t4_case_schedule.json").read_text())["schedule_sha256"]
        result["t4_games"] = len(cases)
    elif args.command == "run":
        result = run_matches(phase=args.phase, max_new_games=args.max_new_games)
    elif args.command == "audit":
        result = audit_matches(phase=args.phase)
    elif args.command == "summarize":
        result = summarize_matches(phase=args.phase)
    elif args.command == "snapshot":
        result = create_recovery_snapshot(label=args.label)
    elif args.command == "record-drive-snapshot":
        result = record_drive_snapshot(filename=args.filename, file_id=args.file_id, url=args.url,
                                       expected_sha256=args.sha256, restored_sha256=args.readback_sha256,
                                       empty_restore_passed=args.empty_restore_passed)
    elif args.command == "forget-drive-snapshot":
        result = forget_drive_snapshot(file_id=args.file_id)
    else:
        result = write_report()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
