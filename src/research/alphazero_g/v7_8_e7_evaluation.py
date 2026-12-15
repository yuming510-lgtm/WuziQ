"""Resumable E7 tactical evaluation and cluster-aware summaries."""
from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from . import v7_7_e0_diagnosis as e0
from .v7_8_common import ROOT, atomic_json, load_frozen_model, sha_file
from . import v7_5_benchmark as benchmark
from . import v7_5_calibration as calibration

ARTIFACT = ROOT / "research/g_v7_8_e7_tactical_replay"
E0_ROWS = ROOT / "research/g_v7_7_e0_bottleneck_diagnosis/results/tactical_positions.jsonl"
INDEPENDENT_ROWS = ARTIFACT / "config/tactical_validation_independent.jsonl"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def load_frozen_tactics() -> list[dict[str, Any]]:
    """Load the historical 500 and independent 200 positions with frozen IDs."""
    e0_rows = _read_jsonl(E0_ROWS)
    independent = _read_jsonl(INDEPENDENT_ROWS)
    if len(e0_rows) != 500 or len(independent) != 200:
        raise ValueError(f"expected 500 E0 + 200 independent positions, got {len(e0_rows)} + {len(independent)}")
    ids = [("E0", str(row["position_id"])) for row in e0_rows]
    ids += [("independent", str(row["position_id"])) for row in independent]
    if len(ids) != len(set(ids)):
        raise ValueError("tactical position IDs are not unique within data source")
    for row in independent:
        row["tactical"] = {"category": row["category"], "proof_status": row["proof_status"],
                            "correct_actions": row["correct_actions"],
                            "exact_value": 1 if row["category"] == "immediate_win" else None}
    return [{**row, "dataset": dataset} for dataset, rows in (("E0", e0_rows), ("independent", independent)) for row in rows]


def evaluate_model_resumable(model_path: str | Path, model_id: str, *, output_path: str | Path,
                             simulations: int = 400) -> dict[str, Any]:
    """Evaluate every frozen position; append/fsync each result and resume by ID."""
    torch.set_num_threads(1)
    model_path = Path(model_path).resolve()
    output_path = Path(output_path)
    if not output_path.is_absolute():
        output_path = (ROOT / output_path).resolve()
    model_sha = sha_file(model_path)
    positions = load_frozen_tactics()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed: dict[tuple[str, str], dict[str, Any]] = {}
    if output_path.exists():
        for record in _read_jsonl(output_path):
            key = (str(record["dataset"]), str(record["position_id"]))
            if key in completed:
                raise ValueError(f"duplicate completed tactical result: {key}")
            if record.get("model_id") != model_id or record.get("model_sha256") != model_sha:
                raise ValueError("result path contains a different frozen model")
            completed[key] = record

    model = load_frozen_model(model_path)
    model.__dict__["e0_model_id"] = model_id
    started_cpu = time.process_time()
    newly_completed = 0
    with output_path.open("a", encoding="utf-8") as out:
        for row in positions:
            key = (str(row["dataset"]), str(row["position_id"]))
            if key in completed:
                continue
            network = e0.policy_metrics(model, row)
            model._last_policy_metrics = {row["position_id"]: network}
            mcts = e0.mcts_metrics(model, row, simulations)
            record = {
                "model_id": model_id, "model_sha256": model_sha,
                "dataset": row["dataset"], "position_id": row["position_id"],
                "category": row["category"],
                "source_game_id": row.get("source_game_id"),
                "proof_status": row["proof_status"],
                "network": network, "mcts400": mcts,
            }
            out.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            out.flush()
            os.fsync(out.fileno())
            completed[key] = record
            newly_completed += 1
            if newly_completed % 25 == 0:
                atomic_json(output_path.with_suffix(".progress.json"), {
                    "model_id": model_id, "model_sha256": model_sha,
                    "positions_total": 700, "positions_completed": len(completed),
                    "new_positions_this_run": newly_completed,
                    "cpu_seconds_this_run": time.process_time() - started_cpu,
                    "last_position_id": row["position_id"],
                })
    cpu = time.process_time() - started_cpu
    try:
        raw_path = str(output_path.relative_to(ROOT))
    except ValueError:
        raw_path = str(output_path)
    result = {
        "model_id": model_id, "model_sha256": model_sha,
        "positions_total": 700, "positions_completed": len(completed),
        "new_positions_this_run": newly_completed, "simulations": simulations,
        "cpu_seconds_this_run": cpu,
        "raw_path": raw_path, "raw_sha256": sha_file(output_path),
    }
    atomic_json(output_path.with_suffix(".progress.json"), result)
    return result


def _cluster_bootstrap(rows: list[dict[str, Any]], metric_fn, *, seed: int,
                       repeats: int = 3000) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        cluster = str(row.get("source_game_id") or row["position_id"])
        groups[cluster].append(row)
    if not groups:
        return {"clusters": 0, "mean": None, "ci95": None}
    values = [metric_fn(group) for group in groups.values()]
    values = [v for v in values if v is not None]
    if not values:
        return {"clusters": len(groups), "mean": None, "ci95": None}
    rng = np.random.default_rng(seed)
    boot = np.empty(repeats, dtype=np.float64)
    for i in range(repeats):
        indices = rng.integers(0, len(values), len(values))
        boot[i] = float(np.mean([values[j] for j in indices]))
    return {"clusters": len(groups), "mean": float(np.mean(values)),
            "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "bootstrap_repeats": repeats, "bootstrap_seed": seed}


def _paired_cluster_difference(left: list[dict[str, Any]], right: list[dict[str, Any]],
                               metric_fn, *, seed: int, repeats: int = 3000) -> dict[str, Any]:
    """Pair identical positions, average within source games, bootstrap games."""
    right_by_key = {(str(r["dataset"]), str(r["position_id"])): r for r in right}
    paired: dict[str, list[float]] = defaultdict(list)
    for lrow in left:
        key = (str(lrow["dataset"]), str(lrow["position_id"]))
        rrow = right_by_key.get(key)
        if rrow is None:
            continue
        cluster = str(lrow.get("source_game_id") or lrow["position_id"])
        paired[cluster].append(float(metric_fn(lrow)) - float(metric_fn(rrow)))
    values = np.asarray([np.mean(v) for v in paired.values()], dtype=np.float64)
    if not len(values):
        return {"paired_source_games": 0, "mean_difference": None, "ci95": None}
    rng = np.random.default_rng(seed)
    boot = np.empty(repeats, dtype=np.float64)
    for i in range(repeats):
        boot[i] = float(np.mean(values[rng.integers(0, len(values), len(values))]))
    return {"paired_source_games": int(len(values)), "mean_difference": float(values.mean()),
            "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "bootstrap_repeats": repeats, "bootstrap_seed": seed}


def summarize_tactical_results(paths: dict[str, str | Path], output_path: str | Path) -> dict[str, Any]:
    """Summarize attack/defense, network/MCTS and cluster-bootstrap intervals."""
    all_rows = []
    model_rows: dict[str, list[dict[str, Any]]] = {}
    expected = load_frozen_tactics()
    expected_keys = {(str(r["dataset"]), str(r["position_id"])) for r in expected}
    for model_id, path in paths.items():
        rows = _read_jsonl(Path(path))
        keys = [(str(r["dataset"]), str(r["position_id"])) for r in rows]
        if len(rows) != 700 or len(set(keys)) != 700 or set(keys) != expected_keys:
            raise ValueError(f"{model_id} tactical results incomplete or have duplicates")
        all_rows.extend(rows)
        model_rows[model_id] = rows
    summary: dict[str, Any] = {"models": {}, "definition": {
        "attack": "category=immediate_win", "defense": "category=mandatory_block",
        "exact_only": "proof_status in proved_exact or proved_forcing_win",
        "interval": "source-game-cluster bootstrap percentile 95% CI",
    }}
    for model_id, path in paths.items():
        rows = [r for r in _read_jsonl(Path(path))]
        model_summary: dict[str, Any] = {"source_sha256": sha_file(path), "datasets": {}, "categories": {}}
        for group_type, group_values in (("dataset", ["E0", "independent"]),
                                         ("category", sorted({r["category"] for r in rows}))):
            key_name = "categories" if group_type == "category" else "datasets"
            model_summary[key_name] = {}
            for group_value in group_values:
                group_rows = [r for r in rows if r[group_type] == group_value]
                exact = [r for r in group_rows if r["mcts400"].get("correct_set_scored")]
                model_summary[key_name][group_value] = {
                    "positions": len(group_rows), "exactly_scored_positions": len(exact),
                    "network_top1": _cluster_bootstrap(exact, lambda g: np.mean([r["network"]["top1_correct"] for r in g]), seed=780811 + len(group_rows)),
                    "network_top3": _cluster_bootstrap(exact, lambda g: np.mean([r["network"]["top3_correct"] for r in g]), seed=780812 + len(group_rows)),
                    "network_top5": _cluster_bootstrap(exact, lambda g: np.mean([r["network"]["top5_correct"] for r in g]), seed=780813 + len(group_rows)),
                    "network_correct_probability_mass": _cluster_bootstrap(exact, lambda g: np.mean([r["network"]["correct_action_probability_mass"] for r in g]), seed=780814 + len(group_rows)),
                    "puct400_correct": _cluster_bootstrap(exact, lambda g: np.mean([r["mcts400"]["selected_correct"] for r in g]), seed=780815 + len(group_rows)),
                    "mean_correct_root_visit_share": float(np.mean([r["mcts400"]["correct_root_visits"] / max(1, r["mcts400"]["root_child_visits"]) for r in exact])) if exact else None,
                    "mean_tree_depth": float(np.mean([r["mcts400"]["tree_depth"] for r in group_rows if r["mcts400"].get("tree_depth") is not None])) if group_rows else None,
                    "mean_cpu_seconds": float(np.mean([r["mcts400"]["cpu_seconds"] for r in group_rows])) if group_rows else None,
                    "error_classes": {name: sum(r["mcts400"]["error_class"] == name for r in exact) for name in "ABCD"},
                }
        summary["models"][model_id] = model_summary
    paired: dict[str, Any] = {}
    for left_id, right_id in (("S0-G31000", "G30K"), ("S1-G31000", "G30K"),
                              ("S1-G31000", "S0-G31000")):
        if left_id not in model_rows or right_id not in model_rows:
            continue
        left = [r for r in model_rows[left_id] if r["mcts400"].get("correct_set_scored")]
        right = [r for r in model_rows[right_id] if r["mcts400"].get("correct_set_scored")]
        right_map = {(str(r["dataset"]), str(r["position_id"])): r for r in right}
        paired[left_id + "_minus_" + right_id] = {}
        cats = sorted({r["category"] for r in left})
        for cat in cats:
            lcat = [r for r in left if r["category"] == cat]
            rcat = [r for r in right if r["category"] == cat]
            paired[left_id + "_minus_" + right_id][cat] = {}
            for metric_name, metric_fn in (
                ("network_top1", lambda r: r["network"]["top1_correct"]),
                ("network_correct_probability_mass", lambda r: r["network"]["correct_action_probability_mass"]),
                ("puct400_correct", lambda r: r["mcts400"]["selected_correct"]),
                ("puct400_correct_root_visit_share", lambda r: r["mcts400"]["correct_root_visits"] / max(1, r["mcts400"]["root_child_visits"])),
            ):
                paired[left_id + "_minus_" + right_id][cat][metric_name] = _paired_cluster_difference(
                    lcat, rcat, metric_fn, seed=781000 + len(lcat) + sum(map(ord, cat + left_id + right_id)))
    summary["paired_comparisons"] = paired
    output_path = Path(output_path)
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    atomic_json(output_path, summary)
    return summary


def summarize_fixed_node_matches(model_paths: dict[str, str | Path], output_path: str | Path) -> dict[str, Any]:
    """Audit E7 G30K/S0/S1 results on the frozen V7.5 opening/node protocol.

    G30K may point to the already-published V7.5 M2 records; all 80 records
    are rechecked for model identity, schedule, pair colors, node cap and legal
    terminal replay. Confidence intervals resample the 20 opening pairs.
    """
    standard = benchmark.verify_standard(ROOT)
    schedule_path = ARTIFACT / "config/opening_schedule.json"
    schedule_doc = json.loads(schedule_path.read_text(encoding="utf-8"))
    openings = schedule_doc.get("opening_groups", schedule_doc.get("openings"))[:20]
    if len(openings) != 20:
        raise ValueError("the frozen benchmark schedule must contain the original 20 openings")

    model_sha = {
        "G30K": "fe8bfbac45ba1dcce090c48aedcbf7b1cac457ad3c21621192ad6f2dabc2cb2c",
        "S0-G31000": "d89ba011043069de2f9448134d375c0434c9fee22012b38e2411e3bc0a04ec0b",
        "S1-G31000": "8786c3cf452d475f188a1ae6d16d0f08c322bb3efa35c3cc696554a7a8d8372d",
    }
    if set(model_paths) != set(model_sha):
        raise ValueError(f"expected exactly {sorted(model_sha)}")
    rows_by_model: dict[str, list[dict[str, Any]]] = {}
    audit: dict[str, Any] = {"standard_sha256": sha_file(ROOT / benchmark.STANDARD),
                             "opening_sha256": sha_file(schedule_path), "models": {}}
    for model_id, path_value in model_paths.items():
        path = Path(path_value)
        if (path / "registration.json").is_file():
            registration = json.loads((path / "registration.json").read_text(encoding="utf-8"))
            if registration.get("model_sha256") != model_sha[model_id]:
                raise ValueError(f"registration model hash mismatch for {model_id}")
            files = sorted((path / "games").glob("*.json"))
        elif model_id == "G30K":
            path = ROOT / "research/g_v7_5_calibration/results/games"
            files = [p for mode in ("N300", "N1500") for p in sorted(path.glob(f"M2_{mode}_*.json"))]
        else:
            raise ValueError(f"missing benchmark registration for {model_id}")
        rows = [json.loads(p.read_text(encoding="utf-8")) for p in files]
        if len(rows) != 80 or len({r.get("game_id") for r in rows}) != 80:
            raise ValueError(f"{model_id}: expected 80 unique complete games, found {len(rows)}")
        per_model_audit: dict[str, Any] = {"games": 80, "legal_terminal_replays": 0,
                                           "complete_color_pairs": 0, "modes": {}}
        mode_pairs: dict[str, dict[int, dict[str, dict[str, Any]]]] = {}
        for row in rows:
            if not row.get("valid_for_score") or row.get("candidate_model_sha256") != model_sha[model_id]:
                raise ValueError(f"invalid score flag or model hash in {model_id}/{row.get('game_id')}")
            if row.get("board_size") != 9 or row.get("n_in_row") != 5:
                raise ValueError("rule metadata mismatch")
            opponent = row.get("opponent")
            if opponent not in ("C-N300", "C-N1500"):
                raise ValueError(f"unexpected opponent: {opponent}")
            budget = 300 if opponent == "C-N300" else 1500
            expected_open = openings[int(row["opening_index"])]["moves"]
            if row.get("opening") != expected_open or row.get("seed") != 750501 + int(row["opening_index"]) * 10000 + (0 if row["candidate_color"] == "B" else 1):
                raise ValueError(f"opening or seed mismatch in {row.get('game_id')}")
            if row.get("candidate_config", {}).get("simulations") != 400 or row.get("candidate_config", {}).get("root_noise") is not False:
                raise ValueError("candidate PUCT protocol mismatch")
            c_moves = [m for m in row["moves"] if m.get("algorithm") == "Alpha-Beta"]
            if not c_moves or any(m.get("max_depth") != 69 or m.get("candidate_radius") != 2 or
                                  m.get("configured_node_limit") != budget or m.get("timed_out") or
                                  m.get("search_nodes", 0) > budget for m in c_moves):
                raise ValueError(f"C fixed-node policy invalid in {row.get('game_id')}")
            calibration.replay_game(row)
            per_model_audit["legal_terminal_replays"] += 1
            key = (int(row["opening_index"]))
            mode_pairs.setdefault(opponent, {}).setdefault(key, {})[str(row["candidate_color"])] = row
        for opponent, pairs in mode_pairs.items():
            if set(pairs) != set(range(20)) or any(set(colors) != {"B", "W"} for colors in pairs.values()):
                raise ValueError(f"incomplete opening/color pairs for {model_id}/{opponent}")
            per_model_audit["complete_color_pairs"] += len(pairs)
            pair_scores = [float((colors["B"]["points"] + colors["W"]["points"]) / 2) for _, colors in sorted(pairs.items())]
            game_rows = [r for r in rows if r["opponent"] == opponent]
            black_rows = [r for r in game_rows if r["candidate_color"] == "B"]
            white_rows = [r for r in game_rows if r["candidate_color"] == "W"]
            c_stats = [m for r in game_rows for m in r["moves"] if m.get("algorithm") == "Alpha-Beta"]
            puct_stats = [m for r in game_rows for m in r["moves"] if m.get("algorithm") == "AlphaZero-PUCT"]
            wins = sum(float(r["points"]) == 1.0 for r in game_rows)
            draws = sum(float(r["points"]) == 0.5 for r in game_rows)
            losses = sum(float(r["points"]) == 0.0 for r in game_rows)
            rng = np.random.default_rng(780800 + budget)
            boot = np.mean(np.asarray(pair_scores)[rng.integers(0, len(pair_scores), (10000, len(pair_scores)))], axis=1)
            per_model_audit["modes"][opponent] = {
                "games": len(game_rows), "wins": wins, "draws": draws, "losses": losses,
                "score_rate": float(np.mean([r["points"] for r in game_rows])),
                "black_score_rate": float(np.mean([r["points"] for r in black_rows])),
                "white_score_rate": float(np.mean([r["points"] for r in white_rows])),
                "paired_ci95": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
                "opening_pair_scores": pair_scores,
                "candidate_cpu_seconds_mean_per_game": float(np.mean([r["candidate_cpu_seconds"] for r in game_rows])),
                "opponent_cpu_seconds_mean_per_game": float(np.mean([r["opponent_cpu_seconds"] for r in game_rows])),
                "c_search_depth_mean": float(np.mean([m["search_depth"] for m in c_stats])),
                "c_search_nodes_mean": float(np.mean([m["search_nodes"] for m in c_stats])),
                "c_cpu_seconds_mean_per_move": float(np.mean([m["cpu_seconds"] for m in c_stats])),
                "puct_search_depth_mean": float(np.mean([m["search_depth"] for m in puct_stats])),
                "puct_cpu_seconds_mean_per_move": float(np.mean([m["cpu_seconds"] for m in puct_stats])),
            }
        per_model_audit["unique_ids"] = len({r["game_id"] for r in rows}) == 80
        per_model_audit["valid"] = True
        audit["models"][model_id] = per_model_audit
        rows_by_model[model_id] = rows

    paired: dict[str, Any] = {}
    for left, right in (("S0-G31000", "G30K"), ("S1-G31000", "G30K"), ("S1-G31000", "S0-G31000")):
        paired[f"{left}_minus_{right}"] = {}
        for opponent in ("C-N300", "C-N1500"):
            color_pairs: dict[str, dict[int, dict[str, list[float]]]] = {}
            for model in (left, right):
                color_pairs[model] = defaultdict(lambda: defaultdict(list))
                for row in rows_by_model[model]:
                    if row["opponent"] == opponent:
                        color_pairs[model][int(row["opening_index"])][str(row["candidate_color"])].append(float(row["points"]))
            diffs_list = []
            for index in range(20):
                for model in (left, right):
                    if set(color_pairs[model][index]) != {"B", "W"} or any(len(v) != 1 for v in color_pairs[model][index].values()):
                        raise ValueError(f"incomplete paired opening/color data for {model}/{opponent}/{index}")
                left_score = np.mean([color_pairs[left][index]["B"][0], color_pairs[left][index]["W"][0]])
                right_score = np.mean([color_pairs[right][index]["B"][0], color_pairs[right][index]["W"][0]])
                diffs_list.append(float(left_score - right_score))
            diffs = np.asarray(diffs_list, dtype=np.float64)
            rng = np.random.default_rng(780900 + len(left) + len(right) + int(opponent[-3:]))
            boot = np.mean(diffs[rng.integers(0, len(diffs), (10000, len(diffs)))], axis=1)
            paired[f"{left}_minus_{right}"][opponent] = {
                "paired_opening_count": len(diffs), "mean_score_difference": float(diffs.mean()),
                "ci95": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
                "opening_pair_differences": diffs.tolist(),
            }
    audit["paired_differences"] = paired
    audit["valid"] = all(v["valid"] for v in audit["models"].values())
    output_path = Path(output_path)
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    atomic_json(output_path, audit)
    return audit

