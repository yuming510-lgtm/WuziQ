"""Auditable same-opening comparisons for the frozen V7.5 evaluation."""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.research.alphazero_g.v7_5_calibration import (
    MODEL_SPECS, ROOT, artifact_path, audit_matches, atomic_json, build_match_cases,
)


def _ci(values: list[float], seed: int) -> tuple[float, float]:
    """Percentile bootstrap with one paired opening as the resampling unit."""
    if len(values) < 2:
        raise ValueError("at least two complete opening pairs are required")
    a = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = a[rng.integers(0, len(a), size=(20000, len(a)))].mean(axis=1)
    return tuple(float(x) for x in np.quantile(means, [0.025, 0.975]))


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def generate(root: Path = ROOT) -> dict:
    root = Path(root).resolve()
    art = artifact_path(root)
    records: list[dict] = []
    for phase in ("time", "fixed"):
        audit = audit_matches(root, phase=phase)
        if not audit.get("complete"):
            raise ValueError(f"{phase} audit incomplete: {audit}")
        for case in build_match_cases(root, phase):
            p = art / "results/games" / f"{case['game_id']}.json"
            row = json.loads(p.read_text(encoding="utf-8"))
            if not row.get("valid_for_score", False):
                raise ValueError(f"invalid result included: {case['game_id']}")
            cfg = row["candidate_config"]
            if cfg.get("simulations") != 400 or cfg.get("c_puct") != 5.0 or cfg.get("root_noise") is not False:
                raise ValueError(f"candidate configuration mismatch: {case['game_id']}")
            for move in row["moves"]:
                if move.get("algorithm") == "AlphaZero-PUCT":
                    if move.get("configured_simulations") != 400 or move.get("root_noise") is not False:
                        raise ValueError(f"candidate move configuration mismatch: {case['game_id']}")
                    # In this engine the first of 400 playouts expands the root.
                    if move.get("root_action_visits") != 399:
                        raise ValueError(f"unexpected completed playout count: {case['game_id']}")
                if move.get("algorithm") == "Alpha-Beta" and phase == "fixed":
                    if move.get("timed_out") or move["search_nodes"] > case["node_budget"]:
                        raise ValueError(f"invalid node-budget move: {case['game_id']}")
            records.append(row)

    ids = [x["game_id"] for x in records]
    if len(ids) != 800 or len(set(ids)) != len(ids):
        raise ValueError("800 unique completed games required")
    grouped = defaultdict(list)
    for row in records:
        grouped[(row["model_id"], row["opponent"])].append(row)
    comparisons = []
    opponents = sorted({r["opponent"] for r in records})
    for opponent in opponents:
        for a, b in itertools.combinations([m["model_id"] for m in MODEL_SPECS], 2):
            def opening_scores(model: str) -> dict[int, float]:
                grouped_openings = defaultdict(list)
                for game in grouped[(model, opponent)]:
                    grouped_openings[int(game["opening_index"])].append(game)
                for index, games in grouped_openings.items():
                    if {g["candidate_color"] for g in games} != {"B", "W"}:
                        raise ValueError(f"missing color pair: {model}/{opponent}/{index}")
                return {i: sum(float(g["points"]) for g in games) / 2 for i, games in grouped_openings.items()}
            x, y = opening_scores(a), opening_scores(b)
            if set(x) != set(y) or len(x) != 20:
                raise ValueError(f"opening comparison incomplete: {a}/{b}/{opponent}")
            diffs = [x[i] - y[i] for i in sorted(x)]
            seed = int.from_bytes(hashlib.sha256(f"{a}/{b}/{opponent}".encode()).digest()[:4], "big")
            lo, hi = _ci(diffs, seed)
            comparisons.append({"opponent": opponent, "model_a": a, "model_b": b,
                                "opening_pairs": len(diffs), "score_a": float(np.mean(list(x.values()))),
                                "score_b": float(np.mean(list(y.values()))), "difference_a_minus_b": float(np.mean(diffs)),
                                "paired_ci95_low": lo, "paired_ci95_high": hi,
                                "note": "exploratory; no multiplicity adjustment"})

    profiles = []
    for (model, opponent), games in sorted(grouped.items()):
        c_moves = [m for g in games for m in g["moves"] if m.get("algorithm") == "Alpha-Beta"]
        g_moves = [m for g in games for m in g["moves"] if m.get("algorithm") == "AlphaZero-PUCT"]
        depths = Counter(int(m["search_depth"]) for m in c_moves)
        nodes = np.asarray([m["search_nodes"] for m in c_moves])
        profiles.append({"model_id": model, "opponent": opponent, "games": len(games),
                         "C_moves": len(c_moves), "C_depth_counts": json.dumps(dict(sorted(depths.items()))),
                         "C_depth1_fraction": depths[1] / len(c_moves),
                         "C_depth2_or_more_fraction": sum(v for k,v in depths.items() if k >= 2) / len(c_moves),
                         "C_mean_depth": float(np.mean([m["search_depth"] for m in c_moves])),
                         "C_mean_nodes": float(np.mean(nodes)), "C_median_nodes": float(np.median(nodes)),
                         "C_nodes_p10": float(np.quantile(nodes, .1)), "C_nodes_p90": float(np.quantile(nodes, .9)),
                         "C_mean_cpu_seconds": float(np.mean([m["cpu_seconds"] for m in c_moves])),
                         "C_mean_wall_seconds": float(np.mean([m["elapsed_seconds"] for m in c_moves])),
                         "C_deadline_fraction": float(np.mean([m["timed_out"] for m in c_moves])),
                         "G_mean_cpu_seconds": float(np.mean([m["cpu_seconds"] for m in g_moves])),
                         "G_mean_wall_seconds": float(np.mean([m["elapsed_seconds"] for m in g_moves])),
                         "G_mean_root_visits": float(np.mean([m["root_action_visits"] for m in g_moves]))})
    result_dir = art / "results"
    atomic_json(result_dir / "paired_model_differences.json", {"comparisons": comparisons, "resampling_unit": "opening pair", "replicates": 20000})
    _write_csv(result_dir / "paired_model_differences.csv", comparisons)
    historical_comparisons = []
    for model, history_dir, prefix in (("M1", "research/g_v6_8/results/games", "G5000"),
                                       ("M2", "research/g_v7_1/results/games", "V71_G30000")):
        digest = next(m["sha256"] for m in MODEL_SPECS if m["model_id"] == model)
        for opponent, slug in (("C@50ms", "C50ms"), ("C@200ms", "C200ms")):
            old = [json.loads(p.read_text(encoding="utf-8")) for p in
                   (root / history_dir).glob(f"{prefix}_vs_{slug}_opening_*.json")]
            current = grouped[(model, opponent)]
            if len(old) != 40 or len(current) != 40:
                raise ValueError(f"historical paired data incomplete: {model}/{opponent}")
            old_by_key = {(int(r["opening_index"]), r["candidate_color"]): r for r in old}
            cur_by_key = {(int(r["opening_index"]), r["candidate_color"]): r for r in current}
            if set(old_by_key) != set(cur_by_key) or len(old_by_key) != 40:
                raise ValueError("historical opening/color pairing mismatch")
            for key in old_by_key:
                before, after = old_by_key[key], cur_by_key[key]
                if (before.get("candidate_model_sha256") != digest or
                        before.get("opening_group_id") != after.get("opening_group_id") or
                        before.get("opening") != after.get("opening")):
                    raise ValueError(f"historical identity/opening mismatch: {model}/{opponent}/{key}")
            differences = [sum(float(cur_by_key[(i, color)]["points"]) - float(old_by_key[(i, color)]["points"])
                               for color in ("B", "W")) / 2 for i in range(20)]
            seed = int.from_bytes(hashlib.sha256(f"historical/{model}/{opponent}".encode()).digest()[:4], "big")
            lo, hi = _ci(differences, seed)
            historical_comparisons.append({"model_id": model, "opponent": opponent,
                "historical_source": history_dir, "opening_pairs": 20,
                "historical_score": float(np.mean([r["points"] for r in old])),
                "current_score": float(np.mean([r["points"] for r in current])),
                "current_minus_historical": float(np.mean(differences)),
                "paired_ci95_low": lo, "paired_ci95_high": hi,
                "interpretation": "same model and opening; seeds and runtime environment differ"})
    atomic_json(result_dir / "historical_same_opening.json", {"comparisons": historical_comparisons})
    _write_csv(result_dir / "historical_same_opening.csv", historical_comparisons)
    time_vs_nodes = []
    for model in (m["model_id"] for m in MODEL_SPECS):
        for timed, nodes in (("C@50ms", "C-N300"), ("C@200ms", "C-N1500")):
            a = {(int(r["opening_index"]), r["candidate_color"]): r for r in grouped[(model, timed)]}
            b = {(int(r["opening_index"]), r["candidate_color"]): r for r in grouped[(model, nodes)]}
            if set(a) != set(b) or len(a) != 40:
                raise ValueError(f"time/node pairing incomplete: {model}/{timed}/{nodes}")
            differences = [sum(float(b[(i, col)]["points"]) - float(a[(i, col)]["points"])
                               for col in ("B", "W")) / 2 for i in range(20)]
            seed = int.from_bytes(hashlib.sha256(f"timing/{model}/{timed}/{nodes}".encode()).digest()[:4], "big")
            lo, hi = _ci(differences, seed)
            time_vs_nodes.append({"model_id": model, "timed_opponent": timed, "node_opponent": nodes,
                                  "timed_score": float(np.mean([r["points"] for r in a.values()])),
                                  "node_score": float(np.mean([r["points"] for r in b.values()])),
                                  "node_minus_timed": float(np.mean(differences)),
                                  "paired_ci95_low": lo, "paired_ci95_high": hi, "opening_pairs": 20})
    atomic_json(result_dir / "time_vs_fixed_paired.json", {"comparisons": time_vs_nodes})
    _write_csv(result_dir / "time_vs_fixed_paired.csv", time_vs_nodes)
    atomic_json(result_dir / "search_profiles.json", {"profiles": profiles})
    _write_csv(result_dir / "search_profiles.csv", profiles)
    costs = {phase: {"games": len(rs),
                     "game_cpu_seconds": sum(x["total_cpu_seconds"] for x in rs),
                     "game_wall_seconds": sum(x["total_wall_seconds"] for x in rs)}
             for phase in ("time", "fixed") if (rs := [r for r in records if r["phase"] == phase])}
    atomic_json(result_dir / "final_integrity.json", {
        "unique_completed_games": len(ids), "opening_pairs_per_condition": 20,
        "model_hashes": {m["model_id"]: m["sha256"] for m in MODEL_SPECS},
        "candidate_simulations": 400, "observed_root_visits_per_move": 399,
        "all_candidate_moves_checked": sum(1 for g in records for m in g["moves"] if m.get("algorithm") == "AlphaZero-PUCT"),
        "completed_games_replayed": True, "fixed_node_safety_timeouts": 0,
        "costs": costs,
    })
    return {"games": len(records), "comparisons": len(comparisons), "profiles": len(profiles), "costs": costs}


if __name__ == "__main__":
    print(json.dumps(generate(), ensure_ascii=False, indent=2))
