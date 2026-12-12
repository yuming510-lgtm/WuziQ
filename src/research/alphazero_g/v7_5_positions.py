"""Historical-position calibration for V7.5's fixed-node C benchmark.

Positions are sampled from existing V7.1 and V7.4 formal match records only;
this module never trains models or creates teacher labels.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import random
import statistics
import subprocess
import tarfile
import time
from typing import Any

import numpy as np

from ...ai import SearchConfig, choose_move, generate_candidates
from ...gomoku import GomokuBoard
from .v7_5_calibration import (
    BOARD_SIZE, CALIBRATION_POSITIONS, NODE_BUDGETS, ROOT, SAFETY_SECONDS,
    SEED, artifact_path, atomic_json, canonical_sha,
)

VARIANTS = ("C@50ms", "C@200ms", *(f"C-N{n}" for n in NODE_BUDGETS))
POSITION_SEED = SEED + 75_003
MAX_PER_GAME = 3
V72_COMMIT = "5c84e0702e86fbe4702042a09a36d0ef4646bb36"
V73_COMMIT = "e6a92da95cc2e03fbdbbfa84fcc406c4d9213e7f"


def register_t3_protocol(root: str | Path = ROOT) -> dict[str, Any]:
    """Freeze sampling and model-selection rules before examining T3 results."""
    path = artifact_path(root) / "config/t3_protocol.json"
    protocol = {
        "experiment_id": "wuziq-alphazero-g-v7-5-evaluation-calibration",
        "position_sources": ["research/g_v7_1/results/games",
                             f"{V72_COMMIT}:research/g_v7_2/e1/results/games",
                             "research/g_v7_4_e3/results/games"],
        "position_source_commits": {"V7.2": V72_COMMIT, "V7.3": V73_COMMIT},
        "target_positions": CALIBRATION_POSITIONS,
        "sampling_seed": POSITION_SEED,
        "phase_boundaries": {"opening_max_stones": 12, "midgame_max_stones": 27},
        "max_positions_per_game": MAX_PER_GAME,
        "strata": ["source_version", "phase", "side_to_move", "candidate_count_tertile", "tactic_class"],
        "v7_3_exact_records_available": False,
        "fixed_node_selection": {
            "low_candidates": [300, 600], "low_target": "C@50ms",
            "high_candidates": [1500, 3000], "high_target": "C@200ms",
            "score": "abs(mean completed-depth difference) + 0.5*(1 - per-position move agreement)",
            "tie_break": "lower node budget",
            "not_selected_by": "mean node count alone",
        },
        "pilot_note": "An exploratory V7.1/V7.4-only 200-position calibration was run to validate the pipeline. Its results and schedule were preserved under results/calibration/pilot_two_source and were not used in T1/T4. The selection score was frozen before the final three-source calibration but after this pilot.",
        "registered_before_final_three_source_calibration": True,
    }
    protocol["protocol_sha256"] = canonical_sha(protocol)
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("protocol_sha256") != protocol["protocol_sha256"]:
            raise ValueError("T3 protocol already frozen with different contents")
    else:
        atomic_json(path, protocol)
    return protocol


def _other_color(color: str) -> str:
    return "W" if color == "B" else "B"


def _board_hash(board: GomokuBoard) -> str:
    payload = ";".join(f"{color}{row},{col}" for color, (row, col) in board.history)
    return hashlib.sha256(payload.encode()).hexdigest()


def _tactics(board: GomokuBoard, current: str, candidates: list[tuple[int, int]]) -> dict[str, Any]:
    opponent = _other_color(current)
    own_wins = [p for p in candidates if board.potential_line_length(p, current) >= 5]
    opponent_moves = generate_candidates(board, opponent, current, radius=2)
    opponent_wins = [p for p in opponent_moves if board.potential_line_length(p, opponent) >= 5]
    own_peak = max((board.potential_line_length(p, current) for p in candidates), default=0)
    opp_peak = max((board.potential_line_length(p, opponent) for p in opponent_moves), default=0)
    if own_wins:
        category = "immediate_win"
    elif opponent_wins:
        category = "must_block"
    elif max(own_peak, opp_peak) >= 4:
        category = "urgent_threat"
    elif max(own_peak, opp_peak) >= 3:
        category = "active"
    else:
        category = "quiet"
    return {"own_immediate_wins": len(own_wins), "opponent_immediate_wins": len(opponent_wins),
            "own_peak_run": own_peak, "opponent_peak_run": opp_peak,
            "tactic_class": category}


def _phase(stones: int) -> str:
    if stones <= 12:
        return "opening"
    if stones <= 27:
        return "midgame"
    return "late"


def _historical_records(root: Path):
    """Read local V7.1/V7.4 records and stream the pinned V7.2 E1 archive."""
    for version, directory in (("V7.1", root / "research/g_v7_1/results/games"),
                               ("V7.4-E3", root / "research/g_v7_4_e3/results/games")):
        for path in sorted(directory.glob("*.json")):
            yield version, str(path.relative_to(root)), json.loads(path.read_text(encoding="utf-8")), path.name
    archive = subprocess.run(
        ["git", "archive", "--format=tar", V72_COMMIT, "research/g_v7_2/e1/results/games"],
        cwd=root, check=True, capture_output=True,
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
        for member in sorted((m for m in tar.getmembers() if m.isfile() and m.name.endswith(".json")), key=lambda m: m.name):
            stream = tar.extractfile(member)
            if stream is None:
                continue
            data = json.loads(stream.read().decode("utf-8"))
            yield "V7.2", f"{V72_COMMIT}:{member.name}", data, Path(member.name).name


def collect_historical_positions(root: str | Path = ROOT, *, return_pool_size: bool = False):
    """Enumerate legal, unique prefixes from V7.1, V7.2 E1, and V7.4 matches."""
    root = Path(root).resolve()
    candidates: list[dict[str, Any]] = []
    fingerprints: set[str] = set()
    bad_records: list[str] = []
    for version, source_file, record, filename in _historical_records(root):
            try:
                moves = record["moves"]
                game_id = str(record.get("game_id", Path(filename).stem))
                phases = (("opening", list(range(8, min(13, len(moves))))),
                          ("midgame", list(range(13, min(28, len(moves))))),
                          ("late", list(range(28, max(28, len(moves) - 1)))))
                seed_value = int(hashlib.sha256(game_id.encode()).hexdigest()[:8], 16) + POSITION_SEED
                phase_rng = random.Random(seed_value)
                selected_plies = {phase_rng.choice(plies) for _, plies in phases if plies}
                board = GomokuBoard(BOARD_SIZE)
                expected = "B"
                for ply, move in enumerate(moves):
                    color = str(move["player"])
                    coord = (int(move["row"]), int(move["col"]))
                    if color != expected or board.get(coord) is not None:
                        raise ValueError("invalid historical move sequence")
                    # Capture the state before a later move, after enough context exists.
                    if ply in selected_plies and not board.is_full():
                        fingerprint = _board_hash(board)
                        if fingerprint not in fingerprints:
                            to_move = expected
                            legal = generate_candidates(board, to_move, _other_color(to_move), radius=2)
                            if legal:
                                stones = len(board.history)
                                tactics = _tactics(board, to_move, legal)
                                candidates.append({
                                    "position_id": fingerprint[:24], "position_sha256": fingerprint,
                                    "source_version": version, "source_game_id": game_id,
                                    "source_file": source_file, "source_candidate": record.get("candidate"),
                                    "source_opponent": record.get("opponent"),
                                    "source_opening_group_id": record.get("opening_group_id"),
                                    "source_opening_index": record.get("opening_index"),
                                    "source_candidate_color": record.get("candidate_color"),
                                    "source_search": ({k: record["moves"][ply][k] for k in
                                                       ("algorithm", "actor", "search_depth", "search_nodes", "cpu_seconds",
                                                        "elapsed_seconds", "timed_out", "configured_time_limit_seconds")
                                                       if k in record["moves"][ply]}
                                                      if record["moves"][ply].get("algorithm") == "Alpha-Beta" else None),
                                    "prefix_plies": ply, "prefix_moves": [dict(x) for x in moves[:ply]],
                                    "stones": stones, "phase": _phase(stones), "side_to_move": to_move,
                                    "candidate_count": len(legal), "candidate_moves": [list(x) for x in legal],
                                    **tactics,
                                })
                                fingerprints.add(fingerprint)
                    board.place_stone(color, coord)
                    if board.check_victory(coord, color) and ply != len(moves) - 1:
                        raise ValueError("historical moves continue after win")
                    expected = _other_color(expected)
            except Exception as exc:
                bad_records.append(f"{filename}: {type(exc).__name__}: {exc}")
    if bad_records:
        raise ValueError("historical log validation failed: " + "; ".join(bad_records[:5]))
    if len(candidates) < CALIBRATION_POSITIONS:
        raise ValueError(f"only {len(candidates)} candidate positions available")
    pool_size = len(candidates)

    # Freeze branching bins over the complete legal pool, then allocate across
    # version × phase × side × branch × tactical class in seeded round-robin order.
    counts = np.asarray([int(x["candidate_count"]) for x in candidates])
    q1, q2 = (int(v) for v in np.quantile(counts, [1 / 3, 2 / 3]))
    for item in candidates:
        n = int(item["candidate_count"])
        item["candidate_bin"] = "low" if n <= q1 else ("mid" if n <= q2 else "high")
        item["stratum"] = [item["source_version"], item["phase"], item["side_to_move"],
                           item["candidate_bin"], item["tactic_class"]]
    rng = random.Random(POSITION_SEED)
    buckets: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for item in candidates:
        buckets[tuple(item["stratum"])].append(item)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    selected: list[dict[str, Any]] = []
    used_games: dict[str, int] = defaultdict(int)
    ordered_keys = list(buckets)
    rng.shuffle(ordered_keys)
    while len(selected) < CALIBRATION_POSITIONS:
        advanced = False
        for key in ordered_keys:
            bucket = buckets[key]
            pick = next((row for row in bucket if used_games[row["source_game_id"]] < MAX_PER_GAME), None)
            if pick is None:
                continue
            bucket.remove(pick)
            selected.append(pick)
            used_games[pick["source_game_id"]] += 1
            advanced = True
            if len(selected) == CALIBRATION_POSITIONS:
                break
        if not advanced:
            break
    if len(selected) != CALIBRATION_POSITIONS:
        raise ValueError(f"stratified sampler produced {len(selected)} positions, expected 200")
    selected.sort(key=lambda x: x["position_sha256"])
    return (selected, pool_size) if return_pool_size else selected


def register_positions(root: str | Path = ROOT, *, force: bool = False) -> dict[str, Any]:
    root = Path(root).resolve()
    art = artifact_path(root)
    protocol = register_t3_protocol(root)
    path = art / "config/t3_positions.json"
    if path.exists() and not force:
        current = json.loads(path.read_text(encoding="utf-8"))
        return {"positions": len(current["positions"]), "sha256": current["schedule_sha256"], "reused": True}
    positions, candidate_pool_size = collect_historical_positions(root, return_pool_size=True)
    summary = {"by_source": {}, "by_phase": {}, "by_side": {}, "by_tactic": {}, "by_candidate_bin": {}}
    for position in positions:
        for key, value in (("by_source", position["source_version"]), ("by_phase", position["phase"]),
                           ("by_side", position["side_to_move"]), ("by_tactic", position["tactic_class"]),
                           ("by_candidate_bin", position["candidate_bin"])):
            summary[key][value] = summary[key].get(value, 0) + 1
    value = {"experiment_id": "wuziq-alphazero-g-v7-5-evaluation-calibration",
             "source_dirs": ["research/g_v7_1/results/games", f"{V72_COMMIT}:research/g_v7_2/e1/results/games",
                             "research/g_v7_4_e3/results/games"],
             "source_commits": {"V7.2": V72_COMMIT, "V7.3": V73_COMMIT},
             "v7_3_exact_records_available": False, "sampling_seed": POSITION_SEED,
             "positions_requested": CALIBRATION_POSITIONS, "candidate_pool_size": candidate_pool_size,
             "protocol_sha256": protocol["protocol_sha256"],
             "sample_summary": summary, "positions": positions}
    value["schedule_sha256"] = canonical_sha(positions)
    atomic_json(path, value)
    return {"positions": len(positions), "candidate_pool": candidate_pool_size,
            "sha256": value["schedule_sha256"], "sample_summary": summary, "reused": False}


def _rebuild_board(position: dict[str, Any]) -> GomokuBoard:
    board = GomokuBoard(BOARD_SIZE)
    expected = "B"
    for move in position["prefix_moves"]:
        color = str(move["player"])
        coord = (int(move["row"]), int(move["col"]))
        if color != expected or board.get(coord) is not None:
            raise ValueError(f"invalid prefix for {position['position_id']}")
        board.place_stone(color, coord)
        if board.check_victory(coord, color):
            raise ValueError("selected calibration prefix is terminal")
        expected = _other_color(expected)
    if expected != position["side_to_move"] or _board_hash(board) != position["position_sha256"]:
        raise ValueError(f"reconstructed state mismatch for {position['position_id']}")
    return board


def run_calibration(root: str | Path = ROOT, *, max_new_positions: int = 20) -> dict[str, Any]:
    root = Path(root).resolve()
    art = artifact_path(root)
    position_path = art / "config/t3_positions.json"
    if not position_path.exists():
        register_positions(root)
    schedule = json.loads(position_path.read_text(encoding="utf-8"))
    out_dir = art / "results/calibration/positions"
    out_dir.mkdir(parents=True, exist_ok=True)
    done = {p.stem for p in out_dir.glob("*.json")}
    pending = [p for p in schedule["positions"] if p["position_id"] not in done]
    for position in pending[:max_new_positions]:
        board = _rebuild_board(position)
        results = []
        for variant in VARIANTS:
            if variant.startswith("C@"):
                limit = 0.05 if variant == "C@50ms" else 0.2
                config = SearchConfig(max_depth=69, candidate_radius=2, time_limit_seconds=limit)
            else:
                budget = int(variant[3:])
                config = SearchConfig(max_depth=69, candidate_radius=2,
                                      time_limit_seconds=SAFETY_SECONDS, node_limit=budget)
            started_cpu, started_wall = time.process_time(), time.perf_counter()
            result = choose_move(board, position["side_to_move"], "C", config,
                                 POSITION_SEED + int(position["position_id"][:8], 16))
            fixed = variant.startswith("C-N")
            results.append({"variant": variant, "move": list(result.move), "root_value": int(result.root_value),
                            "nodes": int(result.nodes), "root_candidates": int(result.root_candidates),
                            "depth": int(result.completed_depth), "cutoffs": int(result.cutoffs),
                            "timed_out": bool(result.timed_out),
                            "node_budget_exhausted": bool(result.node_budget_exhausted),
                            "cpu_seconds": time.process_time() - started_cpu,
                            "wall_seconds": time.perf_counter() - started_wall,
                            "valid": not (fixed and result.timed_out)})
        atomic_json(out_dir / f"{position['position_id']}.json", {
            "experiment_id": "wuziq-alphazero-g-v7-5-evaluation-calibration",
            "position_id": position["position_id"], "position_sha256": position["position_sha256"],
            "source_game_id": position["source_game_id"], "source_version": position["source_version"],
            "variants": results, "completed": True,
        })
    return {"completed_positions": len(list(out_dir.glob("*.json"))),
            "planned_positions": CALIBRATION_POSITIONS,
            "new_positions_this_run": min(max_new_positions, len(pending)),
            "remaining": max(0, CALIBRATION_POSITIONS - len(list(out_dir.glob("*.json"))))}


def summarize_calibration(root: str | Path = ROOT) -> dict[str, Any]:
    root = Path(root).resolve()
    art = artifact_path(root)
    schedule = json.loads((art / "config/t3_positions.json").read_text(encoding="utf-8"))
    records = {p.stem: json.loads(p.read_text(encoding="utf-8"))
               for p in (art / "results/calibration/positions").glob("*.json")}
    if len(records) != CALIBRATION_POSITIONS:
        raise ValueError(f"expected {CALIBRATION_POSITIONS} calibrated positions, found {len(records)}")
    by_position = {p["position_id"]: p for p in schedule["positions"]}
    variant_rows: list[dict[str, Any]] = []
    indexed: dict[str, dict[str, dict[str, Any]]] = {}
    for position_id, record in records.items():
        indexed[position_id] = {row["variant"]: row for row in record["variants"]}
    for variant in VARIANTS:
        rows = [indexed[p][variant] for p in indexed]
        valid = [row for row in rows if row["valid"]]
        base = {position_id: mapping for position_id, mapping in indexed.items()}
        agreement: dict[str, float] = {}
        for comparator in ("C@50ms", "C@200ms"):
            pairs = [(mapping[variant]["move"] == mapping[comparator]["move"])
                     for mapping in base.values()
                     if mapping[variant]["valid"] and mapping[comparator]["valid"]]
            agreement[comparator.replace("@", "")] = float(np.mean(pairs)) if pairs else 0.0
        variant_rows.append({"variant": variant, "positions": len(rows), "valid_positions": len(valid),
                             "invalid_timeouts": len(rows) - len(valid),
                             "mean_nodes": float(np.mean([r["nodes"] for r in valid])) if valid else 0.0,
                             "median_nodes": float(np.median([r["nodes"] for r in valid])) if valid else 0.0,
                             "mean_depth": float(np.mean([r["depth"] for r in valid])) if valid else 0.0,
                             "median_depth": float(np.median([r["depth"] for r in valid])) if valid else 0.0,
                             "depth_distribution": {str(d): sum(r["depth"] == d for r in valid) for d in range(70)},
                             "mean_root_candidates": float(np.mean([r["root_candidates"] for r in valid])) if valid else 0.0,
                             "mean_cpu_seconds": float(np.mean([r["cpu_seconds"] for r in valid])) if valid else 0.0,
                             "median_cpu_seconds": float(np.median([r["cpu_seconds"] for r in valid])) if valid else 0.0,
                             "mean_wall_seconds": float(np.mean([r["wall_seconds"] for r in valid])) if valid else 0.0,
                             "timeout_fraction": float(np.mean([r["timed_out"] for r in rows])) if rows else 0.0,
                             "agreement_C50": agreement["C50ms"], "agreement_C200": agreement["C200ms"]})
    # Rule was frozen in config/t3_protocol.json before the first T3 result.
    by_name = {row["variant"]: row for row in variant_rows}
    def score(node_budget: int, target: str) -> float:
        row = by_name[f"C-N{node_budget}"]
        time_row = by_name[target]
        agreement_key = "agreement_C50" if target == "C@50ms" else "agreement_C200"
        return abs(row["mean_depth"] - time_row["mean_depth"]) + 0.5 * (1.0 - row[agreement_key])
    low = min((300, 600), key=lambda n: (score(n, "C@50ms"), n))
    high = min((1500, 3000), key=lambda n: (score(n, "C@200ms"), n))
    selection = {"low_node_budget": low, "low_target": "C@50ms", "low_score": score(low, "C@50ms"),
                 "high_node_budget": high, "high_target": "C@200ms", "high_score": score(high, "C@200ms"),
                 "selection_rule": "minimize |mean completed depth difference| + 0.5*(1 - move agreement); low from N300/N600, high from N1500/N3000; lower nodes break ties. Frozen before final three-source calibration, after a preserved exploratory two-source pilot.",
                 "protocol_sha256": json.loads((art / "config/t3_protocol.json").read_text(encoding="utf-8"))["protocol_sha256"]}
    historical: dict[tuple[str, float], list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for position in schedule["positions"]:
        source = position.get("source_search")
        if source and source.get("algorithm") == "Alpha-Beta":
            limit = float(source.get("configured_time_limit_seconds", 0) or 0)
            if limit > 0:
                variant = "C@50ms" if limit <= 0.05 else "C@200ms"
                current_same_state = indexed[position["position_id"]][variant]
                if current_same_state["valid"]:
                    historical[(str(position["source_version"]), limit)].append((source, current_same_state))
    historical_rows = []
    for (version, limit), rows in sorted(historical.items()):
        historical_rows.append({"version": version, "time_limit_seconds": limit,
                                "matched_positions": len(rows),
                                "historical_mean_depth": float(np.mean([h.get("search_depth", 0) for h, _ in rows])),
                                "historical_mean_nodes": float(np.mean([h.get("search_nodes", 0) for h, _ in rows])),
                                "historical_mean_cpu_seconds": float(np.mean([h.get("cpu_seconds", 0) for h, _ in rows])),
                                "historical_timeout_fraction": float(np.mean([bool(h.get("timed_out")) for h, _ in rows])),
                                "current_same_state_mean_depth": float(np.mean([c["depth"] for _, c in rows])),
                                "current_same_state_mean_nodes": float(np.mean([c["nodes"] for _, c in rows])),
                                "current_same_state_mean_cpu_seconds": float(np.mean([c["cpu_seconds"] for _, c in rows])),
                                "depth_difference": float(np.mean([c["depth"] - h.get("search_depth", 0) for h, c in rows])),
                                "node_difference": float(np.mean([c["nodes"] - h.get("search_nodes", 0) for h, c in rows])),
                                "current_same_state_timeout_fraction": float(np.mean([bool(c["timed_out"]) for _, c in rows]))})
    result = {"experiment_id": "wuziq-alphazero-g-v7-5-evaluation-calibration",
              "positions": len(records), "position_schedule_sha256": schedule["schedule_sha256"],
              "variant_summary": variant_rows, "selection": selection,
              "historical_same_position_search": historical_rows,
              "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    atomic_json(art / "results/calibration/summary.json", result)
    atomic_json(art / "results/calibration/selection.json", selection)
    return result
