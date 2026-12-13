"""V7.6 fixed-node reconstruction of the serial CNN growth curve.

This module orchestrates the frozen V7.5 evaluator only. It does not train or
modify weights. Each condition is resumable through the V7.5 per-game atomic
writer; V7.5 G5K/G30K games can be imported after provenance checks.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import tempfile
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import v7_5_benchmark as benchmark
from . import v7_5_calibration as calibration

ROOT = Path(__file__).resolve().parents[3]
ARTIFACT = Path("research/g_v7_6_fixed_node_growth")
EXPERIMENT_ID = "wuziq-alphazero-g-v7-6-fixed-node-growth"
MODE_BUDGET = {"N300": 300, "N1500": 1500}
MODEL_GAMES = (5000, 8000, 10000, 12000, 16000, 20000,
               25000, 30000, 35000, 40000, 45000, 50000)
SOURCE_V68 = "ed7890e61034455c19b2c3bb37d6c6f3b7c8df6a"
SOURCE_V69 = "ee21194909002628318f7b0bb546aec63e8936d0"
BASE_V75 = "7f99647e6bb789c905a07aedece282ff92dff409"
DRIVE_FOLDER_ID = "1pahX3xcA4kuHv3v6qfINpJQEw9oz5TLP"


def sha_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def artifact_path(root: Path = ROOT) -> Path:
    return Path(root).resolve() / ARTIFACT


def _cpu_training_seconds(root: Path, games: int) -> float:
    """Reconcile recorded cumulative CPU from V6.7/V6.9 stage ledgers."""
    v68 = json.loads((root / "research/g_v6_8/config/model_manifest.json").read_text())
    v71 = json.loads((root / "research/g_v7_1/config/model_manifest.json").read_text())
    by_games_68 = {m["games"]: m for m in v68["models"]}
    by_games_71 = {m["games"]: m for m in v71["models"]}
    v67reg = json.loads((root / "research/g_v6_7/config/registration.json").read_text())
    v67stage = json.loads((root / "research/g_v6_7/results/stage_metrics.json").read_text())["stages"]
    v69stage = json.loads((root / "research/g_v6_9/results/stage_metrics.json").read_text())["stages"]
    if games == 5000:
        return float(json.loads((root / "research/g_v6_7/results/historical_g5000_cpu_baseline.json").read_text())["cumulative_training_cpu_seconds"])
    if games == 8000:
        return float(v67reg["source_validation"]["cumulative_training_cpu_seconds"])
    if 10000 <= games <= 20000:
        stage = next(s for s in v67stage if s["games"] == games)
        return float(v67reg["source_validation"]["cumulative_training_cpu_seconds"] + stage["new_training_cpu_seconds"])
    if 25000 <= games <= 50000:
        stage = next(s for s in v69stage if s["games"] == games)
        base20 = _cpu_training_seconds(root, 20000)
        return float(base20 + stage["new_training_cpu_seconds"])
    raise ValueError(f"no recorded cumulative training CPU for G{games}")


def initialize(root: Path = ROOT) -> dict:
    root = Path(root).resolve()
    art = artifact_path(root)
    (art / "config").mkdir(parents=True, exist_ok=True)
    for d in ("results/runner", "results", "charts", "recovery"):
        (art / d).mkdir(parents=True, exist_ok=True)

    v68 = json.loads((root / "research/g_v6_8/config/model_manifest.json").read_text())
    v71 = json.loads((root / "research/g_v7_1/config/model_manifest.json").read_text())
    src68 = {m["games"]: m for m in v68["models"]}
    src71 = {m["games"]: m for m in v71["models"]}
    if v71.get("parallel_work_p6_models_included") is not False:
        raise ValueError("V7.1 provenance does not rule out parallel P6 models")
    models = []
    for games in MODEL_GAMES:
        source = src68[games] if games <= 20000 else src71[games]
        source_commit = SOURCE_V68 if games <= 20000 else SOURCE_V69
        model_path = source["path"]
        actual_sha = sha_file(root / model_path)
        if actual_sha != source["sha256"]:
            raise ValueError(f"G{games} checkpoint hash mismatch: {actual_sha}")
        cpu_seconds = _cpu_training_seconds(root, games)
        models.append({
            "model_id": f"G{games}", "label": f"G{games // 1000}K", "games": games,
            "architecture": "N1_CNN", "parameter_count": 131132,
            "board_size": 9, "n_in_row": 5, "simulations_per_move": 400,
            "training_states": int(source["environment_states"]),
            "optimizer_updates": int(source["optimizer_updates"]),
            "config_sha256": source["config_sha256"], "sha256": actual_sha,
            "path": model_path, "source_commit": source_commit,
            "source_manifest": "research/g_v6_8/config/model_manifest.json" if games <= 20000 else "research/g_v7_1/config/model_manifest.json",
            "source_phase": "原始串行 CNN; V6.8 历史阶段" if games <= 20000 else "V6.9 原始串行续训",
            "cumulative_training_cpu_seconds": cpu_seconds,
            "cumulative_training_cpu_hours": cpu_seconds / 3600,
            "drive_source_folder": "1bkakjo5fdhgELAzyuOohDE8wynVBY1fh" if games <= 20000 else "1Tk9gkA0MwzMMB6rueZB-IpFWLVrVx6Qq",
        })

    # Match the V7.5 supplied historical anchors exactly.
    v75_models = json.loads((root / "research/g_v7_5_calibration/config/model_manifest.json").read_text())["models"]
    for games, model_id in ((5000, "M1"), (30000, "M2")):
        anchor = next(m for m in v75_models if m["model_id"] == model_id)
        row = next(m for m in models if m["games"] == games)
        if row["sha256"] != anchor["model_sha256"]:
            raise ValueError(f"V7.5 reusable G{games} anchor does not match the historical checkpoint")

    standard_source = root / "research/g_v7_5_calibration/config/benchmark_standard.json"
    opening_source = root / "research/g_v7_5_calibration/config/opening_schedule.json"
    for name, src in (("benchmark_standard.json", standard_source), ("opening_schedule.json", opening_source)):
        dst = art / "config" / name
        if dst.exists() and dst.read_bytes() != src.read_bytes():
            raise ValueError(f"refusing to replace frozen V7.6 config: {dst}")
        if not dst.exists():
            shutil.copyfile(src, dst)
    standard = json.loads(standard_source.read_text())
    if standard["standard_id"] != "WuziQ-V7.5-C-fixed-node-v1":
        raise ValueError("unexpected V7.5 benchmark standard")

    manifest = {
        "experiment_id": EXPERIMENT_ID, "frozen": True, "training_performed": False,
        "base_commit": BASE_V75, "training_base_commit": SOURCE_V69,
        "model_family": "原始串行 N1_CNN only; excludes Work P6 and V7.4 E3 models",
        "models": models,
    }
    manifest_path = art / "config/model_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("existing model manifest differs from the registered checkpoint provenance")
    atomic_json(manifest_path, manifest)

    reg = {
        "experiment_id": EXPERIMENT_ID, "branch": "research/alphazero-g-v7-6-fixed-node-growth",
        "base_commit": BASE_V75, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "no_training_or_weight_changes": True, "planned_models": list(MODEL_GAMES),
        "benchmark_standard_id": standard["standard_id"],
        "benchmark_standard_sha256": sha_file(standard_source),
        "opening_schedule_sha256": sha_file(opening_source),
        "opening_pairs": 20, "games_per_condition": 40,
        "modes": {"N300": 300, "N1500": 1500},
        "reuse_policy": "Reuse only V7.5 fixed-node G5000/M1 and G30000/M2 records after replay and identity/config/opening/seed validation; 160 games total.",
        "planned_reused_games": 160, "planned_new_games": 800, "planned_total_games": 960,
        "drive_recovery_folder_id": DRIVE_FOLDER_ID,
        "drive_snapshot_policy": "after every 40 newly completed games or 2 cumulative CPU hours; upload/readback/hash/empty-restore validation before pruning; keep last two rolling plus final",
        "opening_source": "V7.5 frozen development schedule, same bytes and seed formula",
        "model_manifest_sha256": sha_file(manifest_path),
        "checkpoint_sources": {"G5000-G20000": "V6.8 source commit; same original serial CNN checkpoints", "G25000-G50000": "V6.9 serial source commit, carried by V7.1 manifest"},
        "statistics": "20 paired opening clusters; 10,000-replicate percentile cluster bootstrap; unadjusted exploratory model comparisons; score=(wins+draws/2)/40",
    }
    registration = art / "config/registration.json"
    if registration.exists() and json.loads(registration.read_text()) != reg:
        # Created time is the only value that may differ on a repeated init.
        old = json.loads(registration.read_text())
        reg["created_at_utc"] = old["created_at_utc"]
        if old != reg:
            raise ValueError("existing registration differs from the frozen study plan")
    atomic_json(registration, reg)

    # Validate the frozen evaluator, opening bytes, and every model load before play.
    benchmark.verify_standard(root)
    for m in models:
        spec = {"model_id": m["model_id"], "path": m["path"], "sha256": m["sha256"], "architecture": m["architecture"]}
        model = calibration._load_model(root, spec, {})
        parameter_count = sum(p.numel() for p in model.network.parameters())
        if parameter_count != m["parameter_count"]:
            raise ValueError(f"G{m['games']} architecture/parameter count mismatch")

    return {"models": len(models), "all_model_hashes_and_loads_valid": True,
            "benchmark_standard_sha256": reg["benchmark_standard_sha256"],
            "opening_schedule_sha256": reg["opening_schedule_sha256"]}


def model_spec(root: Path, model_id: str) -> dict:
    manifest = json.loads((artifact_path(root) / "config/model_manifest.json").read_text())
    return next(m for m in manifest["models"] if m["model_id"] == model_id)


def import_reused(root: Path = ROOT) -> dict:
    root = Path(root).resolve()
    art = artifact_path(root)
    schedule = json.loads((art / "config/opening_schedule.json").read_text())
    openings = schedule.get("opening_groups", schedule.get("openings"))[:20]
    ledger = []
    for model_id, source_model_id in (("G5000", "M1"), ("G30000", "M2")):
        model = model_spec(root, model_id)
        expected_opponent = {"N300": "C-N300", "N1500": "C-N1500"}
        for mode in ("N300", "N1500"):
            out = art / "results/runner" / f"{model_id}_{mode}"
            (out / "games").mkdir(parents=True, exist_ok=True)
            cases = benchmark.make_cases(model_id, [mode], len(openings))
            sources = benchmark.make_cases(source_model_id, [mode], len(openings))
            for case, source_case in zip(cases, sources):
                src = root / "research/g_v7_5_calibration/results/games" / f"{source_case['game_id']}.json"
                if not src.is_file():
                    raise FileNotFoundError(f"V7.5 reusable record missing: {src}")
                original_sha = sha_file(src)
                record = json.loads(src.read_text())
                if (record.get("candidate_model_sha256") != model["sha256"] or
                    record.get("candidate_games") != model["games"] or
                    record.get("opponent") != expected_opponent[mode] or
                    record.get("opening_index") != case["opening_index"] or
                    record.get("candidate_color") != case["color"] or
                    record.get("seed") != case["seed"] or record.get("opening") != openings[case["opening_index"]]["moves"] or
                    not record.get("valid_for_score")):
                    raise ValueError(f"V7.5 reusable-game identity/config mismatch: {src}")
                calibration.replay_game(record)
                copied = dict(record)
                copied["original_game_id"] = record["game_id"]
                copied["reused_from"] = {"experiment_id": record.get("experiment_id"),
                                          "game_id": record["game_id"],
                                          "relative_path": str(src.relative_to(root)),
                                          "source_record_sha256": original_sha,
                                          "source_commit": BASE_V75}
                copied["experiment_id"] = EXPERIMENT_ID
                copied["model_id"] = model_id
                copied["candidate"] = model_id
                copied["model_label"] = model["label"]
                copied["game_id"] = case["game_id"]
                dst = out / "games" / f"{case['game_id']}.json"
                if dst.exists():
                    existing = json.loads(dst.read_text())
                    if existing != copied:
                        raise ValueError(f"refusing to overwrite different reused record {dst}")
                else:
                    calibration.atomic_json(dst, copied)
                calibration.replay_game(copied)
                ledger.append({"model_id": model_id, "mode": mode, "opening_index": case["opening_index"],
                               "color": case["color"], "game_id": case["game_id"],
                               "source_game_id": source_case["game_id"], "source_path": str(src.relative_to(root)),
                               "source_sha256": original_sha, "reused": True})
            benchmark.run(root, model_path=root / model["path"], sha256=model["sha256"],
                          model_id=model_id, architecture=model["architecture"], adapter=None,
                          training_games=model["games"], opening_set="development", modes=[mode],
                          out=out, max_new_games=0)
    reuse_path = art / "results/reuse_ledger.json"
    atomic_json(reuse_path, {"source_experiment": "V7.5", "reused_games": len(ledger), "records": ledger})
    if len(ledger) != 160:
        raise ValueError(f"expected 160 reusable games, found {len(ledger)}")
    return {"reused_games": len(ledger), "g5000": 80, "g30000": 80}


def run_batch(root: Path, model_id: str, mode: str, max_new_games: int = 40) -> dict:
    root = Path(root).resolve()
    if mode not in MODE_BUDGET:
        raise ValueError(mode)
    model = model_spec(root, model_id)
    out = artifact_path(root) / "results/runner" / f"{model_id}_{mode}"
    result = benchmark.run(root, model_path=root / model["path"], sha256=model["sha256"],
                           model_id=model_id, architecture=model["architecture"], adapter=None,
                           training_games=model["games"], opening_set="development", modes=[mode],
                           out=out, max_new_games=max_new_games)
    # The frozen V7.5 match writer stamps its own study ID. Preserve that
    # provenance while assigning the wrapper output to the V7.6 evaluation.
    for path in (out / "games").glob("*.json"):
        record = json.loads(path.read_text())
        if record.get("experiment_id") == calibration.EXPERIMENT_ID:
            record["runner_origin_experiment_id"] = calibration.EXPERIMENT_ID
            record["experiment_id"] = EXPERIMENT_ID
            calibration.atomic_json(path, record)
    update_progress(root)
    return result


def preflight(root: Path = ROOT) -> dict:
    root = Path(root).resolve()
    art = artifact_path(root)
    rows = []
    for path in (root / "research/g_v7_5_calibration/results/games").glob("*.json"):
        row = json.loads(path.read_text())
        if row.get("phase") == "fixed" and row.get("model_id") in {"M1", "M2"} and row.get("opponent") in {"C-N300", "C-N1500"}:
            rows.append(row)
    perf = {}
    for opponent in ("C-N300", "C-N1500"):
        values = [float(r["total_cpu_seconds"]) for r in rows if r["opponent"] == opponent]
        if len(values) != 80:
            raise ValueError(f"preflight requires 80 eligible V7.5 anchor games for {opponent}; found {len(values)}")
        values.sort()
        perf[opponent] = {"sample_games": len(values), "mean_cpu_seconds": statistics.mean(values),
                          "median_cpu_seconds": statistics.median(values), "p90_cpu_seconds": values[math.ceil(.9*len(values))-1]}
    planned = {"C-N300": 400, "C-N1500": 400}
    optimistic = sum(perf[o]["median_cpu_seconds"] * n for o, n in planned.items()) / 3600
    central = sum(perf[o]["mean_cpu_seconds"] * n for o, n in planned.items()) / 3600
    conservative = sum(perf[o]["p90_cpu_seconds"] * n for o, n in planned.items()) / 3600 * 1.15
    cpu_max = Path("/sys/fs/cgroup/cpu.max")
    memory_max = Path("/sys/fs/cgroup/memory.max")
    resources = {"cpu_count_visible": os.cpu_count(), "cpu_model": platform.processor() or "see lscpu",
                 "cpu_quota": cpu_max.read_text().strip() if cpu_max.exists() else None,
                 "memory_limit_bytes": memory_max.read_text().strip() if memory_max.exists() else None,
                 "disk_free_bytes": shutil.disk_usage(root).free,
                 "python": platform.python_version(), "numpy": np.__version__}
    doc = {"historical_anchor": "V7.5 M1/M2 exact fixed-node records, same 20-opening protocol",
           "historical_performance": perf, "planned_new_games": 800,
           "forecast_cpu_hours": {"optimistic_median_per_game": optimistic,
                                  "central_mean_per_game": central,
                                  "conservative_p90_plus_15pct": conservative},
           "forecast_wall_hours_single_process": {"optimistic": optimistic,
                                                  "central": central,
                                                  "conservative": conservative},
           "resources": resources, "created_at_utc": datetime.now(timezone.utc).isoformat()}
    atomic_json(art / "results/preflight.json", doc)
    return doc


def all_records(root: Path = ROOT) -> list[dict]:
    files = sorted((artifact_path(root) / "results/runner").glob("*/games/*.json"))
    rows = []
    for path in files:
        record = json.loads(path.read_text())
        record["_source_path"] = str(path.relative_to(root))
        rows.append(record)
    return rows


def update_progress(root: Path = ROOT) -> dict:
    art = artifact_path(root)
    rows = all_records(root)
    progress = {"experiment_id": EXPERIMENT_ID, "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "valid_record_files": len(rows), "planned_total_games": 960,
                "new_games": sum(not bool(r.get("reused_from")) for r in rows),
                "reused_games": sum(bool(r.get("reused_from")) for r in rows),
                "by_model_mode": dict(Counter(f"{r.get('model_id')}:{r.get('opponent')}" for r in rows))}
    atomic_json(art / "results/progress.json", progress)
    return progress


def audit(root: Path = ROOT, require_complete: bool = False) -> dict:
    root = Path(root).resolve()
    art = artifact_path(root)
    benchmark.verify_standard(root)
    manifest = json.loads((art / "config/model_manifest.json").read_text())
    models = {m["model_id"]: m for m in manifest["models"]}
    schedule = json.loads((art / "config/opening_schedule.json").read_text())
    openings = schedule.get("opening_groups", schedule.get("openings"))[:20]
    seen: set[str] = set()
    pairs: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
    reuse_count = new_count = 0
    invalid = []
    rows = all_records(root)
    for row in rows:
        gid = row.get("game_id")
        if not gid or gid in seen:
            invalid.append({"game_id": gid, "error": "missing or duplicate unique game_id"})
            continue
        seen.add(gid)
        model = models.get(row.get("model_id"))
        if model is None:
            invalid.append({"game_id": gid, "error": "unknown model"})
            continue
        mode = {"C-N300": "N300", "C-N1500": "N1500"}.get(row.get("opponent"))
        if mode is None:
            invalid.append({"game_id": gid, "error": "unexpected opponent"})
            continue
        if (row.get("experiment_id") != EXPERIMENT_ID or row.get("candidate_model_sha256") != model["sha256"] or
            row.get("candidate_games") != model["games"] or row.get("board_size") != 9 or row.get("n_in_row") != 5 or
            row.get("candidate_config", {}).get("simulations") != 400 or
            row.get("candidate_config", {}).get("root_noise") is not False or
            row.get("candidate_config", {}).get("c_puct") != 5.0 or
            row.get("opening") != openings[int(row.get("opening_index", -1))]["moves"]):
            invalid.append({"game_id": gid, "error": "frozen model, rules, search or opening mismatch"})
            continue
        index = int(row["opening_index"])
        color = row.get("candidate_color")
        seed = calibration.SEED + index * 10000 + (0 if color == "B" else 1)
        if color not in {"B", "W"} or row.get("seed") != seed or not row.get("valid_for_score") or not row.get("completed"):
            invalid.append({"game_id": gid, "error": "seed, color, terminal, or validity mismatch"})
            continue
        if row.get("reused_from"):
            source = root / row["reused_from"]["relative_path"]
            if not source.is_file() or sha_file(source) != row["reused_from"]["source_record_sha256"]:
                invalid.append({"game_id": gid, "error": "reused source hash mismatch"})
                continue
            reuse_count += 1
        else:
            new_count += 1
        for move in row.get("moves", []):
            if move.get("algorithm") == "Alpha-Beta":
                budget = MODE_BUDGET[mode]
                if (move.get("max_depth") != 69 or move.get("candidate_radius") != 2 or
                    move.get("configured_node_limit") != budget or move.get("timed_out") or
                    move.get("search_nodes", 0) > budget):
                    invalid.append({"game_id": gid, "error": "fixed-node C move violates frozen protocol"})
                    break
        try:
            calibration.replay_game(row)
        except Exception as exc:
            invalid.append({"game_id": gid, "error": f"replay failed: {exc}"})
            continue
        pairs[(row["model_id"], mode, index)].append(row)

    missing = []
    expected = 960
    for model_id in models:
        for mode in MODE_BUDGET:
            for index in range(20):
                group = pairs.get((model_id, mode, index), [])
                colors = [r.get("candidate_color") for r in group]
                if len(group) != 2 or set(colors) != {"B", "W"}:
                    missing.append({"model_id": model_id, "mode": mode, "opening_index": index,
                                   "games": len(group), "colors": colors})
    if require_complete and (len(rows) != expected or missing or invalid):
        raise ValueError(f"completion audit failed: records={len(rows)} missing={len(missing)} invalid={len(invalid)}")
    audit_doc = {"experiment_id": EXPERIMENT_ID, "record_files": len(rows), "unique_game_ids": len(seen),
                 "new_games": new_count, "reused_games": reuse_count,
                 "expected_complete_games": expected, "missing_pair_count": len(missing),
                 "missing_pair_examples": missing[:12],
                 "invalid_records": invalid, "legal_replay_successes": len(rows) - len(invalid),
                 "complete": len(rows) == expected and not missing and not invalid}
    atomic_json(art / "results/audit.json", audit_doc)
    update_progress(root)
    return audit_doc


def _pair_scores(rows: list[dict], model_id: str, opponent: str) -> dict[int, float]:
    by_opening: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("model_id") == model_id and row.get("opponent") == opponent:
            by_opening[int(row["opening_index"])].append(row)
    return {i: float(np.mean([r["points"] for r in group])) for i, group in by_opening.items()
            if len(group) == 2 and {r["candidate_color"] for r in group} == {"B", "W"}}


def _ci_bounds(ci: Any) -> tuple[float, float] | None:
    """Normalize the V7.5 bootstrap helper's (low, high) tuple for JSON/CSV use."""
    if ci is None:
        return None
    if isinstance(ci, dict):
        return float(ci["low"]), float(ci["high"])
    return float(ci[0]), float(ci[1])


def _stats(rows: list[dict], model_id: str, mode: str) -> dict:
    opponent = {"N300": "C-N300", "N1500": "C-N1500"}[mode]
    subset = [r for r in rows if r.get("model_id") == model_id and r.get("opponent") == opponent]
    pair_scores = _pair_scores(rows, model_id, opponent)
    points = [float(r["points"]) for r in subset]
    black = [float(r["points"]) for r in subset if r["candidate_color"] == "B"]
    white = [float(r["points"]) for r in subset if r["candidate_color"] == "W"]
    candidate_moves = [m for r in subset for m in r.get("moves", []) if m.get("actor") == model_id]
    c_moves = [m for r in subset for m in r.get("moves", []) if m.get("algorithm") == "Alpha-Beta"]
    return {"model_id": model_id, "opponent": opponent, "games": len(subset),
            "wins": sum(p == 1 for p in points), "draws": sum(p == .5 for p in points),
            "losses": sum(p == 0 for p in points),
            "score_rate": float(np.mean(points)) if points else None,
            "paired_ci95": calibration._bootstrap_ci(list(pair_scores.values()), calibration.SEED + MODE_BUDGET[mode]) if len(pair_scores) >= 2 else None,
            "paired_opening_pairs": len(pair_scores),
            "black_score_rate": float(np.mean(black)) if black else None,
            "white_score_rate": float(np.mean(white)) if white else None,
            "mean_game_cpu_seconds": float(np.mean([r.get("total_cpu_seconds", 0) for r in subset])) if subset else None,
            "mean_candidate_cpu_seconds": float(np.mean([r.get("candidate_cpu_seconds", 0) for r in subset])) if subset else None,
            "mean_C_cpu_seconds": float(np.mean([r.get("opponent_cpu_seconds", 0) for r in subset])) if subset else None,
            "mean_candidate_search_depth": float(np.mean([m.get("search_depth", 0) for m in candidate_moves])) if candidate_moves else None,
            "mean_candidate_search_nodes": float(np.mean([m.get("search_nodes", 0) for m in candidate_moves])) if candidate_moves else None,
            "mean_C_search_depth": float(np.mean([m.get("search_depth", 0) for m in c_moves])) if c_moves else None,
            "mean_C_search_nodes": float(np.mean([m.get("search_nodes", 0) for m in c_moves])) if c_moves else None,
            "points_by_opening": {str(k): v for k, v in sorted(pair_scores.items())}}


def analyze(root: Path = ROOT) -> dict:
    root = Path(root).resolve()
    art = artifact_path(root)
    audit_doc = audit(root, require_complete=True)
    rows = all_records(root)
    manifest = json.loads((art / "config/model_manifest.json").read_text())
    models = manifest["models"]
    summary = []
    for m in models:
        model_id = m["model_id"]
        by_mode = {mode: _stats(rows, model_id, mode) for mode in MODE_BUDGET}
        composite_opening = {}
        for i in range(20):
            values = []
            for mode in MODE_BUDGET:
                opp = {"N300": "C-N300", "N1500": "C-N1500"}[mode]
                pair = _pair_scores(rows, model_id, opp)
                if i in pair:
                    values.append(pair[i])
            if len(values) == 2:
                composite_opening[i] = float(np.mean(values))
        comp = float(np.mean(list(composite_opening.values()))) if composite_opening else None
        summary.append({"model_id": model_id, "games": m["games"], "training_states": m["training_states"],
                        "training_cpu_hours": m["cumulative_training_cpu_hours"],
                        "N300": by_mode["N300"], "N1500": by_mode["N1500"],
                        "equal_weight_composite_score_rate": comp,
                        "composite_opening_scores": composite_opening,
                        "composite_ci95": calibration._bootstrap_ci(list(composite_opening.values()), calibration.SEED + 7600) if len(composite_opening) >= 2 else None})

    base = next(s for s in summary if s["model_id"] == "G30000")
    deltas = []
    for s in summary:
        item = {"model_id": s["model_id"], "games": s["games"]}
        for mode in MODE_BUDGET:
            a, b = s[mode]["points_by_opening"], base[mode]["points_by_opening"]
            diffs = [float(a[str(i)] - b[str(i)]) for i in range(20)]
            ci = calibration._bootstrap_ci(diffs, calibration.SEED + MODE_BUDGET[mode] + s["games"])
            item[mode] = {"paired_score_delta_vs_G30000": float(np.mean(diffs)), "paired_ci95": ci}
        diffs = [float(s["composite_opening_scores"][i] - base["composite_opening_scores"][i]) for i in range(20)]
        item["composite"] = {"paired_score_delta_vs_G30000": float(np.mean(diffs)),
                              "paired_ci95": calibration._bootstrap_ci(diffs, calibration.SEED + 7601 + s["games"])}
        deltas.append(item)

    result = {"experiment_id": EXPERIMENT_ID, "complete": True, "audit": audit_doc,
              "models": summary, "paired_deltas_vs_G30000": deltas,
              "multiple_comparisons": "未作多重比较校正，所有差异区间均为探索性描述区间。",
              "created_at_utc": datetime.now(timezone.utc).isoformat()}
    atomic_json(art / "results/summary.json", result)
    _write_csv(art / "results/summary.csv", summary)
    _write_csv(art / "results/paired_deltas_vs_G30000.csv", deltas)
    make_charts(root, result)
    return result


def _write_csv(path: Path, rows: list[dict]) -> None:
    flat = []
    for row in rows:
        if "equal_weight_composite_score_rate" in row:
            for mode in ("N300", "N1500"):
                stats = row[mode]
                flat.append({"model_id": row["model_id"], "games": row["games"], "mode": mode,
                             "record_games": stats["games"], "wins": stats["wins"], "draws": stats["draws"],
                             "losses": stats["losses"], "score_rate": stats["score_rate"],
                             "ci95_low": _ci_bounds(stats["paired_ci95"])[0] if stats["paired_ci95"] else None,
                             "ci95_high": _ci_bounds(stats["paired_ci95"])[1] if stats["paired_ci95"] else None,
                             "black_score_rate": stats["black_score_rate"], "white_score_rate": stats["white_score_rate"],
                             "mean_candidate_cpu_seconds": stats["mean_candidate_cpu_seconds"],
                             "mean_C_cpu_seconds": stats["mean_C_cpu_seconds"],
                             "mean_candidate_search_depth": stats["mean_candidate_search_depth"],
                             "mean_C_search_depth": stats["mean_C_search_depth"],
                             "mean_C_search_nodes": stats["mean_C_search_nodes"],
                             "equal_weight_composite": row["equal_weight_composite_score_rate"],
                             "composite_ci95_low": _ci_bounds(row["composite_ci95"])[0] if row["composite_ci95"] else None,
                             "composite_ci95_high": _ci_bounds(row["composite_ci95"])[1] if row["composite_ci95"] else None})
        elif isinstance(row.get("N300"), dict) and "paired_score_delta_vs_G30000" in row["N300"]:
            for mode in ("N300", "N1500", "composite"):
                value = row[mode]
                ci = _ci_bounds(value["paired_ci95"])
                flat.append({"model_id": row["model_id"], "games": row["games"], "comparison": mode,
                             "paired_score_delta_vs_G30000": value["paired_score_delta_vs_G30000"],
                             "ci95_low": ci[0] if ci else None, "ci95_high": ci[1] if ci else None})
        else:
            flat.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not flat:
        return
    fields = list(dict.fromkeys(k for row in flat for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(flat)


def _historical_time_rows(root: Path) -> list[dict]:
    # V7.1 has one normalized JSON summary for every checkpoint/opponent.
    # Prefer it over V6.8's partial CSV so each checkpoint appears exactly once.
    result: list[dict] = []
    summary_dir = root / "research/g_v7_1/results/summaries"
    for path in sorted(summary_dir.glob("G*_C*ms.json")):
        try:
            row = json.loads(path.read_text())
            opponent = str(row["opponent"])
            if opponent not in {"C@50ms", "C@200ms"}:
                continue
            result.append({"games": int(row["candidate_games"]), "opponent": opponent,
                           "score_rate": float(row["score_rate"]), "source": str(path.relative_to(root)),
                           "games_played": int(row.get("games", 0))})
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            continue

    # Fall back to V6.8 rows only when the corresponding V7.1 summary is absent.
    seen = {(r["games"], r["opponent"]) for r in result}
    path = root / "research/g_v6_8/results/scores.csv"
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                try:
                    games = int(float(row.get("games", row.get("training_games", 0))))
                    opponent = str(row.get("opponent", ""))
                    if opponent not in {"C@50ms", "C@200ms"} or (games, opponent) in seen:
                        continue
                    result.append({"games": games, "opponent": opponent, "score_rate": float(row["score_rate"]),
                                   "source": "research/g_v6_8/results/scores.csv",
                                   "games_played": int(float(row.get("games_played", 0)))})
                except (TypeError, ValueError, KeyError):
                    continue
    return result


def make_charts(root: Path, result: dict) -> None:
    art = artifact_path(root)
    font = "Noto Sans CJK SC"
    plt.rcParams["font.sans-serif"] = [font, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    models = result["models"]
    x = [m["games"] / 1000 for m in models]
    labels = [f"{int(v)}K" if v.is_integer() else f"{v:g}K" for v in x]
    for mode, name, color in (("N300", "C-N300", "#2463a6"), ("N1500", "C-N1500", "#b34d26")):
        fig, ax = plt.subplots(figsize=(10, 5.8))
        y = [m[mode]["score_rate"] * 100 for m in models]
        lo = [_ci_bounds(m[mode]["paired_ci95"])[0] * 100 for m in models]
        hi = [_ci_bounds(m[mode]["paired_ci95"])[1] * 100 for m in models]
        ax.plot(x, y, marker="o", label=name, color=color)
        ax.fill_between(x, lo, hi, color=color, alpha=.12)
        ax.set(title=f"固定节点 {name} 棋力成长", xlabel="累计自我对弈训练局数（千局）", ylabel="得分率（%）", ylim=(0, 100))
        ax.set_xticks(x, labels)
        ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
        fig.savefig(art / f"charts/{mode.lower()}_growth.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.8))
    y = [m["equal_weight_composite_score_rate"] * 100 for m in models]
    lo = [_ci_bounds(m["composite_ci95"])[0] * 100 for m in models]
    hi = [_ci_bounds(m["composite_ci95"])[1] * 100 for m in models]
    ax.plot(x, y, marker="o", color="#3d7b4a")
    ax.fill_between(x, lo, hi, color="#3d7b4a", alpha=.15)
    ax.set(title="N300 / N1500 等权综合得分率", xlabel="累计自我对弈训练局数（千局）", ylabel="得分率（%）", ylim=(0, 100))
    ax.set_xticks(x, labels); ax.grid(alpha=.25); fig.tight_layout()
    fig.savefig(art / "charts/composite_growth.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.8))
    for mode, name, color in (("N300", "C-N300", "#2463a6"), ("N1500", "C-N1500", "#b34d26")):
        ax.plot(x, [m[mode]["score_rate"] * 100 for m in models], marker="o", label=name, color=color)
    ax.set(title="N300 / N1500 等权综合参照", xlabel="累计自我对弈训练局数（千局）", ylabel="得分率（%）", ylim=(0, 100))
    ax.set_xticks(x, labels); ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(art / "charts/both_fixed_node_growth.png", dpi=160); plt.close(fig)

    historical = _historical_time_rows(root)
    fig, ax = plt.subplots(figsize=(10, 5.8))
    for opponent, color in (("C@50ms", "#8055a0"), ("C@200ms", "#bf8b24")):
        points = sorted((r["games"] / 1000, r["score_rate"] * 100) for r in historical if r["opponent"] == opponent)
        if points:
            ax.plot([p[0] for p in points], [p[1] for p in points], marker="x", linestyle="--", label=f"历史 {opponent}", color=color)
    for mode, name, color in (("N300", "固定 C-N300", "#2463a6"), ("N1500", "固定 C-N1500", "#b34d26")):
        ax.plot(x, [m[mode]["score_rate"] * 100 for m in models], marker="o", label=name, color=color)
    ax.set(title="历史限时成绩与固定节点成绩（不同对手指标）", xlabel="累计训练局数（千局）", ylabel="得分率（%）", ylim=(0, 100))
    ax.set_xticks(x, labels); ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(art / "charts/timed_vs_fixed_history.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.8))
    ax.plot([m["cumulative_training_cpu_hours"] for m in json.loads((art / "config/model_manifest.json").read_text())["models"]],
            y, marker="o", color="#305d74")
    ax.set(title="训练累计 CPU 投入与固定节点综合成绩", xlabel="训练累计 CPU 小时（历史记录）", ylabel="N300/N1500 等权得分率（%）")
    ax.grid(alpha=.25); fig.tight_layout()
    fig.savefig(art / "charts/training_cpu_vs_score.png", dpi=160); plt.close(fig)

    # Same-opening gain/loss relative to the registered historical G30K champion.
    fig, ax = plt.subplots(figsize=(10, 5.8))
    for mode, name, color in (("N300", "C-N300", "#2463a6"), ("N1500", "C-N1500", "#b34d26")):
        base = next(m for m in models if m["model_id"] == "G30000")[mode]["score_rate"]
        ax.plot(x, [(m[mode]["score_rate"] - base) * 100 for m in models], marker="o", label=name, color=color)
    ax.axhline(0, color="black", linewidth=.8)
    ax.set(title="同开局相对 G30K 的得分率差", xlabel="累计训练局数（千局）", ylabel="得分率差（百分点）")
    ax.set_xticks(x, labels); ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(art / "charts/paired_delta_vs_g30k.png", dpi=160); plt.close(fig)


def build_snapshot(root: Path = ROOT, output: Path | None = None) -> dict:
    root = Path(root).resolve()
    art = artifact_path(root)
    audit_doc = audit(root, require_complete=False)
    paths: set[Path] = set()
    for directory in (art / "config", art / "results", art / "charts"):
        paths.update(p for p in directory.rglob("*") if p.is_file())
    for relative in (ARTIFACT / "README.md", ARTIFACT / "REPORT.md",
                     "src/research/alphazero_g/v7_6_report.py"):
        p = root / relative
        if p.is_file():
            paths.add(p)
    for relative in (
        "results/reuse_ledger.json", "results/progress.json", "results/audit.json",
        "src/research/alphazero_g/v7_6_growth.py", "src/research/alphazero_g/v7_5_benchmark.py",
        "src/research/alphazero_g/v7_5_calibration.py", "src/research/alphazero_g/v7_4_e3_network.py",
        "src/research/alphazero_g/v5_reference.py", "src/ai.py", "src/gomoku.py",
        "third_party/AlphaZero_Gomoku/game.py", "third_party/AlphaZero_Gomoku/mcts_alphaZero.py",
        "third_party/AlphaZero_Gomoku/policy_value_net_pytorch.py",
        "research/g_v7_5_calibration/config/benchmark_standard.json",
        "research/g_v7_5_calibration/config/opening_schedule.json",
        "research/g_v7_5_calibration/config/reserve_blind_openings.json",
    ):
        p = root / relative
        if p.is_file(): paths.add(p)
    models = json.loads((art / "config/model_manifest.json").read_text())["models"]
    for model in models:
        model_path = root / model["path"]
        if not model_path.is_file() or sha_file(model_path) != model["sha256"]:
            raise ValueError(f"refusing to snapshot missing or changed checkpoint: {model['model_id']}")
        paths.add(model_path)
    for row in all_records(root):
        if row.get("reused_from"):
            paths.add(root / row["reused_from"]["relative_path"])
    table = [{"path": str(p.relative_to(root)), "sha256": sha_file(p), "size": p.stat().st_size}
             for p in sorted(paths)]
    snapshot_manifest = {"experiment_id": EXPERIMENT_ID, "base_commit": BASE_V75,
                         "completed_record_files": audit_doc["record_files"],
                         "completed_new_games": audit_doc["new_games"],
                         "reused_games": audit_doc["reused_games"],
                         "model_recovery": [{"model_id": m["model_id"], "path": m["path"],
                                             "sha256": m["sha256"], "source_commit": m["source_commit"]}
                                            for m in models],
                         "files": table, "created_at_utc": datetime.now(timezone.utc).isoformat()}
    manifest_path = art / "recovery/snapshot_manifest.json"
    atomic_json(manifest_path, snapshot_manifest)
    if output is None:
        output = Path(tempfile.gettempdir()) / "v7_6_recovery_snapshot.zip"
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(paths | {manifest_path}):
            z.write(p, p.relative_to(root))
    return {"path": str(output), "sha256": sha_file(output), "bytes": output.stat().st_size,
            "manifest_files": len(table), "record_files": audit_doc["record_files"],
            "new_games": audit_doc["new_games"], "reused_games": audit_doc["reused_games"]}


def validate_snapshot(extracted_root: Path) -> dict:
    extracted_root = Path(extracted_root).resolve()
    manifest_path = extracted_root / ARTIFACT / "recovery/snapshot_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    checked = 0
    for item in manifest["files"]:
        p = extracted_root / item["path"]
        if not p.is_file() or p.stat().st_size != item["size"] or sha_file(p) != item["sha256"]:
            raise ValueError(f"snapshot file missing/hash mismatch: {item['path']}")
        checked += 1
    benchmark.verify_standard(extracted_root)
    audit_doc = audit(extracted_root, require_complete=False)
    if audit_doc["record_files"] != manifest["completed_record_files"]:
        raise ValueError("snapshot replay record count differs from its manifest")
    return {"restored_files_verified": checked, "record_files_replayed": audit_doc["record_files"],
            "reused_games": audit_doc["reused_games"], "new_games": audit_doc["new_games"],
            "restoration_valid": True}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("init")
    sub.add_parser("import-reused")
    sub.add_parser("preflight")
    runp = sub.add_parser("run")
    runp.add_argument("--model", required=True, choices=[f"G{x}" for x in MODEL_GAMES])
    runp.add_argument("--mode", required=True, choices=list(MODE_BUDGET))
    runp.add_argument("--max-new-games", type=int, default=40)
    auditp = sub.add_parser("audit")
    auditp.add_argument("--require-complete", action="store_true")
    sn = sub.add_parser("snapshot")
    sn.add_argument("--output", type=Path)
    val = sub.add_parser("validate-snapshot")
    val.add_argument("--root", type=Path, required=True)
    sub.add_parser("analyze")
    args = p.parse_args()
    if args.command == "init": result = initialize()
    elif args.command == "import-reused": result = import_reused()
    elif args.command == "preflight": result = preflight()
    elif args.command == "run": result = run_batch(ROOT, args.model, args.mode, args.max_new_games)
    elif args.command == "audit": result = audit(ROOT, args.require_complete)
    elif args.command == "snapshot": result = build_snapshot(ROOT, args.output)
    elif args.command == "validate-snapshot": result = validate_snapshot(args.root)
    elif args.command == "analyze": result = analyze()
    else: raise AssertionError(args.command)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
