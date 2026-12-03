#!/usr/bin/env python3
"""Resume V7.3 in 40-game chunks and emit immutable rolling snapshots."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
runtime_site = Path("/opt/codex/runtimes/codex-primary-runtime/dependencies/python/lib/python3.12/site-packages")
if runtime_site.is_dir():
    sys.path.append(str(runtime_site))

if hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity"):
    allowed = sorted(os.sched_getaffinity(0))
    if allowed:
        os.sched_setaffinity(0, set(allowed[:2]))

from src.research.alphazero_g import v7_3_serial_vs_parallel as v73


def emit(kind: str, value: dict) -> None:
    print(f"V73_{kind} " + json.dumps(value, ensure_ascii=False, sort_keys=True), flush=True)


def main() -> None:
    progress_path = ROOT / v73.ARTIFACT / "results/progress.json"
    initial = json.loads(progress_path.read_text(encoding="utf-8"))
    if initial["completed_games"] and initial["completed_games"] < v73.PLANNED_GAMES:
        label = f"rolling_G{int(initial['completed_games']):05d}"
        existing = ROOT / v73.ARTIFACT / "recovery/snapshots" / f"{label}.zip"
        snapshot = ({"path": str(existing), "sha256": v73.sha_file(existing), "bytes": existing.stat().st_size,
                     "completed_games": initial["completed_games"], "full": False}
                    if existing.is_file() else v73.create_snapshot(label=label))
        emit("BACKUP", snapshot | {"label": label})
    while True:
        before = json.loads(progress_path.read_text(encoding="utf-8"))["completed_games"]
        if before >= v73.PLANNED_GAMES:
            break
        batch = v73.run_batch(max_new_games=40)
        after = int(batch["completed_games"])
        if after <= before:
            raise RuntimeError(f"no forward progress: {before} -> {after}")
        emit("PROGRESS", batch | {"batch_start_games": before})
        label = f"rolling_G{after:05d}"
        snapshot = v73.create_snapshot(label=label)
        emit("BACKUP", snapshot | {"label": label})
    emit("DONE", {"completed_games": json.loads(progress_path.read_text(encoding="utf-8"))["completed_games"]})


if __name__ == "__main__":
    main()
