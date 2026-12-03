#!/usr/bin/env python3
"""Run or resume the frozen-model V7.3 evaluation."""
from __future__ import annotations

import argparse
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "preflight", "batch", "audit", "report", "snapshot", "bundle"))
    parser.add_argument("--games", type=int, default=40, help="maximum new matches in one resumable batch")
    parser.add_argument("--label", default="")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--cores", type=int, default=2, help="restrict evaluation to the first N CPUs in the allowed affinity set")
    args = parser.parse_args()
    if args.cores < 1:
        parser.error("--cores must be positive")
    if hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity"):
        available = sorted(os.sched_getaffinity(0))
        if available:
            os.sched_setaffinity(0, set(available[:args.cores]))
    from src.research.alphazero_g import v7_3_serial_vs_parallel as v73
    actions = {
        "prepare": lambda: v73.prepare(),
        "preflight": lambda: v73.run_preflight(),
        "batch": lambda: v73.run_batch(max_new_games=args.games),
        "audit": lambda: v73.audit(),
        "report": lambda: v73.write_report(),
        "snapshot": lambda: v73.create_snapshot(label=args.label or "rolling-manual", full=args.full),
        "bundle": lambda: v73.create_input_bundle(),
    }
    result = actions[args.command]()
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
