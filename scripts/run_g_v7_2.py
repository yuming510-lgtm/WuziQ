#!/usr/bin/env python3
"""Run or resume WuziQ V7.2 sensitivity experiments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.research.alphazero_g import v7_2_sensitivity as v72


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--prepare", action="store_true")
    actions.add_argument("--preflight", action="store_true")
    actions.add_argument("--train-batch", type=int, metavar="GAMES_PER_ARM")
    actions.add_argument("--advance-arm", action="store_true",
                         help="recover a lagging arm to the other arm's saved game count")
    actions.add_argument("--e1-batch", type=int, metavar="GAMES")
    actions.add_argument("--e2-batch", type=int, metavar="GAMES")
    actions.add_argument("--stage-eval", action="store_true")
    actions.add_argument("--snapshot", metavar="LABEL")
    actions.add_argument("--audit", action="store_true")
    actions.add_argument("--summarize", action="store_true")
    actions.add_argument("--report", action="store_true")
    actions.add_argument("--restore", nargs=2, metavar=("ARCHIVE", "EMPTY_DESTINATION"))
    parser.add_argument("--snapshot-kind", choices=("rolling", "milestone", "final", "initial"), default="rolling")
    parser.add_argument("--arm")
    parser.add_argument("--games", type=int)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--root", type=Path, default=v72.ROOT)
    parser.add_argument("--g30-state", type=Path)
    parser.add_argument("--g30-model", type=Path)
    parser.add_argument("--g35-state", type=Path)
    parser.add_argument("--g35-model", type=Path)
    args = parser.parse_args()

    if args.prepare:
        result = v72.prepare_experiment(args.root, g30_state=args.g30_state,
            g30_model=args.g30_model, g35_state=args.g35_state, g35_model=args.g35_model)
    elif args.preflight:
        result = v72.run_preflight(args.root)
    elif args.train_batch is not None:
        result = v72.train_batch(args.root, games_per_arm=args.train_batch)
    elif args.advance_arm:
        if not args.arm or args.games is None:
            parser.error("--advance-arm requires --arm and --games")
        result = v72.advance_arm_to(args.root, arm=args.arm, target_games=args.games)
    elif args.e1_batch is not None:
        result = v72.run_e1_batch(args.root, max_new_games=args.e1_batch)
    elif args.e2_batch is not None:
        result = v72.run_e2_batch(args.root, max_new_games=args.e2_batch)
    elif args.stage_eval:
        if not args.arm or args.games is None:
            parser.error("--stage-eval requires --arm and --games")
        result = v72.run_stage_evaluation(args.root, arm=args.arm, games=args.games, pairs=args.pairs)
    elif args.snapshot:
        result = v72.create_snapshot(args.root, label=args.snapshot, kind=args.snapshot_kind)
    elif args.audit:
        result = v72.audit(args.root)
    elif args.summarize:
        result = v72.summarize(args.root)
    elif args.report:
        result = v72.write_report(args.root)
    else:
        result = v72.restore_snapshot_archive(args.restore[0], args.restore[1])
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
