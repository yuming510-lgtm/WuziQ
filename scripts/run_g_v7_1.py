#!/usr/bin/env python3
"""Resumable V7.1 frozen-model tournament runner."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.research.alphazero_g import v7_1_growth as v7


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--batch", type=int, metavar="GAMES")
    group.add_argument("--audit", action="store_true")
    group.add_argument("--report", action="store_true")
    group.add_argument("--snapshot", metavar="LABEL")
    parser.add_argument("--root", type=Path, default=v7.ROOT)
    args = parser.parse_args()

    if args.prepare:
        result = v7.prepare_experiment(args.root)
    elif args.preflight:
        result = v7.run_preflight(args.root)
    elif args.batch is not None:
        result = v7.run_batch(args.root, max_new_games=args.batch)
    elif args.audit:
        result = v7.audit(args.root)
    elif args.report:
        result = v7.report(args.root)
    else:
        result = v7.create_snapshot(args.root, label=args.snapshot)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
