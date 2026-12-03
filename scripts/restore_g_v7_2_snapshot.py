#!/usr/bin/env python3
"""Restore and validate a V7.2 snapshot into an empty directory."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.research.alphazero_g.v7_2_sensitivity import restore_snapshot_archive


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("empty_destination")
    args = parser.parse_args()
    print(json.dumps(restore_snapshot_archive(args.archive, args.empty_destination),
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
