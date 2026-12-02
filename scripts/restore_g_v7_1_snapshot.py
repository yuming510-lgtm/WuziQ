#!/usr/bin/env python3
"""Restore and verify a V7.1 snapshot into an empty directory."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.research.alphazero_g.v7_1_growth import restore_snapshot_archive


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(restore_snapshot_archive(args.archive, args.destination), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
