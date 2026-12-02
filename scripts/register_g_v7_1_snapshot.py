#!/usr/bin/env python3
"""Register a Drive snapshot only after external download/restore validation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.research.alphazero_g.v7_1_growth import register_snapshot


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path, help="JSON row with Drive ID, hashes, and restore result")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(register_snapshot(args.root, json.loads(args.metadata.read_text(encoding="utf-8"))),
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
