"""Create the unused, independent V7.5 benchmark holdout opening pool."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.research.alphazero_g import v5_evaluation as v5
from src.research.alphazero_g import v6_8_tournament as historical
from src.research.alphazero_g.v7_5_calibration import ARTIFACT, ROOT, atomic_json


def _position_key(moves: list[dict]) -> str:
    """Ignore move ordering within each color and canonicalize rotations/reflections."""
    return repr(min(tuple(sorted((str(m["player"]), *v5._d4((int(m["row"]), int(m["col"])), 9, t))
                                for m in moves)) for t in range(8)))


def create(root: Path = ROOT) -> dict:
    root = Path(root).resolve()
    destination = root / ARTIFACT / "config/reserve_blind_openings.json"
    if destination.exists():
        return json.loads(destination.read_text(encoding="utf-8"))
    seen_files: set[Path] = set()
    keys: set[str] = set()
    failures = []
    parsed = 0
    scan_roots = sorted({root, *(p for p in root.parent.glob("WuziQ*") if p.is_dir())})
    for scan_root in scan_roots:
        for path in scan_root.rglob("*.json"):
            resolved = path.resolve()
            if resolved in seen_files or resolved == destination:
                continue
            seen_files.add(resolved)
            s = path.as_posix()
            if not ("opening" in path.name.lower() or "/games/" in s or "/matches/" in s):
                continue
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
                for moves in historical._extract_openings(doc):
                    if len(moves) >= 6:
                        keys.add(_position_key(moves[:6]))
                parsed += 1
            except (OSError, UnicodeDecodeError, ValueError, TypeError, KeyError) as exc:
                failures.append({"path": str(path), "error": type(exc).__name__})
    # The seed advances only when an opening collides; results are never consulted.
    for seed in range(750901, 751001):
        groups = v5.generate_opening_pool(size=9, n_in_row=5, groups=40, plies=6, seed=seed)
        group_keys = [_position_key(g["moves"]) for g in groups]
        if len(set(group_keys)) == len(groups) and not set(group_keys).intersection(keys):
            break
    else:
        raise ValueError("could not generate a disjoint holdout pool")
    for index, opening in enumerate(groups):
        opening["opening_group_id"] = f"v75-reserve-{seed}-{index:03d}"
        opening["seed"] = seed + index
        historical._validate_opening(opening)
    doc = {"purpose": "unused independent holdout; never used for V7.5 games or model selection",
           "board_size": 9, "n_in_row": 5, "opening_plies": 6, "seed": seed,
           "opening_groups": groups, "available_pairs": len(groups),
           "historical_d4_position_overlap": 0, "history_json_files_scanned": parsed,
           "history_unique_d4_six_ply_positions": len(keys),
           "history_scan_roots": [str(p) for p in scan_roots], "parse_failures": failures,
           "scope_note": "Only locally indexed JSON records were scanned; unindexed or unavailable history cannot be certified.",
           "opening_schedule_sha256": hashlib.sha256(json.dumps(groups, sort_keys=True).encode()).hexdigest()}
    atomic_json(destination, doc)
    return doc


if __name__ == "__main__":
    result = create()
    print(json.dumps({k: v for k, v in result.items() if k != "opening_groups"}, ensure_ascii=False, indent=2))
