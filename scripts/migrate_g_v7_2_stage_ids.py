#!/usr/bin/env python3
"""Add a development namespace to V7.2 intermediate-evaluation match IDs.

The stage games were played on the separately pre-registered development
opening schedule. This idempotent migration preserves every move and metric,
changing only the ID embedded in each record, its filename, and progress refs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from src.research.alphazero_g import v6_8_tournament as engine
from src.research.alphazero_g.v7_2_sensitivity import (
    ROOT,
    _registered_game_id,
    atomic_json,
)


PATTERN = re.compile(r"^(?P<model>.+)_PUCT400_vs_C200ms(?:_dev)?_o(?P<index>\d{2})_(?P<color>[BW])$")


def migrate(root: Path) -> dict[str, int]:
    stage_root = root / "research/g_v7_2/e2/stage_eval"
    renamed = 0
    folders = 0
    for result_dir in sorted(stage_root.glob("*/results")):
        game_dir = result_dir / "games"
        if not game_dir.is_dir():
            continue
        folders += 1
        id_map: dict[str, str] = {}
        rows: list[dict] = []
        for source in sorted(game_dir.glob("*.json")):
            match = PATTERN.fullmatch(source.stem)
            if not match:
                raise ValueError(f"unexpected stage match filename: {source}")
            model = match.group("model")
            index = int(match.group("index"))
            color = match.group("color")
            target_id = _registered_game_id(model, 400, "C@200ms", index, color, "dev")
            legacy_id = _registered_game_id(model, 400, "C@200ms", index, color)
            id_map[legacy_id] = target_id
            row = json.loads(source.read_text(encoding="utf-8"))
            source_id = row.get("game_id")
            if source_id != source.stem:
                raise ValueError(f"filename/header mismatch in {source}")
            if source_id != target_id:
                id_map[source_id] = target_id
                row["game_id"] = target_id
                target = game_dir / f"{target_id}.json"
                if target.exists():
                    existing = json.loads(target.read_text(encoding="utf-8"))
                    if existing != row:
                        raise ValueError(f"migration target contains different data: {target}")
                    source.unlink()
                else:
                    atomic_json(target, row)
                    source.unlink()
                renamed += 1
            rows.append(row)

        rows = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(game_dir.glob("*.json"))]
        progress_path = result_dir / "progress.json"
        if progress_path.exists():
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
            progress["completed_game_ids"] = [
                id_map.get(value, value) for value in progress.get("completed_game_ids", [])
            ]
            if progress.get("last_game_id"):
                progress["last_game_id"] = id_map.get(progress["last_game_id"], progress["last_game_id"])
            atomic_json(progress_path, progress)

        summary_path = result_dir / "summary.json"
        if len(rows) == 8 and summary_path.exists():
            model_id = rows[0]["candidate_model_id"]
            seed = int(hashlib.sha256(model_id.encode()).hexdigest()[:8], 16)
            summary = engine._summarize(rows, seed=seed)
            summary["complete"] = True
            summary["evaluation_scope"] = "development"
            atomic_json(summary_path, summary)
    return {"stage_result_directories": folders, "renamed_match_records": renamed}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps(migrate(args.root.resolve()), indent=2))


if __name__ == "__main__":
    main()
