from __future__ import annotations

import hashlib
import json

import pytest

from src.research.alphazero_g.v7_5_analysis import _ci
from src.research.alphazero_g.v7_5_benchmark import make_cases, verify_standard
from src.research.alphazero_g.v7_5_reserve import _position_key


def test_frozen_schedule_has_same_opening_and_seed_for_each_opponent():
    cases = make_cases("newmodel", ["N300", "N1500", "C50", "C200"], 20)
    assert len(cases) == len({row["game_id"] for row in cases}) == 160
    for index in range(20):
        for color in ("B", "W"):
            matching = [row for row in cases if row["opening_index"] == index and row["color"] == color]
            assert len(matching) == 4
            assert len({row["seed"] for row in matching}) == 1


def test_reserve_key_ignores_same_color_order_and_board_rotation():
    moves = [{"player": "B", "row": 4, "col": 4}, {"player": "W", "row": 3, "col": 4},
             {"player": "B", "row": 5, "col": 3}, {"player": "W", "row": 2, "col": 2},
             {"player": "B", "row": 3, "col": 5}, {"player": "W", "row": 6, "col": 4}]
    reordered = [moves[i] for i in [2, 3, 4, 5, 0, 1]]
    rotated = [{**m, "row": 8 - m["col"], "col": m["row"]} for m in moves]
    assert _position_key(moves) == _position_key(reordered) == _position_key(rotated)


def test_paired_bootstrap_is_deterministic_and_keeps_the_score_scale():
    scores = [-0.5, 0.0, 0.5, 1.0]
    lo, hi = _ci(scores, 123)
    assert (lo, hi) == _ci(scores, 123)
    assert -0.5 <= lo <= hi <= 1.0
    with pytest.raises(ValueError):
        _ci([0.5], 123)


def test_standard_detects_changed_source(tmp_path):
    source = tmp_path / "src/ai.py"
    source.parent.mkdir(parents=True)
    source.write_text("frozen", encoding="utf-8")
    config = tmp_path / "research/g_v7_5_calibration/config"
    config.mkdir(parents=True)
    openings = config / "opening_schedule.json"
    openings.write_text("{}", encoding="utf-8")
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    (config / "benchmark_standard.json").write_text(json.dumps({
        "source_sha256": {"src/ai.py": digest(source)},
        "opening_sha256": {"opening_schedule.json": digest(openings)},
    }), encoding="utf-8")
    verify_standard(tmp_path)
    source.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="source differs"):
        verify_standard(tmp_path)
