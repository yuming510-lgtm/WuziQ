import json
import csv
from pathlib import Path

from src.research.alphazero_g import v7_5_benchmark as benchmark, v7_6_growth as growth
from src.research.alphazero_g.v7_6_report import _pct


ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "research/g_v7_6_fixed_node_growth"


def test_v75_schedule_and_benchmark_standard_are_copied_exactly():
    for name in ("benchmark_standard.json", "opening_schedule.json"):
        assert (ART / "config" / name).read_bytes() == (ROOT / "research/g_v7_5_calibration/config" / name).read_bytes()
    standard = json.loads((ART / "config/benchmark_standard.json").read_text())
    assert standard["node_budgets"] == {"low": 300, "high": 1500}


def test_case_plan_has_one_seeded_black_white_pair_per_opening_and_mode():
    for mode, opponent in (("N300", "C-N300"), ("N1500", "C-N1500")):
        cases = benchmark.make_cases("G30000", [mode], 20)
        assert len(cases) == 40
        assert len({case["game_id"] for case in cases}) == 40
        for index in range(20):
            pair = [case for case in cases if case["opening_index"] == index]
            assert {case["color"] for case in pair} == {"B", "W"}
            assert {case["opponent"] for case in pair} == {opponent}
            assert pair[0]["seed"] != pair[1]["seed"]


def test_reused_v75_anchors_remain_distinct_and_match_checkpoint_hashes():
    manifest = json.loads((ART / "config/model_manifest.json").read_text())
    by_id = {m["model_id"]: m for m in manifest["models"]}
    v75 = json.loads((ROOT / "research/g_v7_5_calibration/config/model_manifest.json").read_text())
    anchors = {"G5000": "M1", "G30000": "M2"}
    for model_id, old_id in anchors.items():
        old = next(m for m in v75["models"] if m["model_id"] == old_id)
        assert by_id[model_id]["sha256"] == old["model_sha256"]


def test_historical_timed_rows_include_each_v71_checkpoint_once():
    rows = growth._historical_time_rows(ROOT)
    assert len(rows) == 24
    keys = [(r["games"], r["opponent"]) for r in rows]
    assert len(keys) == len(set(keys))
    assert {r["opponent"] for r in rows} == {"C@50ms", "C@200ms"}
    assert (5000, "C@50ms") in set(keys)
    assert (50000, "C@200ms") in set(keys)


def test_delta_csv_is_flat_numeric_table(tmp_path):
    rows = [{"model_id": "G5000", "games": 5000,
             "N300": {"paired_score_delta_vs_G30000": -0.1, "paired_ci95": (-0.2, 0.0)},
             "N1500": {"paired_score_delta_vs_G30000": 0.05, "paired_ci95": (0.0, 0.1)},
             "composite": {"paired_score_delta_vs_G30000": -0.025, "paired_ci95": (-0.1, 0.05)}}]
    path = tmp_path / "deltas.csv"
    growth._write_csv(path, rows)
    with path.open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.DictReader(f))
    assert len(data) == 3
    assert data[0]["comparison"] == "N300"
    assert data[0]["ci95_low"] == "-0.2"
    assert "{" not in path.read_text(encoding="utf-8-sig")


def test_report_rounds_half_percentage_points_consistently():
    assert _pct(0.3625) == "36.3%"
    assert _pct(0.2125) == "21.3%"
