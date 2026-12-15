import json

from src.research.alphazero_g.v7_8_e6_training_search import (
    ARTIFACT,
    restore_snapshot,
    snapshot,
    verify_checkpoint,
)


def test_e6_plan_reuses_uniform_s0_and_changes_only_search_budget():
    registration = json.loads((ARTIFACT / "config/registration.json").read_text())
    assert registration["arms"]["Q0"]["reused_from"]["source_arm"] == "S0"
    assert registration["arms"]["Q0"]["reused_from"]["sampler"].startswith("original Python random.sample uniformly")
    assert registration["arms"]["Q0"]["simulations_per_move"] == 400
    assert registration["arms"]["Q1"]["simulations_per_move"] == 800
    assert registration["arms"]["Q2"]["simulations_per_move"] == 1600
    assert registration["fixed_parameters"]["sampler"] == "uniform replay rows"


def test_e6_latest_snapshot_roundtrip(tmp_path):
    archive = tmp_path / "q1.zip"
    # Snapshot the latest complete Q2 state; its counter advances across
    # environment recoveries, so the assertion must not assume the initial G30K.
    expected = verify_checkpoint("Q2")
    made = snapshot("Q2", archive)
    restored = restore_snapshot(archive, tmp_path / "empty")
    assert made["state"]["game_count"] == expected["game_count"]
    assert restored["valid"]
    assert restored["game_count"] == expected["game_count"]
    assert restored["sha256"] == made["state"]["state_sha256"]
