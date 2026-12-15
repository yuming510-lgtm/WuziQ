import json

from src.research.alphazero_g import v7_8_e7_evaluation as evaluation


def test_frozen_tactical_dataset_has_independent_attack_and_defense_sets():
    rows = evaluation.load_frozen_tactics()
    assert len(rows) == 700
    assert sum(row["category"] == "immediate_win" for row in rows) >= 100
    assert sum(row["category"] == "mandatory_block" for row in rows) >= 100
    assert len({(row["dataset"], row["position_id"]) for row in rows}) == 700


def test_resumable_tactical_evaluation_is_idempotent(tmp_path, monkeypatch):
    rows = [
        {"dataset": "independent", "position_id": "p1", "category": "immediate_win",
         "proof_status": "proved_exact", "correct_actions": [0]},
        {"dataset": "independent", "position_id": "p2", "category": "mandatory_block",
         "proof_status": "proved_exact", "correct_actions": [1]},
    ]
    model_path = tmp_path / "frozen.model"
    model_path.write_bytes(b"unchanged frozen weights")
    monkeypatch.setattr(evaluation, "load_frozen_tactics", lambda: rows)
    monkeypatch.setattr(evaluation, "sha_file", lambda _: "fixed-sha")
    class FakeModel:
        pass

    monkeypatch.setattr(evaluation, "load_frozen_model", lambda _: FakeModel())
    monkeypatch.setattr(evaluation.e0, "policy_metrics", lambda model, row: {"top1_correct": True})
    monkeypatch.setattr(evaluation.e0, "mcts_metrics", lambda model, row, sims: {
        "selected_correct": True, "correct_set_scored": True, "tree_depth": 1,
        "correct_root_visits": 1, "root_child_visits": 1, "cpu_seconds": 0.01,
        "error_class": "A",
    })

    out = tmp_path / "results.jsonl"
    first = evaluation.evaluate_model_resumable(model_path, "frozen", output_path=out)
    second = evaluation.evaluate_model_resumable(model_path, "frozen", output_path=out)
    saved = [json.loads(line) for line in out.read_text().splitlines()]
    assert first["new_positions_this_run"] == 2
    assert second["new_positions_this_run"] == 0
    assert len(saved) == 2
    assert len({row["position_id"] for row in saved}) == 2


def test_paired_cluster_difference_pairs_sources_and_reports_ci():
    left = [
        {"dataset": "E0", "position_id": "p1", "source_game_id": "g1", "score": 1.0},
        {"dataset": "E0", "position_id": "p2", "source_game_id": "g1", "score": 1.0},
        {"dataset": "E0", "position_id": "p3", "source_game_id": "g2", "score": 0.0},
    ]
    right = [
        {"dataset": "E0", "position_id": "p1", "source_game_id": "g1", "score": 0.0},
        {"dataset": "E0", "position_id": "p2", "source_game_id": "g1", "score": 0.0},
        {"dataset": "E0", "position_id": "p3", "source_game_id": "g2", "score": 0.0},
    ]
    result = evaluation._paired_cluster_difference(
        left, right, lambda row: row["score"], seed=91, repeats=200
    )
    assert result["paired_source_games"] == 2
    assert result["mean_difference"] == 0.5
    assert result["ci95"][0] <= result["mean_difference"] <= result["ci95"][1]
