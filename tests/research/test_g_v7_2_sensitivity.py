from src.research.alphazero_g.v7_2_sensitivity import (
    _condition_seed,
    _registered_game_id,
    replay_age_summary,
    require_synchronized_counts,
)


def test_replay_capacity_counts_augmented_rows_and_tracks_age_cohorts():
    events = [
        {"game_count": 30_001, "augmented_rows_added": 16},
        {"game_count": 30_002, "augmented_rows_added": 20_000},
    ]
    result = replay_age_summary(events, current_games=30_002, capacity=10_000)
    assert result["buffer_rows_reconstructed"] == 10_000
    assert result["age_bins_rows"]["checkpoint_origin_unknown"] == 0
    assert result["age_bins_rows"]["0_99_games"] == 10_000
    assert result["known_age_rows"] == 10_000


def test_initial_g30000_replay_rows_are_explicitly_left_censored():
    result = replay_age_summary([], current_games=30_000, capacity=50_000)
    assert result["buffer_rows_reconstructed"] == 10_000
    assert result["age_bins_rows"]["checkpoint_origin_unknown"] == 10_000
    assert result["mean_age_games_known_rows"] is None


def test_color_pair_uses_distinct_deterministic_seeds():
    schedule = {"seed": 720_201}
    black = _condition_seed(schedule, 7, "B")
    white = _condition_seed(schedule, 7, "W")
    assert black != white
    assert black == _condition_seed(schedule, 7, "B")


def test_development_match_id_is_namespaced_from_final_evaluation():
    final = _registered_game_id("R2_buffer50000_G35000", 400, "C@200ms", 2, "W")
    development = _registered_game_id(
        "R2_buffer50000_G35000", 400, "C@200ms", 2, "W", "dev"
    )
    assert final == "R2_buffer50000_G35000_PUCT400_vs_C200ms_o02_W"
    assert development == "R2_buffer50000_G35000_PUCT400_vs_C200ms_dev_o02_W"
    assert final != development


def test_paired_training_guard_rejects_arm_drift_after_interruption():
    require_synchronized_counts({"R2_buffer50000": 32_000, "R3_buffer100000": 32_000})
    try:
        require_synchronized_counts({"R2_buffer50000": 32_233, "R3_buffer100000": 32_125})
    except ValueError as exc:
        assert "not synchronized" in str(exc)
    else:
        raise AssertionError("divergent paired arms must not advance as one synchronized batch")
