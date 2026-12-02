from __future__ import annotations

import json
import zipfile

import pytest

from src.research.alphazero_g import v7_1_growth as v7


def test_v7_1_schedule_has_unique_ids_and_does_not_overlap_v6_8():
    ids = {
        v7._game_id(games, opponent, opening, color)
        for games in v7.NEW_MODELS
        for opponent in v7.OPPONENTS
        for opening in range(v7.PAIRS_PER_CONDITION)
        for color in ("B", "W")
    }
    historical = {
        f"G{games}_vs_{opponent.replace('@', '').replace('-', '')}_opening_{opening:02d}_{color}"
        for games in (5_000, 8_000, 10_000, 12_000, 16_000, 20_000)
        for opponent in v7.OPPONENTS
        for opening in range(v7.PAIRS_PER_CONDITION)
        for color in ("B", "W")
    }
    assert len(ids) == v7.PLANNED_GAMES == 960
    assert ids.isdisjoint(historical)


def test_v7_1_fixed_protocol_is_v6_8_compatible():
    assert v7.ALL_MODELS == (5_000, 8_000, 10_000, 12_000, 16_000, 20_000,
                             25_000, 30_000, 35_000, 40_000, 45_000, 50_000)
    assert v7.GAMES_PER_CONDITION == 40
    assert v7.PAIRS_PER_CONDITION == 20
    assert len(v7.OPPONENTS) == 4


def test_snapshot_restore_rejects_archive_path_traversal(tmp_path):
    archive_path = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("V7_1_SNAPSHOT_MANIFEST.json", json.dumps({"files": []}))
        archive.writestr("../escaped.txt", "unsafe")
    destination = tmp_path / "empty"
    destination.mkdir()
    with pytest.raises(ValueError, match="unsafe archive member"):
        v7.restore_snapshot_archive(archive_path, destination)
    assert not (tmp_path / "escaped.txt").exists()


def test_snapshot_registration_accepts_verified_older_progress(tmp_path):
    result_dir = tmp_path / v7.ARTIFACT / "results"
    result_dir.mkdir(parents=True)
    progress = {"completed_games": 2, "completed_game_ids": ["g1", "g2"],
                "cumulative_game_cpu_seconds": 9.0}
    (result_dir / "progress.json").write_text(json.dumps(progress))
    row = {"snapshot_id": "s1", "kind": "rolling", "folder_id": "folder1",
           "folder_url": "https://drive.google.com/drive/folders/folder1",
           "sha256": "abc", "downloaded_sha256": "abc",
           "empty_directory_restore": True, "completed_games": 1,
           "completed_game_ids": ["g1"], "cumulative_game_cpu_seconds": 4.0}
    result = v7.register_snapshot(tmp_path, row)
    assert result["status"]["latest_games"] == 1
    assert result["progress"]["completed_games"] == 2
    assert result["status"]["snapshots"][0]["drive_present"] is True
