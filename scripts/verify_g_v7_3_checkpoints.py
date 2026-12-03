#!/usr/bin/env python3
"""Restore and verify the frozen serial and Work P6 G25K-G50K snapshots."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "research/g_v7_3"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import torch

from src.research.alphazero_g import v6_5_training, v6_9_training

GAMES = (25_000, 30_000, 35_000, 40_000, 45_000, 50_000)
BASE_STATE_SHA = "f932ec34eaf4da6ac63bc77b6636e0517235a8986bbcf981139afa4cae7b7719"
BASE_MODEL_SHA = "aa8b69920675c9cd43a9b8a960abf3a43b88ebf6ad92dff2d2fb0ed2f4fcecbc"
SERIAL_FILES = {
    25_000: ("1dq7fEEDfLLPsoONWu5AIv846leGvi96S", "V6.9_milestone-G25000.zip"),
    30_000: ("10X-yG5r-yUOUuaVV77iyAlkzuOa57Z-O", "V6.9_milestone-G30000.zip"),
    35_000: ("1jFwGO7qKyD7M_aTDYPeaXMVXwBT-mZME", "V6.9_milestone-G35000.zip"),
    40_000: ("1DgAaqHU6fuDifoY0_A_7sNpnVZwJlZ2S", "V6.9_milestone-G40000.zip"),
    45_000: ("1o-0xODBYfcn3PKx2Z0duD-hgNgtFQavm", "V6.9_milestone-G45000.zip"),
    50_000: ("1aHbOEr0l99n3RW3TBCAsE-2wp-gzP9Fq", "V6.9_milestone-G50000.zip"),
}
WORK_FILES = {
    25_000: ("1F8GAenwDeIp0ABta39AEkQTpwxlX5b4V", "WuziQ_V7_WORK_P6_50K_rolling_G25000.zip"),
    30_000: ("1ib06vaZsDJ-dPvGOyqLnO7WNQamJYoAr", "WuziQ_V7_WORK_P6_50K_rolling_G30000.zip"),
    35_000: ("10Xgdsmg7ZGFZJMX4VBa2P7nTD5nWK5aS", "WuziQ_V7_WORK_P6_50K_rolling_G35000.zip"),
    40_000: ("1Jn1NLLU3WGtoX7Pzs2ssxV37OdysSCf_", "WuziQ_V7_WORK_P6_50K_rolling_G40000.zip"),
    45_000: ("1Y3SBQRcuKdRezD7N8RBMyc-2ZYn31eJt", "WuziQ_V7_WORK_P6_50K_rolling_G45000.zip"),
    50_000: ("1T4Ry6RCobEVGBo_Ra5qNk7BRnHV2DFF5", "WuziQ_V7_WORK_P6_50K_rolling_G50000.zip"),
}


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def _safe_extract(archive: ZipFile, target: Path) -> None:
    for name in archive.namelist():
        member = PurePosixPath(name)
        if member.is_absolute() or ".." in member.parts:
            raise ValueError(f"unsafe archive member: {name}")
    archive.extractall(target)


def _verify_hash_manifest(archive: ZipFile, entries: dict[str, str]) -> None:
    for name, expected in entries.items():
        if name not in archive.namelist():
            raise ValueError(f"snapshot omits manifested file: {name}")
        if digest(archive.read(name)) != expected:
            raise ValueError(f"snapshot file hash mismatch: {name}")


def _serial_row(games: int, path: Path, drive_id: str, drive_name: str) -> tuple[dict, bytes, dict]:
    with ZipFile(path) as archive:
        if archive.testzip():
            raise ValueError(f"ZIP CRC failure: {path.name}")
        names = archive.namelist()
        manifest_name = next(name for name in names if name.endswith("V6_9_RECOVERY_MANIFEST.json"))
        recovery = json.loads(archive.read(manifest_name))
        _verify_hash_manifest(archive, recovery["file_hashes"])
        model_name = next(name for name in names if name.endswith(f"/models/G{games}.pt"))
        state_name = next(name for name in names if name.endswith("/checkpoints/reference400_empty/training_state.pt"))
        model_bytes, state_bytes = archive.read(model_name), archive.read(state_name)
        model = torch.load(__import__("io").BytesIO(model_bytes), map_location="cpu", weights_only=False)
        state = torch.load(__import__("io").BytesIO(state_bytes), map_location="cpu", weights_only=False)
        if digest(state_bytes) != recovery["training_state_sha256"]:
            raise ValueError(f"serial G{games} training-state SHA mismatch")
        if digest(model_bytes) != recovery["file_hashes"].get(model_name):
            raise ValueError(f"serial G{games} model SHA mismatch")
        if not v6_9_training._state_equal(model["model_state"], state["model_state"]):
            raise ValueError(f"serial G{games} inference node differs from full training state")
        if (int(state["game_count"]), int(state["update_count"])) != (games, games - 1):
            raise ValueError(f"serial G{games} training counters mismatch")
        with tempfile.TemporaryDirectory(prefix=f"v73_serial_{games}_") as tmp:
            restored = Path(tmp)
            _safe_extract(archive, restored)
            restored_state = restored / state_name
            validation = v6_9_training.validate_training_state(restored_state, root=restored,
                                                                expected_games=games)
            if not validation.get("valid"):
                raise ValueError(f"serial G{games} full-state restore failed")
        base_node_name = next(name for name in names if name.endswith("/models/G20000.pt"))
        base_state_name = next(name for name in names if name.endswith("training_state_games_20000.pt"))
        base_model, base_state = archive.read(base_node_name), archive.read(base_state_name)
        if digest(base_model) != BASE_MODEL_SHA or digest(base_state) != BASE_STATE_SHA:
            raise ValueError(f"serial G{games} does not contain the registered G20000 starting checkpoint")
        row = {
            "family": "Codex serial", "games": games,
            "drive_file_id": drive_id, "drive_file_name": drive_name,
            "drive_url": f"https://drive.google.com/file/d/{drive_id}/view",
            "archive_sha256": digest(path.read_bytes()), "model_sha256": digest(model_bytes),
            "training_state_sha256": digest(state_bytes),
            "environment_states": int(model["environment_states"]),
            "optimizer_updates": int(model["optimizer_updates"]),
            "config_sha256": str(model["config_sha256"]),
            "cumulative_training_cpu_seconds": float(recovery["cumulative_training_cpu_seconds"]),
            "new_training_cpu_seconds": float(recovery["new_training_cpu_seconds"]),
            "source_commit": recovery.get("source_commit"),
            "empty_directory_full_state_restore": True,
            "restore_validation": validation,
            "base_model_sha256": digest(base_model), "base_training_state_sha256": digest(base_state),
        }
        return row, model_bytes, state


def _work_row(games: int, path: Path, drive_id: str, drive_name: str) -> tuple[dict, bytes, dict]:
    with ZipFile(path) as archive:
        if archive.testzip():
            raise ValueError(f"ZIP CRC failure: {path.name}")
        names = archive.namelist()
        manifest_name = next(name for name in names if name.endswith("V7_WORK_P6_SNAPSHOT_MANIFEST.json"))
        snapshot = json.loads(archive.read(manifest_name))
        _verify_hash_manifest(archive, snapshot["file_hashes"])
        model_name = next(name for name in names if name.endswith(f"node_G{games}.pt")
                          and "/checkpoints/" in f"/{name}")
        state_name = "checkpoints/training_state.pt"
        model_bytes, state_bytes = archive.read(model_name), archive.read(state_name)
        model = torch.load(__import__("io").BytesIO(model_bytes), map_location="cpu", weights_only=False)
        state = torch.load(__import__("io").BytesIO(state_bytes), map_location="cpu", weights_only=False)
        if digest(state_bytes) != snapshot["training_state_sha256"]:
            raise ValueError(f"Work G{games} training-state SHA mismatch")
        if not v6_5_training._state_equal(model["model_state"], state["model_state"]):
            raise ValueError(f"Work G{games} inference node differs from full training state")
        if (int(state["game_count"]), int(state["update_count"])) != (games, games - 1):
            raise ValueError(f"Work G{games} training counters mismatch")
        with tempfile.TemporaryDirectory(prefix=f"v73_work_{games}_") as tmp:
            restored = Path(tmp)
            _safe_extract(archive, restored)
            source_config = restored / "code/research/g_v6_7/config/reference_training_config.json"
            validation_config = restored / "research/g_v6_5/config/reference_training_config.json"
            validation_config.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_config, validation_config)
            validation = v6_5_training.validate_training_state(
                restored / state_name, root=restored, expected_games=games)
            if not validation.get("valid"):
                raise ValueError(f"Work G{games} full-state restore failed")
            ledger_path = restored / "per_game.jsonl"
            task_path = restored / "task_state.json"
            rows = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            task = json.loads(task_path.read_text(encoding="utf-8"))
            added = games - 20_000
            ids = [row["game_id"] for row in rows]
            seeds = [int(row["seed"]) for row in rows]
            ordinals = {int(row["ordinal"]) for row in rows}
            if len(rows) != added or len(set(ids)) != added or len(set(seeds)) != added:
                raise ValueError(f"Work G{games} training ledger has missing or duplicate games/seeds")
            if ordinals != set(range(added)) or task.get("committed_game_count") != added:
                raise ValueError(f"Work G{games} task ledger does not match its checkpoint")
            if len(task.get("pending_games", [])) != 30_000 - added or task.get("in_flight_games"):
                raise ValueError(f"Work G{games} pending task manifest is inconsistent")
        provenance_name = next(name for name in names if name.endswith("baseline_provenance.json"))
        provenance = json.loads(archive.read(provenance_name))
        if provenance.get("baseline_checkpoint_sha256") != BASE_STATE_SHA:
            raise ValueError(f"Work G{games} starting G20000 full-state hash differs from Codex")
        if int(provenance.get("games_completed", -1)) != 20_000 or int(provenance.get("optimizer_updates", -1)) != 19_999:
            raise ValueError(f"Work G{games} baseline counters mismatch")
        if state.get("starting_g20000_state_sha256") not in (None, BASE_STATE_SHA):
            raise ValueError(f"Work G{games} checkpoint references a different G20000 state")
        row = {
            "family": "Work P6 parallel", "games": games,
            "drive_file_id": drive_id, "drive_file_name": drive_name,
            "drive_url": f"https://drive.google.com/file/d/{drive_id}/view",
            "archive_sha256": digest(path.read_bytes()), "model_sha256": digest(model_bytes),
            "training_state_sha256": digest(state_bytes),
            "environment_states": int(model["environment_states"]),
            "optimizer_updates": int(model["optimizer_updates"]),
            "config_sha256": str(model["config_sha256"]),
            "cumulative_training_cpu_seconds": float(state.get("cumulative_cpu_seconds", 0.0)),
            "new_training_cpu_seconds": float(json.loads(archive.read(next(n for n in names if n.endswith("progress.json"))))["aggregate_cpu_seconds"]),
            "source_commit": provenance.get("training_code_base_commit"),
            "baseline_training_state_sha256": provenance.get("baseline_checkpoint_sha256"),
            "baseline_archive_sha256": provenance.get("baseline_archive_sha256"),
            "empty_directory_full_state_restore": True,
            "restore_validation": validation,
            "training_ledger_games": len(rows), "training_ledger_unique_ids": len(set(ids)),
            "training_ledger_unique_seeds": len(set(seeds)),
        }
        return row, model_bytes, state


def main() -> None:
    archive_dir = ARTIFACT / "input_archives"
    models_dir = ARTIFACT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    v71_manifest = json.loads((ROOT / "research/g_v7_1/config/model_manifest.json").read_text(encoding="utf-8"))
    v71_serial = {int(item["games"]): item for item in v71_manifest["models"]}
    output_rows: list[dict] = []
    serial_states, work_states = [], []
    for games in GAMES:
        serial_id, serial_name = SERIAL_FILES[games]
        serial_row, serial_model, serial_state = _serial_row(
            games, archive_dir / f"serial_G{games}.zip", serial_id, serial_name)
        serial_local = ROOT / v71_serial[games]["path"]
        if digest(serial_model) != v71_serial[games]["sha256"] or digest(serial_local.read_bytes()) != serial_row["model_sha256"]:
            raise ValueError(f"V7.1 frozen serial G{games} model differs from Drive recovery snapshot")
        serial_path = models_dir / f"serial_G{games}.pt"
        serial_path.write_bytes(serial_model)
        serial_row["model_path"] = str(serial_path.relative_to(ROOT))
        serial_row["v7_1_evaluation_model_match"] = True
        output_rows.append(serial_row)
        serial_states.append(serial_state)

        work_id, work_name = WORK_FILES[games]
        work_row, work_model, work_state = _work_row(
            games, archive_dir / f"work_G{games}.zip", work_id, work_name)
        work_path = models_dir / f"G{games}.pt"
        work_path.write_bytes(work_model)
        work_row["model_path"] = str(work_path.relative_to(ROOT))
        output_rows.append(work_row)
        work_states.append(work_state)

    # Both routes must begin from the exact same G20000 full state and model tensors.
    base_node_bytes = None
    with ZipFile(archive_dir / "serial_G25000.zip") as archive:
        base_node_bytes = archive.read(next(n for n in archive.namelist() if n.endswith("/models/G20000.pt")))
    base_node = torch.load(__import__("io").BytesIO(base_node_bytes), map_location="cpu", weights_only=False)
    work_base_path = ROOT.parent / "WuziQ_V7_WORK_P6_50K/research/g_v7_work_p6_50k/inputs/G20000_training_state.pt"
    if not work_base_path.is_file() or digest(work_base_path.read_bytes()) != BASE_STATE_SHA:
        raise ValueError("the Work route's durable G20000 baseline state is missing or has the wrong SHA")
    work_base = torch.load(work_base_path, map_location="cpu", weights_only=False)
    if not v6_9_training._state_equal(base_node["model_state"], work_base["model_state"]):
        raise ValueError("Codex serial and Work P6 G20000 model tensors do not match")
    serial_base_state_shas = {row["base_training_state_sha256"] for row in output_rows
                              if row["family"] == "Codex serial"}
    work_base_shas = {state.get("starting_g20000_state_sha256", BASE_STATE_SHA) for state in work_states}
    if work_base_shas != {BASE_STATE_SHA} or serial_base_state_shas != {BASE_STATE_SHA}:
        raise ValueError("checkpoint stage baselines are not uniform")

    hashes_by_stage = {(row["family"], row["games"]): row["model_sha256"] for row in output_rows}
    for games in GAMES:
        if hashes_by_stage[("Codex serial", games)] == hashes_by_stage[("Work P6 parallel", games)]:
            raise ValueError(f"G{games} serial and parallel models unexpectedly have identical file hashes")
    config_hashes = {row["config_sha256"] for row in output_rows}
    if len(config_hashes) != 1:
        raise ValueError("the 12 G25K-G50K checkpoints do not share one model configuration")

    result = {
        "experiment_id": "wuziq-alphazero-g-v7-3-serial-vs-parallel",
        "verified": True, "games": list(GAMES), "routes": ["Codex serial", "Work P6 parallel"],
        "common_g20000_model_sha256": digest(base_node_bytes),
        "common_g20000_training_state_sha256": BASE_STATE_SHA,
        "common_g20000_tensor_state_match": True,
        "model_config_sha256": next(iter(config_hashes)),
        "checkpoints": output_rows,
    }
    path = ARTIFACT / "config/checkpoint_audit.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (ARTIFACT / "config/model_manifest.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"verified": True, "stages": len(GAMES), "models": len(output_rows),
                      "common_g20000_state": BASE_STATE_SHA,
                      "work_full_state_restores": sum(bool(row["empty_directory_full_state_restore"])
                                                       for row in output_rows if row["family"] == "Work P6 parallel"),
                      "serial_full_state_restores": sum(bool(row["empty_directory_full_state_restore"])
                                                        for row in output_rows if row["family"] == "Codex serial")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
