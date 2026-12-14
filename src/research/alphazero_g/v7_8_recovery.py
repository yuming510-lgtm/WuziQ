"""Snapshot and empty-directory restore checks for V7.8."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

import torch

from .v7_8_common import ROOT, atomic_json, sha_file


def make_training_snapshot(artifact: str | Path, arm: str, games: int) -> Path:
    artifact = Path(artifact)
    if not artifact.is_absolute():
        artifact = (ROOT / artifact).resolve()
    arm_dir = artifact / "checkpoints" / arm
    state = arm_dir / "training_state.pt"
    payload = torch.load(state, map_location="cpu", weights_only=False)
    if int(payload["game_count"]) != int(games):
        raise ValueError("snapshot requested at a different completed-game count")
    members = [
        state,
        arm_dir / f"training_state_games_{games}.pt",
        arm_dir / f"node_games_{games}.pt",
        artifact / "config/registration.json",
        artifact / "config/reference_training_config.json",
        artifact / "results/preflight.json",
        artifact / "results/training_progress.json",
        artifact / "results/training" / f"{arm}.jsonl",
        artifact / "results/training" / f"{arm}_metrics.jsonl",
        artifact / "recovery/RECOVERY.md",
        ROOT / "src/research/alphazero_g/v5_training.py",
        ROOT / "src/research/alphazero_g/v7_8_common.py",
        ROOT / "src/research/alphazero_g/v7_8_tactical_sampler.py",
        ROOT / "src/research/alphazero_g/v7_8_e7_tactical_replay.py",
    ]
    members = [p for p in members if p.is_file()]
    records = {str(path.relative_to(ROOT)): sha_file(path) for path in members}
    manifest = {"arm": arm, "artifact": str(artifact.relative_to(ROOT)),
                "game_count": games, "state_count": int(payload["environment_states"]),
                "update_count": int(payload["update_count"]), "state_sha256": sha_file(state),
                "members": records, "snapshot_schema": 1}
    folder = artifact / "recovery/snapshots"
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / f"{arm}_{games}_snapshot.zip"
    temp = archive.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for path in members:
            zf.write(path, arcname=str(path.relative_to(ROOT)))
        zf.writestr("v78_snapshot_manifest.json", json.dumps(manifest, sort_keys=True, indent=2))
    temp.replace(archive)
    return archive


def verify_snapshot_restore(archive: str | Path, expected_games: int) -> dict:
    archive = Path(archive)
    digest = sha_file(archive)
    with tempfile.TemporaryDirectory(prefix="wuziq-v78-empty-restore-") as temp:
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(temp)
        root = Path(temp)
        manifest = json.loads((root / "v78_snapshot_manifest.json").read_text())
        restored_state = root / manifest["artifact"] / "checkpoints" / manifest["arm"] / "training_state.pt"
        payload = torch.load(restored_state, map_location="cpu", weights_only=False)
        files_ok = all(sha_file(root / name) == expected for name, expected in manifest["members"].items())
        state_ok = (int(payload["game_count"]) == int(expected_games) == int(manifest["game_count"])
                    and int(payload["update_count"]) == int(expected_games) - 1
                    and len(payload["replay_buffer"]) == 10000
                    and all(k in payload for k in ("optimizer_state", "python_rng_state", "numpy_rng_state", "torch_rng_state")))
        if not files_ok or not state_ok:
            raise ValueError("empty-directory recovery test failed")
    return {"archive": str(archive), "sha256": digest, "expected_games": expected_games,
            "empty_directory_extracted": True, "member_sha256_checks": files_ok,
            "training_state_restored": state_ok, "valid": True}


def make_raw_chunk(artifact: str | Path, arm: str, first_games: int, last_games: int) -> Path:
    artifact = Path(artifact)
    folder = artifact / "raw/chunks"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{arm}_{first_games}_{last_games}_games.zip"
    temp = target.with_suffix(".zip.tmp")
    raw_dir = artifact / "raw/selfplay" / arm
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for cumulative_game in range(first_games, last_games):
            game_id = f"{arm}-game-{cumulative_game:06d}"
            for suffix in (".json", ".npz"):
                path = raw_dir / f"{game_id}{suffix}"
                if not path.is_file():
                    raise FileNotFoundError(path)
                zf.write(path, arcname=path.name)
    temp.replace(target)
    return target
