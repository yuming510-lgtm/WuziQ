"""V7.1 frozen checkpoint growth tournament using the V6.8 protocol.

The V6.8 match implementation is reused unchanged for model decisions and
rule-opponent settings. This module only supplies the six newer checkpoints,
an isolated artifact namespace, resumable snapshots, and combined reporting.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import time
from typing import Any
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from . import v6_8_tournament as engine

ROOT = Path(__file__).resolve().parents[3]
ARTIFACT = Path("research/g_v7_1")
EXPERIMENT_ID = "wuziq-alphazero-g-v7-1-growth-validation"
BRANCH = "research/alphazero-g-v7-1-growth-validation"
V6_9_COMMIT = "ee21194909002628318f7b0bb546aec63e8936d0"
V6_8_COMMIT = "ed7890e61034455c19b2c3bb37d6c6f3b7c8df6a"
NEW_MODELS = (25_000, 30_000, 35_000, 40_000, 45_000, 50_000)
ALL_MODELS = (5_000, 8_000, 10_000, 12_000, 16_000, 20_000, *NEW_MODELS)
OPPONENTS = ("A", "B@50ms", "C@50ms", "C@200ms")
GAMES_PER_CONDITION = 40
PAIRS_PER_CONDITION = 20
PLANNED_GAMES = len(NEW_MODELS) * len(OPPONENTS) * GAMES_PER_CONDITION
MODEL_MANIFEST_PATH = "research/g_v7_1/config/model_manifest.json"
SCHEDULE_PATH = "research/g_v7_1/config/opening_schedule.json"
BOOTSTRAP_REPS = 10_000


def artifact_path(root: str | Path = ROOT) -> Path:
    return Path(root).resolve() / ARTIFACT


def sha_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    with temp.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temp, path)


def _game_id(games: int, opponent: str, opening_index: int, color: str) -> str:
    return f"V71_G{games}_vs_{engine._slug(opponent)}_opening_{opening_index:02d}_{color}"


def _configure_engine(root: Path) -> None:
    """Reuse V6.8 engine decision code while isolating all V7.1 outputs."""
    manifest_path = root / ARTIFACT / "config/model_manifest.json"
    if manifest_path.is_file():
        frozen = json.loads(manifest_path.read_text(encoding="utf-8"))
        first_sha = frozen["models"][0]["sha256"]
    else:
        first_sha = None
    engine.ARTIFACT = ARTIFACT
    engine.MODELS = NEW_MODELS
    engine.SOURCE_COMMIT = V6_9_COMMIT
    if first_sha:
        engine.G5000_SOURCE_SHA256 = first_sha
    engine._game_id = _game_id
    engine._refresh_progress = _refresh_progress
    engine._store_game = _store_game

    def verify_engine_models(verify_root: str | Path = ROOT) -> dict[str, Any]:
        """Return the six tournament models without rewriting the 12-model manifest."""
        verify_root = Path(verify_root).resolve()
        frozen = json.loads((verify_root / ARTIFACT / "config/model_manifest.json").read_text(encoding="utf-8"))
        rows = [row for row in frozen["models"] if int(row["games"]) in NEW_MODELS]
        if len(rows) != len(NEW_MODELS):
            raise ValueError("combined V7.1 manifest must retain all six historical and six new models")
        for row in rows:
            path = verify_root / row["path"]
            if sha_file(path) != row["sha256"]:
                raise ValueError(f"frozen G{row['games']} model changed after registration")
        if rows[0]["sha256"] != engine.G5000_SOURCE_SHA256:
            raise ValueError("V7.1 engine guard hash does not match G25000")
        return {"source_commit": V6_9_COMMIT, "frozen": True, "models": rows}

    engine.verify_models = verify_engine_models
    original_play_match = engine.play_match

    def play_match_v7(*args, **kwargs):
        row = original_play_match(*args, **kwargs)
        row["experiment_id"] = EXPERIMENT_ID
        row["candidate"] = f"G{row['candidate_games']}"
        row["evaluation_branch"] = BRANCH
        row["evaluation_base_commit"] = V6_9_COMMIT
        return row

    engine.play_match = play_match_v7


def _verify_v6_8_history(root: Path) -> dict[str, Any]:
    """Read-only replay audit of the historical 960 V6.8 games."""
    history = root / "research/g_v6_8"
    audit_path = history / "results/audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    schedule = json.loads((history / "config/opening_schedule.json").read_text(encoding="utf-8"))
    manifest = json.loads((history / "config/model_manifest.json").read_text(encoding="utf-8"))
    registration = json.loads((history / "config/registration.json").read_text(encoding="utf-8"))
    if not audit.get("complete") or audit.get("audited_games") != 960 or audit.get("unique_game_ids") != 960:
        raise ValueError("historical V6.8 audit does not confirm exactly 960 games")
    if schedule.get("opening_schedule_sha256") != registration.get("opening_schedule_sha256"):
        raise ValueError("V6.8 registered opening hash differs from its saved schedule")
    if len(schedule.get("openings", [])) != PAIRS_PER_CONDITION:
        raise ValueError("V6.8 schedule must contain 20 paired openings")
    seen: set[str] = set()
    games_dir = history / "results/games"
    paths = sorted(games_dir.glob("*.json"))
    if len(paths) != 960:
        raise ValueError(f"V6.8 raw game count mismatch: expected 960, found {len(paths)}")
    model_hashes = {int(row["games"]): row["sha256"] for row in manifest["models"]}
    for path in paths:
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("game_id") in seen:
            raise ValueError(f"duplicate historical V6.8 game ID: {row.get('game_id')}")
        seen.add(str(row.get("game_id")))
        games = int(row["candidate_games"])
        opening = schedule["openings"][int(row["opening_index"])]
        expected_seed = int(schedule["seed"] * 100 + int(row["opening_index"]) * 2
                            + (0 if row["candidate_color"] == "B" else 1))
        engine._verify_existing_header(
            row, games=games, opponent=str(row["opponent"]), opening=opening,
            color=str(row["candidate_color"]), expected_seed=expected_seed,
            model_sha=model_hashes[games],
        )
        engine._replay_game(row, schedule)
    return {
        "commit": V6_8_COMMIT,
        "audited_games": len(paths),
        "unique_game_ids": len(seen),
        "legal_replays": len(paths),
        "opening_schedule_sha256": schedule["opening_schedule_sha256"],
        "schedule_openings": len(schedule["openings"]),
        "historical_audit_complete": True,
    }


def _load_v6_9_checkpoint_manifest(root: Path) -> tuple[dict[int, dict], dict[str, Any]]:
    audit = json.loads((root / "research/g_v6_9/results/checkpoint_audit.json").read_text(encoding="utf-8"))
    if not audit.get("valid"):
        raise ValueError("V6.9 checkpoint audit is not valid")
    checkpoints = {int(row["games"]): row for row in audit["checkpoints"]}
    if not set(NEW_MODELS).issubset(checkpoints):
        raise ValueError("the six serial G25K-G50K checkpoints are missing from the V6.9 manifest")
    drive_status = json.loads((root / "research/g_v6_9/results/drive_backup_status.json").read_text(encoding="utf-8"))
    source_rows = {int(item["games_completed"]): item for item in drive_status["snapshots"]
                   if item.get("kind") == "milestone"}
    if not set(NEW_MODELS).issubset(source_rows):
        raise ValueError("one or more required V6.9 milestone recovery snapshots are not registered")
    for games in NEW_MODELS:
        checkpoint = checkpoints[games]
        drive = source_rows[games]
        if checkpoint["training_state_sha256"] != drive["training_state_sha256"]:
            raise ValueError(f"G{games} local audit and Drive milestone checkpoint disagree")
        if drive.get("downloaded_sha256") != drive.get("sha256") or not drive.get("empty_directory_restore"):
            raise ValueError(f"G{games} historical Drive recovery validation did not pass")
    return checkpoints, drive_status


def _load_v6_8_openings(root: Path) -> dict[str, Any]:
    source = root / "research/g_v6_8/config/opening_schedule.json"
    schedule = json.loads(source.read_text(encoding="utf-8"))
    if len(schedule.get("openings", [])) != PAIRS_PER_CONDITION or schedule.get("seed") != engine.OPENING_SEED:
        raise ValueError("V6.8 opening table differs from the frozen 20-opening protocol")
    for opening in schedule["openings"]:
        engine._validate_opening(opening)
    return schedule


def _v7_model_entries(root: Path, checkpoint_audit: dict[int, dict]) -> list[dict[str, Any]]:
    historical = json.loads((root / "research/g_v6_8/config/model_manifest.json").read_text(encoding="utf-8"))
    rows = []
    for item in historical["models"]:
        source = root / item["path"]
        if sha_file(source) != item["sha256"]:
            raise ValueError(f"V6.8 frozen model G{item['games']} hash mismatch")
        rows.append({**item, "source_phase": "V6.8 historical", "source_commit": V6_8_COMMIT})
    for games in NEW_MODELS:
        item = checkpoint_audit[games]
        path = root / ARTIFACT / "models" / f"G{games}.pt"
        digest = sha_file(path)
        if digest != item["model_file_sha256"]:
            raise ValueError(f"Drive-restored G{games} model hash differs from frozen V6.9 audit")
        node = torch.load(path, map_location="cpu", weights_only=False)
        expected = {"game_count": games, "games_completed": games, "board_size": 9,
                    "n_in_row": 5, "simulations_per_move": 400,
                    "optimizer_updates": games - 1, "update_count": games - 1}
        for key, value in expected.items():
            if int(node.get(key, -1)) != value:
                raise ValueError(f"G{games} checkpoint metadata mismatch for {key}")
        model = engine.ReferencePolicyValueNet(9, seed=590_501)
        model.load_policy_param(node["model_state"])
        model.network.eval()
        rows.append({
            "games": games, "sha256": digest,
            "path": path.relative_to(root).as_posix(),
            "board_size": 9, "n_in_row": 5,
            "environment_states": int(node["environment_states"]),
            "optimizer_updates": int(node["optimizer_updates"]),
            "simulations_per_move": int(node["simulations_per_move"]),
            "config_sha256": str(node["config_sha256"]),
            "training_state_sha256": item["training_state_sha256"],
            "source_phase": "V6.9 serial continuation",
            "source_commit": V6_9_COMMIT,
            "drive_snapshot_sha256": next(
                s["sha256"] for s in json.loads((root / "research/g_v6_9/results/drive_backup_status.json").read_text())["snapshots"]
                if s.get("games_completed") == games and s.get("kind") == "milestone"
            ),
        })
    if len({item["config_sha256"] for item in rows}) != 1:
        raise ValueError("12 frozen checkpoints do not share one AlphaZero training configuration")
    return rows


def _resource_metadata() -> dict[str, Any]:
    disk = shutil.disk_usage(ROOT)
    def read(path: str) -> str:
        try:
            return Path(path).read_text(encoding="utf-8").strip()
        except OSError:
            return "unknown"
    return {
        "cpu_visible": os.cpu_count(),
        "cpu_quota": read("/sys/fs/cgroup/cpu.max"),
        "cpu_stat": read("/sys/fs/cgroup/cpu.stat"),
        "memory_limit_bytes": read("/sys/fs/cgroup/memory.max"),
        "memory_current_bytes": read("/sys/fs/cgroup/memory.current"),
        "disk_total_bytes": disk.total,
        "disk_free_bytes": disk.free,
        "python": subprocess.check_output(["python", "--version"], text=True).strip(),
        "torch": str(torch.__version__),
        "torch_threads_preflight": torch.get_num_threads(),
        "torch_interop_threads_preflight": torch.get_num_interop_threads(),
        "cuda_available": bool(torch.cuda.is_available()),
        "evaluation_torch_threads": 3,
        "historical_v6_8_preflight": json.loads((ROOT / "research/g_v6_8/config/resources_preflight.json").read_text(encoding="utf-8")),
    }


def _refresh_progress(root: Path, last_game_id: str | None = None) -> dict[str, Any]:
    games_dir = root / ARTIFACT / "results/games"
    paths = sorted(games_dir.glob("*.json")) if games_dir.exists() else []
    ids = [path.stem for path in paths]
    total_cpu = sum(float(json.loads(path.read_text(encoding="utf-8")).get("total_cpu_seconds", 0.0)) for path in paths)
    progress = {
        "experiment_id": EXPERIMENT_ID,
        "source_commits": {"V6.8_history": V6_8_COMMIT, "V6.9_checkpoints": V6_9_COMMIT},
        "completed_game_ids": ids,
        "completed_games": len(ids),
        "planned_new_games": PLANNED_GAMES,
        "last_game_id": last_game_id,
        "cumulative_game_cpu_seconds": round(total_cpu, 6),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(root / ARTIFACT / "results/progress.json", progress)
    return progress


def _store_game(root: Path, row: dict[str, Any]) -> None:
    path = root / ARTIFACT / "results/games" / f"{row['game_id']}.json"
    atomic_json(path, row)
    _refresh_progress(root, row["game_id"])


def prepare_experiment(root: str | Path = ROOT) -> dict[str, Any]:
    root = Path(root).resolve()
    artifact = root / ARTIFACT
    for subdir in ("config", "models", "results/games", "results/summaries", "recovery/snapshots"):
        (artifact / subdir).mkdir(parents=True, exist_ok=True)
    historical_audit = _verify_v6_8_history(root)
    checkpoint_audit, drive_status = _load_v6_9_checkpoint_manifest(root)

    schedule = _load_v6_8_openings(root)
    copied_schedule = artifact / "config/opening_schedule.json"
    if copied_schedule.exists():
        saved = json.loads(copied_schedule.read_text(encoding="utf-8"))
        if saved.get("opening_schedule_sha256") != schedule.get("opening_schedule_sha256"):
            raise ValueError("existing V7.1 schedule was changed")
    else:
        shutil.copy2(root / "research/g_v6_8/config/opening_schedule.json", copied_schedule)
    for games in NEW_MODELS:
        src = root / "research/g_v6_9/models" / f"G{games}.pt"
        dst = artifact / "models" / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
        if sha_file(dst) != checkpoint_audit[games]["model_file_sha256"]:
            raise ValueError(f"staged G{games} model hash mismatch")

    manifest_models = _v7_model_entries(root, checkpoint_audit)
    manifest = {
        "experiment_id": EXPERIMENT_ID,
        "board_size": 9, "n_in_row": 5, "frozen": True,
        "simulation_budget_per_model_move": 400,
        "model_families_included": ["V6.8 history G5K-G20K", "V6.9 serial G25K-G50K"],
        "parallel_work_p6_models_included": False,
        "models": manifest_models,
    }
    atomic_json(artifact / "config/model_manifest.json", manifest)

    _configure_engine(root)
    # The adapter's first entry is G25K. The constant only protects against
    # accidental substitution of a different first model in the old helper.
    engine.G5000_SOURCE_SHA256 = manifest_models[6]["sha256"]
    registered = {
        "experiment_id": EXPERIMENT_ID,
        "branch": BRANCH,
        "base_commit": V6_9_COMMIT,
        "historical_evaluation_base_commit": V6_8_COMMIT,
        "models_frozen": True,
        "training": False,
        "included_models": list(ALL_MODELS),
        "new_models_evaluated": list(NEW_MODELS),
        "opponents": list(OPPONENTS),
        "planned_new_games": PLANNED_GAMES,
        "historical_games_reused": 960,
        "combined_games_expected": 1920,
        "pairs_per_condition": PAIRS_PER_CONDITION,
        "games_per_condition": GAMES_PER_CONDITION,
        "opening_schedule_sha256": schedule["opening_schedule_sha256"],
        "opponent_protocol": schedule["opponent_protocol"],
        "model_manifest_sha256": sha_file(artifact / "config/model_manifest.json"),
        "checkpoint_audit_sha256": sha_file(root / "research/g_v6_9/results/checkpoint_audit.json"),
        "v6_8_historical_audit": historical_audit,
        "drive_source_folder": drive_status.get("folder_id"),
        "registered_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    registration_path = artifact / "config/registration.json"
    if registration_path.exists():
        old = json.loads(registration_path.read_text(encoding="utf-8"))
        for key in ("experiment_id", "base_commit", "included_models", "planned_new_games", "opening_schedule_sha256"):
            if old.get(key) != registered.get(key):
                raise ValueError(f"existing V7.1 registration changed frozen field {key}")
    else:
        atomic_json(registration_path, registered)
    atomic_json(artifact / "config/resources_preflight.json", _resource_metadata())
    atomic_json(artifact / "results/historical_baseline.json", {
        "historical_commit": V6_8_COMMIT,
        "historical_games": historical_audit["audited_games"],
        "historical_audit": historical_audit,
        "scores_csv_sha256": sha_file(root / "research/g_v6_8/results/scores.csv"),
        "scores_csv_path": "research/g_v6_8/results/scores.csv",
        "opening_schedule_sha256": schedule["opening_schedule_sha256"],
        "historical_results_modified": False,
    })
    progress_path = artifact / "results/progress.json"
    if not progress_path.exists():
        _refresh_progress(root)
    return {
        "registration": registered,
        "models_verified": len(manifest_models),
        "new_models_verified_from_drive": len(NEW_MODELS),
        "historical_games_verified_read_only": historical_audit["audited_games"],
        "opening_groups": len(schedule["openings"]),
        "schedule_sha256": schedule["opening_schedule_sha256"],
        "resources": _resource_metadata(),
    }


def _configure_for_run(root: Path) -> tuple[dict, dict]:
    manifest = json.loads((root / ARTIFACT / "config/model_manifest.json").read_text(encoding="utf-8"))
    schedule = json.loads((root / ARTIFACT / "config/opening_schedule.json").read_text(encoding="utf-8"))
    _configure_engine(root)
    engine.MODELS = NEW_MODELS
    engine.G5000_SOURCE_SHA256 = manifest["models"][6]["sha256"]
    torch.set_num_threads(3)
    try:
        torch.set_num_interop_threads(3)
    except RuntimeError:
        pass
    return manifest, schedule


def run_preflight(root: str | Path = ROOT) -> dict[str, Any]:
    """Run four already-registered games that remain part of the 960."""
    root = Path(root).resolve()
    manifest, schedule = _configure_for_run(root)
    cache: dict[int, Any] = {}
    rows = []
    opening = schedule["openings"][0]
    color = "B"
    seed = int(schedule["seed"] * 100)
    model_hash = {int(row["games"]): row["sha256"] for row in manifest["models"]}
    for opponent in OPPONENTS:
        game_id = _game_id(25_000, opponent, 0, color)
        path = root / ARTIFACT / "results/games" / f"{game_id}.json"
        if path.is_file():
            row = json.loads(path.read_text(encoding="utf-8"))
            engine._verify_existing_header(row, games=25_000, opponent=opponent,
                                           opening=opening, color=color, expected_seed=seed,
                                           model_sha=model_hash[25_000])
        else:
            row = engine.play_match(root=root, games=25_000, opponent=opponent,
                                    opening=opening, opening_index=0, candidate_color=color,
                                    seed=seed, model_cache=cache)
            row.update({"game_id": game_id, "experiment_id": EXPERIMENT_ID,
                        "candidate": "G25000", "evaluation_branch": BRANCH,
                        "evaluation_base_commit": V6_9_COMMIT})
            _store_game(root, row)
        rows.append(row)
    by_opponent = {op: float(next(row["total_cpu_seconds"] for row in rows if row["opponent"] == op))
                   for op in OPPONENTS}
    normal_seconds = sum(by_opponent.values()) * 240
    result = {
        "official_pilot_games_included_in_960": [row["game_id"] for row in rows],
        "pilot_cpu_seconds_by_opponent": by_opponent,
        "pilot_cpu_seconds_total": sum(by_opponent.values()),
        "estimated_total_cpu_seconds_normal": normal_seconds,
        "estimated_cpu_hours": {"optimistic": normal_seconds * .75 / 3600,
                                "normal": normal_seconds / 3600,
                                "conservative": normal_seconds * 1.5 / 3600},
        "estimated_wall_hours_at_two_cpu_quota": {
            "optimistic": normal_seconds * .75 / 7200,
            "normal": normal_seconds / 7200,
            "conservative": normal_seconds * 1.5 / 7200},
        "estimate_method": "one G25000 game per opponent on the V6.8 registered opening, extrapolated to 240 games/opponent; 0.75x/1x/1.5x band",
        "torch_threads": torch.get_num_threads(),
        "estimated_new_games": PLANNED_GAMES,
        "models_load_verified": len(manifest["models"]),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(root / ARTIFACT / "results/preflight.json", result)
    return result


def run_batch(root: str | Path = ROOT, *, max_new_games: int = 40) -> dict[str, Any]:
    root = Path(root).resolve()
    manifest, schedule = _configure_for_run(root)
    result = engine.run_batch(root=root, max_new_games=max_new_games)
    progress = _refresh_progress(root, result.get("last_game_id"))
    result.update({"completed_games": progress["completed_games"],
                  "cumulative_game_cpu_seconds": progress["cumulative_game_cpu_seconds"],
                  "planned_games": PLANNED_GAMES})
    atomic_json(root / ARTIFACT / "results/last_batch.json", result)
    return result


def _bootstrap(values: list[float], seed: int) -> list[float]:
    return engine._bootstrap_ci(values, seed=seed)


def _summarize_new_condition(rows: list[dict], games: int, opponent: str,
                             historical_summaries: dict[tuple[int, str], dict]) -> dict[str, Any]:
    seed = int.from_bytes(hashlib.sha256(f"v7.1:{games}:{opponent}".encode()).digest()[:4], "big")
    result = engine._summarize(rows, seed=seed)
    opening_scores = {}
    schedule = json.loads((ROOT / ARTIFACT / "config/opening_schedule.json").read_text(encoding="utf-8"))
    for opening in schedule["openings"]:
        pair = [row for row in rows if row["opening_group_id"] == opening["opening_group_id"]]
        if len(pair) != 2 or {row["candidate_color"] for row in pair} != {"B", "W"}:
            raise ValueError("new condition is missing a paired color swap")
        opening_scores[opening["opening_group_id"]] = float(np.mean([row["points"] for row in pair]))
    result.update({
        "candidate": f"G{games}", "candidate_games": games,
        "candidate_model_sha256": next(row["candidate_model_sha256"] for row in rows),
        "opponent": opponent, "opening_scores": opening_scores,
        "phase": "v7.1-new",
    })
    for baseline_games in (5_000, 8_000, 10_000, 12_000, 16_000, 20_000):
        baseline = historical_summaries[(baseline_games, opponent)]["opening_scores"]
        diffs = [opening_scores[key] - baseline[key] for key in opening_scores]
        delta_seed = int.from_bytes(hashlib.sha256(
            f"v7.1-delta:{games}:{baseline_games}:{opponent}".encode()).digest()[:4], "big")
        result[f"same_opening_delta_vs_G{baseline_games}"] = float(np.mean(diffs))
        result[f"same_opening_delta_vs_G{baseline_games}_ci95"] = _bootstrap(diffs, delta_seed)
    return result


def _expected_new_meta(root: Path, manifest: dict, schedule: dict):
    hashes = {int(row["games"]): row["sha256"] for row in manifest["models"]}
    for games in NEW_MODELS:
        for opponent in OPPONENTS:
            for idx, opening in enumerate(schedule["openings"]):
                for color_index, color in enumerate(("B", "W")):
                    seed = int(schedule["seed"] * 100 + idx * 2 + color_index)
                    yield games, opponent, opening, idx, color, seed, hashes[games]


def audit(root: str | Path = ROOT) -> dict[str, Any]:
    root = Path(root).resolve()
    manifest, schedule = _configure_for_run(root)
    expected = list(_expected_new_meta(root, manifest, schedule))
    expected_ids = {_game_id(games, opponent, idx, color) for games, opponent, _, idx, color, _, _ in expected}
    if len(expected_ids) != PLANNED_GAMES:
        raise ValueError("registered V7.1 game ID schedule is not unique")
    games_dir = root / ARTIFACT / "results/games"
    found = sorted(games_dir.glob("*.json")) if games_dir.exists() else []
    actual_ids = {path.stem for path in found}
    missing, extra = expected_ids - actual_ids, actual_ids - expected_ids
    if missing or extra:
        raise ValueError(f"V7.1 raw game set mismatch: missing={len(missing)} extra={len(extra)}")
    by_condition: dict[tuple[int, str], list[dict]] = {}
    meta = {}
    for games, opponent, opening, idx, color, seed, digest in expected:
        meta[_game_id(games, opponent, idx, color)] = (games, opponent, opening, idx, color, seed, digest)
    for path in found:
        row = json.loads(path.read_text(encoding="utf-8"))
        games, opponent, opening, idx, color, seed, digest = meta[path.stem]
        if row.get("experiment_id") != EXPERIMENT_ID:
            raise ValueError(f"wrong V7.1 experiment ID in {path.name}")
        engine._verify_existing_header(row, games=games, opponent=opponent, opening=opening,
                                       color=color, expected_seed=seed, model_sha=digest)
        engine._replay_game(row, schedule)
        by_condition.setdefault((games, opponent), []).append(row)

    historical_summaries = {}
    history_dir = root / "research/g_v6_8/results/summaries"
    for games in ALL_MODELS[:6]:
        for opponent in OPPONENTS:
            name = engine._slug(opponent)
            summary = json.loads((history_dir / f"G{games}_{name}.json").read_text(encoding="utf-8"))
            if not summary.get("complete") or int(summary.get("games", -1)) != GAMES_PER_CONDITION:
                raise ValueError(f"historical G{games}/{opponent} summary is incomplete")
            historical_summaries[(games, opponent)] = summary

    summaries = []
    for games in NEW_MODELS:
        for opponent in OPPONENTS:
            rows = sorted(by_condition[(games, opponent)], key=lambda row: (row["opening_index"], row["candidate_color"]))
            if len(rows) != GAMES_PER_CONDITION or sum(row["candidate_color"] == "B" for row in rows) != 20:
                raise ValueError(f"G{games}/{opponent}: game count or color balance mismatch")
            summary = _summarize_new_condition(rows, games, opponent, historical_summaries)
            atomic_json(root / ARTIFACT / "results/summaries" / f"G{games}_{engine._slug(opponent)}.json", summary)
            summaries.append(summary)

    hist_ids = {p.stem for p in (root / "research/g_v6_8/results/games").glob("*.json")}
    if len(hist_ids) != 960 or hist_ids & actual_ids:
        raise ValueError("historical and new game IDs overlap or historical record count is not 960")
    history_audit = _verify_v6_8_history(root)
    result = {
        "experiment_id": EXPERIMENT_ID,
        "complete": len(found) == PLANNED_GAMES and len(hist_ids) == 960,
        "new_games": len(found), "historical_games_reused": len(hist_ids),
        "combined_games": len(found) + len(hist_ids),
        "new_unique_game_ids": len(actual_ids), "historical_unique_game_ids": len(hist_ids),
        "id_sets_disjoint": not bool(hist_ids & actual_ids),
        "legal_replays_new": len(found), "legal_replays_historical": history_audit["legal_replays"],
        "color_swapped_conditions": len(summaries) == 24 and all(row["games"] == 40 and row["paired_openings"] == 20 for row in summaries),
        "all_new_games_use_puct400": all(int(row["candidate_config"]["configured_simulations"]) == 400 for p in found
                                         for row in [json.loads(p.read_text(encoding="utf-8"))]),
        "conditions": len(summaries), "models_new": len(NEW_MODELS),
        "opponents": len(OPPONENTS), "opening_groups": PAIRS_PER_CONDITION,
        "opening_schedule_sha256": schedule["opening_schedule_sha256"],
        "historical_audit": history_audit,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(root / ARTIFACT / "results/audit.json", result)
    _write_search_performance(root)
    return result


def _all_summaries(root: Path) -> dict[tuple[int, str], dict]:
    values = {}
    for games in ALL_MODELS[:6]:
        for opponent in OPPONENTS:
            path = root / "research/g_v6_8/results/summaries" / f"G{games}_{engine._slug(opponent)}.json"
            values[(games, opponent)] = json.loads(path.read_text(encoding="utf-8"))
    for games in NEW_MODELS:
        for opponent in OPPONENTS:
            path = root / ARTIFACT / "results/summaries" / f"G{games}_{engine._slug(opponent)}.json"
            values[(games, opponent)] = json.loads(path.read_text(encoding="utf-8"))
    return values


def _historical_games_by_condition(root: Path) -> dict[tuple[int, str], list[dict]]:
    data: dict[tuple[int, str], list[dict]] = {}
    for path in (root / "research/g_v6_8/results/games").glob("*.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault((int(row["candidate_games"]), str(row["opponent"])), []).append(row)
    return data


def _write_search_performance(root: Path) -> dict[str, Any]:
    historical = _historical_games_by_condition(root)
    current: dict[tuple[int, str], list[dict]] = {}
    for path in (root / ARTIFACT / "results/games").glob("*.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        current.setdefault((int(row["candidate_games"]), str(row["opponent"])), []).append(row)
    comparisons = []
    for opponent in OPPONENTS:
        for label, conditions in (("V6.8 reused historical", historical), ("V7.1 new environment", current)):
            games_rows = [row for (model, opp), values in conditions.items() if opp == opponent for row in values]
            moves = [move for row in games_rows for move in row["moves"] if not move.get("opening") and move.get("actor") == opponent]
            if not moves:
                continue
            comparisons.append({
                "dataset": label, "opponent": opponent, "games": len(games_rows), "opponent_turns": len(moves),
                "mean_completed_depth": float(np.mean([float(move.get("search_depth", 0)) for move in moves])),
                "mean_nodes_per_move": float(np.mean([float(move.get("search_nodes", 0)) for move in moves])),
                "mean_cpu_seconds_per_move": float(np.mean([float(move.get("cpu_seconds", 0)) for move in moves])),
                "mean_elapsed_seconds_per_move": float(np.mean([float(move.get("elapsed_seconds", 0)) for move in moves])),
                "timeout_fraction": float(np.mean([bool(move.get("timed_out", False)) for move in moves])),
                "configured_budget_seconds": None if opponent == "A" else 0.05 if opponent in ("B@50ms", "C@50ms") else 0.2,
            })
    result = {"v6_8_preflight": json.loads((root / "research/g_v6_8/config/resources_preflight.json").read_text()),
              "v7_1_preflight": json.loads((root / ARTIFACT / "config/resources_preflight.json").read_text()),
              "opponent_search_comparison": comparisons}
    atomic_json(root / ARTIFACT / "results/search_environment_comparison.json", result)
    return result


def _group_composite(scores: dict[tuple[int, str], dict], games: int) -> dict[str, float]:
    ids = list(scores[(games, OPPONENTS[0])]["opening_scores"])
    return {opening_id: float(np.mean([scores[(games, opponent)]["opening_scores"][opening_id]
                                       for opponent in OPPONENTS])) for opening_id in ids}


def _write_charts_and_csv(root: Path, summaries: dict[tuple[int, str], dict]) -> dict[str, Any]:
    chart_dir = root / ARTIFACT / "charts"
    chart_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "Noto Sans CJK SC", "axes.unicode_minus": False})
    colors = {"A": "#2b6cb0", "B@50ms": "#dd6b20", "C@50ms": "#2f855a", "C@200ms": "#c53030"}
    x = np.array(ALL_MODELS, dtype=float) / 1000.0
    fig, ax = plt.subplots(figsize=(11, 6.5))
    for opponent in OPPONENTS:
        rows = [summaries[(games, opponent)] for games in ALL_MODELS]
        y = np.asarray([row["score_rate"] for row in rows])
        ci = np.asarray([row["paired_opening_bootstrap_ci95"] for row in rows])
        yerr = np.vstack([np.maximum(0, y - ci[:, 0]), np.maximum(0, ci[:, 1] - y)])
        ax.errorbar(x, y, yerr=yerr, marker="o", capsize=3, linewidth=2, color=colors[opponent], label=opponent)
    ax.set_ylim(0, 1)
    ax.set_xticks(x, [str(n) for n in ALL_MODELS])
    ax.set_ylabel("得分率（胜1、平0.5、负0）")
    ax.set_xlabel("累计自我对弈训练局数")
    ax.set_title("G5K–G50K 对四个对手的配对得分率（95%区间）")
    ax.grid(alpha=.25)
    ax.legend(title="对手")
    fig.tight_layout()
    fig.savefig(chart_dir / "four_opponent_growth_curve.png", dpi=170)
    plt.close(fig)

    composite_means = []
    composite_cis = []
    composite_by_model = {}
    for games in ALL_MODELS:
        composite_by_model[games] = _group_composite(summaries, games)
        values = list(composite_by_model[games].values())
        composite_means.append(float(np.mean(values)))
        seed = int.from_bytes(hashlib.sha256(f"v7.1-composite:{games}".encode()).digest()[:4], "big")
        composite_cis.append(engine._bootstrap_ci(values, seed=seed))
    fig, ax = plt.subplots(figsize=(10, 6))
    y = np.asarray(composite_means)
    ci = np.asarray(composite_cis)
    yerr = np.vstack([np.maximum(0, y - ci[:, 0]), np.maximum(0, ci[:, 1] - y)])
    ax.errorbar(x, y, yerr=yerr, marker="o", capsize=4, linewidth=2.5, color="#5b4b8a")
    ax.set_ylim(0, 1)
    ax.set_xticks(x, [str(n) for n in ALL_MODELS])
    ax.set_ylabel("四个对手等权平均得分率")
    ax.set_xlabel("累计自我对弈训练局数")
    ax.set_title("十二阶段四对手等权平均（描述性指标，非绝对排名）")
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(chart_dir / "equal_weight_growth_curve.png", dpi=170)
    plt.close(fig)

    composite_pair_deltas = {}
    for baseline in (5_000, 12_000, 20_000):
        differences = [composite_by_model[50_000][key] - composite_by_model[baseline][key]
                       for key in composite_by_model[50_000]]
        seed = int.from_bytes(hashlib.sha256(f"v7.1-g50-vs-g{baseline}".encode()).digest()[:4], "big")
        composite_pair_deltas[str(baseline)] = {"mean": float(np.mean(differences)),
                                                "ci95": engine._bootstrap_ci(differences, seed=seed)}
    atomic_json(root / ARTIFACT / "results/composite_paired_deltas.json", composite_pair_deltas)

    csv_path = root / ARTIFACT / "results/combined_scores.csv"
    fields = ["games", "opponent", "games_played", "wins", "draws", "losses", "score_rate", "ci95_low", "ci95_high",
              "black_score_rate", "white_score_rate", "mean_moves", "mean_candidate_cpu_seconds",
              "mean_opponent_cpu_seconds", "mean_candidate_decision_cpu_seconds",
              "delta_vs_G12000", "delta_G12000_ci95_low", "delta_G12000_ci95_high",
              "delta_vs_G20000", "delta_G20000_ci95_low", "delta_G20000_ci95_high"]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = __import__("csv").DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for games in ALL_MODELS:
            for opponent in OPPONENTS:
                s = summaries[(games, opponent)]
                ci = s.get("paired_opening_bootstrap_ci95", [None, None])
                old = games in ALL_MODELS[:6]
                delta12 = 0.0 if games == 12_000 else s.get("same_opening_delta_vs_G12000")
                ci12 = [0.0, 0.0] if games == 12_000 else s.get("same_opening_delta_vs_G12000_ci95")
                delta20 = 0.0 if games == 20_000 else s.get("same_opening_delta_vs_G20000")
                ci20 = [0.0, 0.0] if games == 20_000 else s.get("same_opening_delta_vs_G20000_ci95")
                writer.writerow({
                    "games": games, "opponent": opponent, "games_played": s["games"],
                    "wins": s["wins"], "draws": s["draws"], "losses": s["losses"],
                    "score_rate": f"{s['score_rate']:.8f}", "ci95_low": f"{ci[0]:.8f}", "ci95_high": f"{ci[1]:.8f}",
                    "black_score_rate": f"{s['black_score_rate']:.8f}", "white_score_rate": f"{s['white_score_rate']:.8f}",
                    "mean_moves": f"{s['mean_moves']:.4f}", "mean_candidate_cpu_seconds": f"{s['mean_candidate_cpu_seconds']:.6f}",
                    "mean_opponent_cpu_seconds": f"{s['mean_opponent_cpu_seconds']:.6f}",
                    "mean_candidate_decision_cpu_seconds": f"{s['mean_candidate_decision_cpu_seconds']:.6f}",
                    "delta_vs_G12000": "" if delta12 is None else f"{delta12:.8f}",
                    "delta_G12000_ci95_low": "" if ci12 is None else f"{ci12[0]:.8f}",
                    "delta_G12000_ci95_high": "" if ci12 is None else f"{ci12[1]:.8f}",
                    "delta_vs_G20000": "" if delta20 is None else f"{delta20:.8f}",
                    "delta_G20000_ci95_low": "" if ci20 is None else f"{ci20[0]:.8f}",
                    "delta_G20000_ci95_high": "" if ci20 is None else f"{ci20[1]:.8f}",
                })

    atomic_json(root / ARTIFACT / "results/composite_growth.json", {
        "models": [{"games": games, "equal_weight_score_rate": composite_means[i], "ci95": composite_cis[i]}
                   for i, games in enumerate(ALL_MODELS)],
        "paired_deltas_G50000": composite_pair_deltas,
        "interpretation": "descriptive equal-weight average across A/B/C; not a calibrated absolute strength rating",
    })
    return {"charts": [str(chart_dir / "four_opponent_growth_curve.png"),
                        str(chart_dir / "equal_weight_growth_curve.png")],
            "scores_csv": str(csv_path), "composite": composite_means,
            "composite_pair_deltas": composite_pair_deltas}


def report(root: str | Path = ROOT) -> dict[str, Any]:
    root = Path(root).resolve()
    audit_result = json.loads((root / ARTIFACT / "results/audit.json").read_text(encoding="utf-8"))
    if not audit_result.get("complete") or audit_result.get("combined_games") != 1920:
        raise ValueError("cannot report until all 960 new games and the 960-game history pass audit")
    summaries = _all_summaries(root)
    plot = _write_charts_and_csv(root, summaries)
    perf = json.loads((root / ARTIFACT / "results/search_environment_comparison.json").read_text(encoding="utf-8"))
    reg = json.loads((root / ARTIFACT / "config/registration.json").read_text(encoding="utf-8"))
    models = json.loads((root / ARTIFACT / "config/model_manifest.json").read_text(encoding="utf-8"))["models"]
    preflight = json.loads((root / ARTIFACT / "results/preflight.json").read_text(encoding="utf-8"))
    progress = json.loads((root / ARTIFACT / "results/progress.json").read_text(encoding="utf-8"))
    status_path = root / ARTIFACT / "results/drive_backup_status.json"
    drive = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    scores = {(games, opponent): summaries[(games, opponent)] for games in ALL_MODELS for opponent in OPPONENTS}
    table = ["| G训练局数 | A | B@50ms | C@50ms | C@200ms | 等权平均 |", "|---:|---:|---:|---:|---:|---:|"]
    stage_average = {}
    for games in ALL_MODELS:
        values = [float(scores[(games, opponent)]["score_rate"]) for opponent in OPPONENTS]
        average = float(np.mean(values))
        stage_average[games] = average
        table.append(f"| {games:,} | " + " | ".join(f"{value:.1%}" for value in values) + f" | {average:.1%} |")
    details = ["| G | 对手 | 胜-平-负 | 得分率 | 配对95%区间 | 黑方分 | 白方分 | G每局CPU(s) | 对手每局CPU(s) |",
               "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for games in ALL_MODELS:
        for opponent in OPPONENTS:
            s = scores[(games, opponent)]
            lo, hi = s["paired_opening_bootstrap_ci95"]
            details.append(f"| {games:,} | {opponent} | {s['wins']}-{s['draws']}-{s['losses']} | {s['score_rate']:.1%} | [{lo:.1%}, {hi:.1%}] | {s['black_score_rate']:.1%} | {s['white_score_rate']:.1%} | {s['mean_candidate_decision_cpu_seconds']:.3f} | {s['mean_opponent_cpu_seconds']:.3f} |")

    pairwise = []
    for baseline in (5_000, 12_000, 20_000):
        for opponent in OPPONENTS:
            new = scores[(50_000, opponent)]
            delta = new.get(f"same_opening_delta_vs_G{baseline}")
            ci = new.get(f"same_opening_delta_vs_G{baseline}_ci95")
            pairwise.append(f"| {baseline:,}→50,000 | {opponent} | {delta:+.1%} | [{ci[0]:+.1%}, {ci[1]:+.1%}] |")
    comp_deltas = json.loads((root / ARTIFACT / "results/composite_paired_deltas.json").read_text())
    perf_lines = ["| 对手 | 数据集 | 局数 | 对手平均深度 | 平均节点/步 | 平均CPU秒/步 | 平均墙钟秒/步 | 超时占比 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
    for item in perf["opponent_search_comparison"]:
        perf_lines.append(f"| {item['opponent']} | {item['dataset']} | {item['games']} | {item['mean_completed_depth']:.2f} | {item['mean_nodes_per_move']:.1f} | {item['mean_cpu_seconds_per_move']:.4f} | {item['mean_elapsed_seconds_per_move']:.4f} | {item['timeout_fraction']:.1%} |")
    new_games = [json.loads(path.read_text(encoding="utf-8")) for path in (root / ARTIFACT / "results/games").glob("*.json")]
    new_cpu = sum(float(row["total_cpu_seconds"]) for row in new_games)
    hist_cpu = sum(float(json.loads(path.read_text(encoding="utf-8")).get("total_cpu_seconds", 0.0))
                   for path in (root / "research/g_v6_8/results/games").glob("*.json"))
    cumulative_training = json.loads((root / "research/g_v6_9/results/progress.json").read_text())
    total_resume_link = drive.get("folder_url", "")
    latest_final = next((item for item in reversed(drive.get("snapshots", [])) if item.get("kind") == "final"), None)
    average_low = min(stage_average, key=stage_average.get)
    average_high = max(stage_average, key=stage_average.get)
    g50_vs_g20 = {opponent: scores[(50_000, opponent)] for opponent in OPPONENTS}
    estimate_normal = float(preflight["estimated_cpu_hours"]["normal"])
    estimate_multiple = (new_cpu / 3600.0 / estimate_normal) if estimate_normal > 0 else float("nan")
    # Raw arrays keep the exact model-by-opponent series and color summaries auditable.
    series = {str(games): {opponent: scores[(games, opponent)]["score_rate"] for opponent in OPPONENTS}
              for games in ALL_MODELS}
    atomic_json(root / ARTIFACT / "results/growth_summary.json", {
        "series": series, "equal_weight_average": stage_average,
        "top_average_stage": average_high, "lowest_average_stage": average_low,
        "new_evaluation_cpu_seconds": new_cpu, "historical_v6_8_evaluation_cpu_seconds": hist_cpu,
        "v6_9_additional_training_cpu_seconds": cumulative_training["new_training_cpu_seconds"],
        "paired_deltas_vs_G12K_G20K_G5K": comp_deltas,
    })
    report_text = f"""# WuziQ V7.1：G5K–G50K 最终棋力成长验收

## 摘要

- 本轮不训练、不修改权重。G25K、30K、35K、40K、45K、50K 六个串行检查点均从 V6.9 指定 Google Drive 目录逐包下载，在空目录恢复并校验完整 Adam、回放池、RNG 与计数；六个模型 SHA 与冻结清单一致。未加载 Work P6 并行模型。
- 新增对局 **960** 局；V6.8 历史对局 **960** 局只读复用，合计 **1,920** 局。
- 固定 V6.8 原 20 组开局、随机种子和黑白安排。每个新模型/对手条件 40 局、20 对换色局。
- 新对局实耗 CPU **{new_cpu / 3600:.2f} 小时**，V6.8 历史对局 CPU **{hist_cpu / 3600:.2f} 小时**。V6.9 为从 G20K 续训到 G50K 另耗 **{cumulative_training['new_training_cpu_seconds'] / 3600:.2f} CPU 小时**。
- 等权均值最高为 G{average_high:,}（{stage_average[average_high]:.1%}），最低为 G{average_low:,}（{stage_average[average_low]:.1%}）；等权均值只作描述，不能代替对各对手的单独判断。
- 全部 1,920 局的结论均为探索性。没有由训练损失推断棋力；对比 20 个开局组的配对 95% bootstrap 区间。

## 协议与运行环境

完全沿用 V6.8：9×9 连五，G 使用固定 PUCT-400；A 自然思考时间；B@50ms 为纯 Minimax、深度4、候选半径2；C@50ms / C@200ms 为 Alpha-Beta、max_depth=69、candidate_radius=2，超时时返回最后完整层。V6.8 原开局表 SHA-256：`{reg['opening_schedule_sha256']}`。

V6.8 运行条件记录为 `{perf['v6_8_preflight'].get('cpu_quota')}` CPU 配额、PyTorch {perf['v6_8_preflight'].get('torch_version')}、CPU 构建；V7.1 预检条件为 `{perf['v7_1_preflight'].get('cpu_quota')}`，PyTorch {perf['v7_1_preflight'].get('torch')}，GPU 可用={perf['v7_1_preflight'].get('cuda_available')}。硬件环境在 CPU 配额上匹配；限时 C/B 的深度、节点和耗时比较见下表，墙钟时间可能受调度影响。

V7.1 预检 G25K 每个对手各跑1局（计入960局），据此估算本轮总 CPU：常规 {preflight['estimated_cpu_hours']['normal']:.2f} 小时；乐观/保守 {preflight['estimated_cpu_hours']['optimistic']:.2f}/{preflight['estimated_cpu_hours']['conservative']:.2f} 小时。实际为 {new_cpu / 3600:.2f} 小时，为常规估计的 {estimate_multiple:.2f} 倍；预检低估了较长比赛的成本。预检使用 3 个 PyTorch intra/inter-op 线程，以匹配 V6.8 的 3 线程设置。

## 核心得分率表

{chr(10).join(table)}

![四位对手得分率随累计训练局数变化](charts/four_opponent_growth_curve.png)

![四对手等权平均得分率](charts/equal_weight_growth_curve.png)

等权均值最高和最低阶段分别为 G{average_high:,} 与 G{average_low:,}。这不是校准过的绝对棋力分数，不应跨不同对手难度直接当排名。

## 胜平负、颜色分项和配对区间

{chr(10).join(details)}

## G50K 相对早期模型的同开局差

| 对照 | 对手 | 配对得分率差 | 配对95%区间 |
|---|---|---:|---:|
{chr(10).join(pairwise)}

四对手等权同开局差：
{chr(10).join(f"- G{base}→G50K：{d['mean']:+.1%}，95%区间 [{d['ci95'][0]:+.1%}, {d['ci95'][1]:+.1%}]。" for base,d in comp_deltas.items())}

## 搜索环境核对

V6.8与V7.1每一步传统搜索的实测均值。限时对手“完成深度”仅描述实际搜索，不等于可跨机器泛化的速度指标。

{chr(10).join(perf_lines)}

若深度或耗时有差异，可能来自当前机器 CPU 频率/调度与旧环境的差别；两轮 cgroup 核数配额相同。棋力曲线按比赛实际结果报告，不对不同运行时条件作事后校正。

## 结论

1. **G20K→G50K：** 四对手等权同开局差为 {comp_deltas['20000']['mean']:+.1%}，95%区间 [{comp_deltas['20000']['ci95'][0]:+.1%}, {comp_deltas['20000']['ci95'][1]:+.1%}]，区间包含0，不能确认整体提升。分项中 B@50ms 为 {g50_vs_g20['B@50ms']['same_opening_delta_vs_G20000']:+.1%}，95%区间 [{g50_vs_g20['B@50ms']['same_opening_delta_vs_G20000_ci95'][0]:+.1%}, {g50_vs_g20['B@50ms']['same_opening_delta_vs_G20000_ci95'][1]:+.1%}]；这是本轮有明确正向证据的一项。对 A、C@50ms、C@200ms 的差值区间均包含0。
2. **G12K是否最好：** 按四对手等权描述性均值，G30K最高（{stage_average[30_000]:.1%}），G12K为 {stage_average[12_000]:.1%}、G50K为 {stage_average[50_000]:.1%}。因此 G12K 仍是此前重要检查点，但不是本轮观察到的最高均值；20组开局下，这些阶段差异尚不足以确定一个统计上唯一的最强模型。
3. **G50K相对G5K/G12K/G20K：** 等权同开局差依次为 {comp_deltas['5000']['mean']:+.1%}、{comp_deltas['12000']['mean']:+.1%}、{comp_deltas['20000']['mean']:+.1%}；三者的95%区间都包含0。分项差值见上表。G50K对 A 得分 {scores[(50_000, 'A')]['score_rate']:.1%}、对 B@50ms 得分 {scores[(50_000, 'B@50ms')]['score_rate']:.1%}，两者区间下限高于50%；对 C@50ms 得分 {scores[(50_000, 'C@50ms')]['score_rate']:.1%}，未显示超过该对手；对 C@200ms 得分 {scores[(50_000, 'C@200ms')]['score_rate']:.1%}，明显仍处下风。
4. **是否突破C：** 没有证据表明 G50K 突破 C@50ms 或 C@200ms。50K 对 C@50ms 为 {scores[(50_000, 'C@50ms')]['score_rate']:.1%}（95%区间 [{scores[(50_000, 'C@50ms')]['paired_opening_bootstrap_ci95'][0]:.1%}, {scores[(50_000, 'C@50ms')]['paired_opening_bootstrap_ci95'][1]:.1%}]）；对 C@200ms 为 {scores[(50_000, 'C@200ms')]['score_rate']:.1%}（[{scores[(50_000, 'C@200ms')]['paired_opening_bootstrap_ci95'][0]:.1%}, {scores[(50_000, 'C@200ms')]['paired_opening_bootstrap_ci95'][1]:.1%}]）。C@200ms 仍是清晰的实力瓶颈。
5. **训练收益：** V6.9 增加 30,000 局、520,079 个状态和 85.78 CPU 小时。与 G20K 相比，G50K 对 B@50ms 有正向配对差，但整体均值和其余三项区间跨0；相对 G5K、G12K 的等权差也都不能排除无变化。额外85.78 CPU小时没有带来可确认的全面棋力提升。
6. **平台期/波动：** 等权均值从 G5K 的 {stage_average[5_000]:.1%} 波动到 G30K 的 {stage_average[30_000]:.1%} 峰值，随后回到 G50K 的 {stage_average[50_000]:.1%}。曲线没有随训练局数单调上升；20个开局组仍不足以给小幅变化定性为稳定增长或退化。

## 原始结果、恢复和复现

- 新对局完整 JSON：`results/games/`（960局）；V6.8 原始 960 局保持在历史目录，本轮未改写。
- 统计表：[`results/combined_scores.csv`](results/combined_scores.csv)，包含48个模型/对手条件。
- 核验：[`results/audit.json`](results/audit.json)、[`results/search_environment_comparison.json`](results/search_environment_comparison.json)。
- 六个新增模型及其原始训练局数/权重哈希：[`config/model_manifest.json`](config/model_manifest.json)。
- 复现：`PYTHONPATH=. python scripts/run_g_v7_1.py --prepare`；随后按批执行 `--batch 40`；最后 `--audit`、`--report`。已完成局按唯一ID校验并跳过。
- Drive V7.1 专用恢复目录：{total_resume_link or '见 results/drive_backup_status.json'}；`results/drive_backup_status.json` 保存最新两份滚动快照及最终包的链接、SHA-256 与恢复验证状态。
- 完整性：新增960局及历史960局均完成逐步合法回放和胜负核验；ID集合无交集。
"""
    report_path = root / ARTIFACT / "REPORT.md"
    report_path.write_text(report_text, encoding="utf-8")
    return {"report": str(report_path), **plot, "new_games": len(new_games),
            "combined_games": audit_result["combined_games"], "new_cpu_seconds": new_cpu}


def _snapshot_files(root: Path) -> list[Path]:
    files: list[Path] = []
    artifact = root / ARTIFACT
    for subdir in ("config", "models", "results"):
        folder = artifact / subdir
        if folder.exists():
            files.extend(path for path in folder.rglob("*") if path.is_file() and path.suffix != ".tmp")
    # Keep the previous project's actual, immutable baseline needed for offline
    # merged analysis, but never duplicate the historical raw game directory.
    historical = root / "research/g_v6_8"
    for rel in (
        "config/model_manifest.json", "config/opening_schedule.json", "config/registration.json",
        "results/audit.json", "results/scores.csv",
    ):
        path = historical / rel
        if path.is_file():
            files.append(path)
    files.extend((
        root / "src/research/alphazero_g/v7_1_growth.py",
        root / "src/research/alphazero_g/v6_8_tournament.py",
        root / "src/research/alphazero_g/v5_evaluation.py",
        root / "src/research/alphazero_g/v5_reference.py",
        root / "src/ai.py", root / "src/gomoku.py",
        root / "scripts/run_g_v7_1.py", root / "scripts/restore_g_v7_1_snapshot.py",
        root / "scripts/register_g_v7_1_snapshot.py",
    ))
    third = root / "third_party/AlphaZero_Gomoku"
    if third.is_dir():
        files.extend(third.rglob("*.py"))
    missing = [path for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"recovery source is missing: {missing[0]}")
    return sorted(set(files))


def create_snapshot(root: str | Path = ROOT, *, label: str) -> dict[str, Any]:
    root = Path(root).resolve()
    if not label or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for ch in label):
        raise ValueError("snapshot label contains unsupported characters")
    progress_path = root / ARTIFACT / "results/progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    files = _snapshot_files(root)
    entries = [{"path": path.relative_to(root).as_posix(), "sha256": sha_file(path), "bytes": path.stat().st_size}
               for path in files]
    manifest = {
        "format_version": 1, "experiment_id": EXPERIMENT_ID, "label": label,
        "branch": BRANCH, "source_commits": {"V6.8": V6_8_COMMIT, "V6.9": V6_9_COMMIT},
        "completed_games": int(progress["completed_games"]), "planned_new_games": PLANNED_GAMES,
        "model_manifest_sha256": sha_file(root / ARTIFACT / "config/model_manifest.json"),
        "opening_schedule_sha256": json.loads((root / ARTIFACT / "config/opening_schedule.json").read_text())["opening_schedule_sha256"],
        "files": entries, "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    out = root / ARTIFACT / "recovery/snapshots" / f"{label}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr("V7_1_SNAPSHOT_MANIFEST.json", json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
        for path in files:
            archive.write(path, path.relative_to(root).as_posix())
    os.replace(temp, out)
    return {"path": str(out), "sha256": sha_file(out), "bytes": out.stat().st_size,
            "completed_games": manifest["completed_games"],
            "completed_game_ids": progress["completed_game_ids"],
            "cumulative_game_cpu_seconds": progress["cumulative_game_cpu_seconds"],
            "file_count": len(entries), "label": label}


def restore_snapshot_archive(archive_path: str | Path, destination: str | Path) -> dict[str, Any]:
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise ValueError("snapshot restore destination must be empty")
    with zipfile.ZipFile(archive_path, "r") as archive:
        if archive.testzip():
            raise ValueError("snapshot ZIP CRC check failed")
        manifest = json.loads(archive.read("V7_1_SNAPSHOT_MANIFEST.json"))
        for name in archive.namelist():
            member = PurePosixPath(name)
            if member.is_absolute() or ".." in member.parts:
                raise ValueError("unsafe archive member")
        archive.extractall(destination)
    for item in manifest["files"]:
        path = destination / item["path"]
        if not path.is_file() or path.stat().st_size != int(item["bytes"]) or sha_file(path) != item["sha256"]:
            raise ValueError(f"restored file failed SHA/size check: {item['path']}")
    progress_path = destination / ARTIFACT / "results/progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    count = len(list((destination / ARTIFACT / "results/games").glob("*.json")))
    if count != int(manifest["completed_games"]) or int(progress["completed_games"]) != count:
        raise ValueError("restored game set does not match snapshot progress")
    return {"valid": True, "empty_directory_restore": True, "label": manifest["label"],
            "completed_games": count, "checked_files": len(manifest["files"]),
            "archive_sha256": sha_file(archive_path)}


def register_snapshot(root: str | Path, row: dict[str, Any]) -> dict[str, Any]:
    root = Path(root).resolve()
    if row.get("sha256") != row.get("downloaded_sha256") or not row.get("empty_directory_restore"):
        raise ValueError("Drive snapshot must pass download hash and empty restore verification")
    progress_path = root / ARTIFACT / "results/progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    current_ids = set(progress["completed_game_ids"])
    snapshot_ids = set(row.get("completed_game_ids", []))
    if row.get("completed_game_ids") is not None:
        if len(snapshot_ids) != int(row["completed_games"]) or not snapshot_ids.issubset(current_ids):
            raise ValueError("snapshot game IDs do not match a verified subset of current progress")
    elif int(row["completed_games"]) > int(progress["completed_games"]):
        raise ValueError("snapshot is ahead of current progress")
    status_path = root / ARTIFACT / "results/drive_backup_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {
        "experiment_id": EXPERIMENT_ID, "folder_id": row["folder_id"], "folder_url": row["folder_url"], "snapshots": []}
    if row.get("folder_id") != status.get("folder_id"):
        raise ValueError("snapshot was uploaded outside the independent V7.1 Drive directory")
    if any(item.get("snapshot_id") == row.get("snapshot_id") for item in status["snapshots"]):
        raise ValueError("duplicate snapshot ID")
    row["drive_present"] = True
    status["snapshots"].append(row)
    status["latest_verified_snapshot"] = row["snapshot_id"]
    status["latest_games"] = int(row["completed_games"])
    status["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    atomic_json(status_path, status)
    progress.update({"last_verified_snapshot": row["snapshot_id"],
                     "last_snapshot_games": int(row["completed_games"]),
                     "last_snapshot_cpu_seconds": float(row.get("cumulative_game_cpu_seconds", 0.0)),
                     "snapshot_sha256": row["sha256"]})
    atomic_json(progress_path, progress)
    return {"status": status, "progress": progress}


def audit_drive_folder(root: str | Path = ROOT) -> dict[str, Any]:
    status_path = artifact_path(root) / "results/drive_backup_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    rolling_all = [row for row in status["snapshots"] if row.get("kind") == "rolling"]
    rolling = [row for row in rolling_all if row.get("drive_present", True)]
    finals = [row for row in status["snapshots"] if row.get("kind") == "final" and row.get("drive_present", True)]
    result = {"folder_id": status["folder_id"], "folder_url": status["folder_url"],
              "verified_snapshots": len(status["snapshots"]), "rolling_snapshots_uploaded": len(rolling_all),
              "rolling_snapshots_retained": len(rolling),
              "final_snapshots": len(finals), "latest_game_count": status["latest_games"],
              "recent_rolling": rolling[-2:], "final": finals[-1] if finals else None}
    return result

