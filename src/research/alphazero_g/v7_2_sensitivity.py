"""V7.2 PUCT-budget and replay-buffer sensitivity experiments.

This module keeps the V6.9 AlphaZero training loop and V6.8 match engine
unchanged except for an optional per-game observer used to account for replay
sample age. Experiment state is isolated under ``research/g_v7_2``.
"""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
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

from . import v5_evaluation as v5_eval
from . import v5_training
from . import v6_8_tournament as engine

ROOT = Path(__file__).resolve().parents[3]
ARTIFACT = Path("research/g_v7_2")
EXPERIMENT_ID = "wuziq-alphazero-g-v7-2-sensitivity"
BRANCH = "research/alphazero-g-v7-2-sensitivity"
TRAINING_BASE_COMMIT = "ee21194909002628318f7b0bb546aec63e8936d0"
EVALUATION_BASE_COMMIT = "aa6ce6725beb98fb917ccf406db87a67599e69dd"
G30_STATE_SHA256 = "e9a44473fe788d095bb72210f9093ff60ede59dcc8e107a55708fd90917c118d"
G30_MODEL_SHA256 = "fe8bfbac45ba1dcce090c48aedcbf7b1cac457ad3c21621192ad6f2dabc2cb2c"
G35_STATE_SHA256 = "91c6556a121d46de7c5cc6a70e395ee72174454cfede2766c0f3662183f5a07f"
G35_MODEL_SHA256 = "48ef2fde2dbe586932276003f2c57326882f007d45fd19eda56859c1b4235eec"
DRIVE_FOLDER_ID = "10FKHK0nENRxPJ0Ta96apvW2hOHcVqWZd"
DRIVE_FOLDER_URL = f"https://drive.google.com/drive/folders/{DRIVE_FOLDER_ID}"
OPENING_SEED = 720_201
OPENING_GROUPS = 20
OPENING_PLIES = 6
PUCT_BUDGETS = (400, 800, 1600, 3200)
E1_OPPONENTS = ("C@50ms", "C@200ms")
E2_OPPONENTS = ("A", "B@50ms", "C@50ms", "C@200ms")
MILESTONE_GAMES = (31_000, 32_000, 33_000, 34_000, 35_000)
BOARD_SIZE = 9
N_IN_ROW = 5
TRAINING_SEED = 590_502
SIMULATIONS_PER_TRAINING_MOVE = 400
BOOTSTRAP_REPS = 10_000


def sha_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    with temp.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temp, path)


def atomic_torch_save(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as handle:
        torch.save(value, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def artifact_path(root: str | Path = ROOT) -> Path:
    return Path(root).resolve() / ARTIFACT


def _source_paths(g30_state: str | Path | None = None,
                  g30_model: str | Path | None = None,
                  g35_state: str | Path | None = None,
                  g35_model: str | Path | None = None) -> dict[str, Path]:
    g30_root = Path("/tmp/wuziq-v7-2-g30000-restore")
    g35_root = Path("/tmp/wuziq-v7-2-g35000-restore")
    return {
        "g30_state": Path(g30_state) if g30_state else g30_root / "research/g_v6_9/checkpoints/reference400_empty/training_state.pt",
        "g30_model": Path(g30_model) if g30_model else g30_root / "research/g_v6_9/models/G30000.pt",
        "g35_state": Path(g35_state) if g35_state else g35_root / "research/g_v6_9/checkpoints/reference400_empty/training_state.pt",
        "g35_model": Path(g35_model) if g35_model else g35_root / "research/g_v6_9/models/G35000.pt",
    }


def _resource_metadata() -> dict[str, Any]:
    def read(path: str) -> str:
        try:
            return Path(path).read_text().strip()
        except OSError:
            return "unavailable"
    st = os.statvfs(ROOT)
    return {
        "visible_cpus": os.cpu_count(), "cpu_quota": read("/sys/fs/cgroup/cpu.max"),
        "cpu_stat": read("/sys/fs/cgroup/cpu.stat"),
        "memory_limit_bytes": read("/sys/fs/cgroup/memory.max"),
        "memory_current_bytes": read("/sys/fs/cgroup/memory.current"),
        "disk_free_bytes": st.f_bavail * st.f_frsize,
        "torch_version": str(torch.__version__), "cuda_available": bool(torch.cuda.is_available()),
        "torch_threads": torch.get_num_threads(), "drive_folder_id": DRIVE_FOLDER_ID,
    }


def _validate_training_payload(payload: dict[str, Any], *, games: int, states: int,
                               updates: int, state_sha: str, model_sha: str,
                               model_path: Path) -> dict[str, Any]:
    if int(payload.get("game_count", -1)) != games:
        raise ValueError(f"G{games} state has incorrect game count")
    if int(payload.get("environment_states", -1)) != states:
        raise ValueError(f"G{games} state has incorrect environment-state count")
    if int(payload.get("update_count", -1)) != updates:
        raise ValueError(f"G{games} state has incorrect Adam update count")
    if len(payload.get("optimizer_state", {}).get("state", {})) != 16:
        raise ValueError(f"G{games} optimizer is incomplete")
    if len(payload.get("replay_buffer", [])) != 10_000:
        raise ValueError(f"G{games} replay buffer is incomplete")
    for key in ("python_rng_state", "numpy_rng_state", "torch_rng_state"):
        if key not in payload:
            raise ValueError(f"G{games} is missing {key}")
    if sha_file(model_path) != model_sha:
        raise ValueError(f"G{games} model file SHA-256 mismatch")
    if state_sha and payload.get("config_sha256") != "ed39282807bc1d6a681ffa3afdeb4452587d117b29b18d372e06cb98c079d660":
        raise ValueError("checkpoint is not from the frozen reference training configuration")
    return {"games": games, "environment_states": states, "updates": updates,
            "replay_rows": len(payload["replay_buffer"]), "adam_slots": 16,
            "model_sha256": model_sha, "training_state_sha256": state_sha,
            "python_numpy_torch_rng_present": True}


def _equal_payload(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return (a.get("model_state", {}).keys() == b.get("model_state", {}).keys()
            and all(torch.equal(a["model_state"][k], b["model_state"][k]) for k in a["model_state"]))


def _register_openings(root: Path) -> dict[str, Any]:
    engine.ARTIFACT = ARTIFACT
    history = engine.scan_historical_openings(root)
    seen_keys = set(history["opening_keys"])
    selected = None
    selected_seed = None
    for seed in range(OPENING_SEED, OPENING_SEED + 1000):
        candidate = v5_eval.generate_opening_pool(size=BOARD_SIZE, n_in_row=N_IN_ROW,
                                                   groups=OPENING_GROUPS, plies=OPENING_PLIES,
                                                   seed=seed)
        keys = [v5_eval.opening_key(item["moves"], BOARD_SIZE) for item in candidate]
        if len(set(keys)) == OPENING_GROUPS and not (set(keys) & seen_keys):
            selected, selected_seed = candidate, seed
            break
    if selected is None:
        raise RuntimeError("no new opening schedule disjoint from indexed historical openings")
    for index, opening in enumerate(selected):
        opening["opening_group_id"] = f"v7.2-9x9-{selected_seed}-{index:03d}"
        opening["seed"] = selected_seed + index
        engine._validate_opening(opening)
    keys = [v5_eval.opening_key(item["moves"], BOARD_SIZE) for item in selected]
    if len(set(keys)) != OPENING_GROUPS or set(keys) & seen_keys:
        raise AssertionError("V7.2 opening pool is not unique and historically unseen")
    schedule = {
        "experiment_id": EXPERIMENT_ID, "seed": int(selected_seed),
        "board_size": BOARD_SIZE, "n_in_row": N_IN_ROW,
        "opening_plies": OPENING_PLIES, "pairs_per_condition": OPENING_GROUPS,
        "games_per_condition": OPENING_GROUPS * 2,
        "same_openings_for_E1_E2": True, "historical_d4_overlap": 0,
        "history_indexed_files": history["parsed_json_files"],
        "history_unique_openings": len(seen_keys), "openings": selected,
        "opening_schedule_sha256": hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest(),
        "opening_key_sha256s": [hashlib.sha256(k.encode()).hexdigest() for k in keys],
    }
    path = artifact_path(root) / "config/opening_schedule.json"
    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("opening_schedule_sha256") != schedule["opening_schedule_sha256"]:
            raise ValueError("registered V7.2 opening schedule cannot be changed")
        return saved
    atomic_json(path, schedule)
    return schedule


def _model_node_from_training(payload: dict[str, Any], *, arm: str, games: int) -> dict[str, Any]:
    return {
        "format_version": 1, "arm_id": arm, "board_size": BOARD_SIZE, "n_in_row": N_IN_ROW,
        "game_count": int(games), "games_completed": int(games),
        "environment_states": int(payload["environment_states"]),
        "optimizer_updates": int(payload["update_count"]), "update_count": int(payload["update_count"]),
        "simulations_per_move": SIMULATIONS_PER_TRAINING_MOVE,
        "model_state": {k: v.detach().cpu() for k, v in payload["model_state"].items()},
        "config_sha256": str(payload["config_sha256"]),
    }


def prepare_experiment(root: str | Path = ROOT, *, g30_state: str | Path | None = None,
                       g30_model: str | Path | None = None, g35_state: str | Path | None = None,
                       g35_model: str | Path | None = None) -> dict[str, Any]:
    root = Path(root).resolve()
    artifact = artifact_path(root)
    for folder in ("config", "models", "e1/results/games", "e1/results/summaries",
                   "e1/recovery/snapshots", "e2/checkpoints", "e2/raw/selfplay",
                   "e2/results/training", "e2/results/games", "e2/results/summaries",
                   "e2/results/replay_age", "e2/recovery/snapshots", "results/charts"):
        (artifact / folder).mkdir(parents=True, exist_ok=True)
    src = _source_paths(g30_state, g30_model, g35_state, g35_model)
    for name, path in src.items():
        if not path.is_file():
            raise FileNotFoundError(f"restored source input missing: {path} ({name})")
    if sha_file(src["g30_state"]) != G30_STATE_SHA256 or sha_file(src["g30_model"]) != G30_MODEL_SHA256:
        raise ValueError("G30000 source digest differs from the registered read-only Drive recovery")
    if sha_file(src["g35_state"]) != G35_STATE_SHA256 or sha_file(src["g35_model"]) != G35_MODEL_SHA256:
        raise ValueError("G35000 source digest differs from the V6.9 serial-run checkpoint")
    g30 = torch.load(src["g30_state"], map_location="cpu", weights_only=False)
    g35 = torch.load(src["g35_state"], map_location="cpu", weights_only=False)
    g30_validation = _validate_training_payload(g30, games=30_000, states=522_270,
        updates=29_999, state_sha=G30_STATE_SHA256, model_sha=G30_MODEL_SHA256, model_path=src["g30_model"])
    g35_validation = _validate_training_payload(g35, games=35_000, states=609_232,
        updates=34_999, state_sha=G35_STATE_SHA256, model_sha=G35_MODEL_SHA256, model_path=src["g35_model"])
    if g30["base_seed"] != TRAINING_SEED or g35["base_seed"] != TRAINING_SEED:
        raise ValueError("G30/G35 base training seeds differ")
    if g30["config_sha256"] != g35["config_sha256"]:
        raise ValueError("G30/G35 core training configs differ")
    if len(g30["replay_buffer"]) != 10_000 or len(g35["replay_buffer"]) != 10_000:
        raise ValueError("G30/G35 source replay capacities differ from the historical baseline")
    if not _equal_payload(g30, torch.load(src["g30_state"], map_location="cpu", weights_only=False)):
        raise AssertionError("G30 source model failed self-equality check")

    config_src = src["g30_state"].parents[2] / "config/reference_training_config.json"
    if not config_src.is_file():
        raise FileNotFoundError(config_src)
    config = json.loads(config_src.read_text(encoding="utf-8"))
    if config.get("config_sha256") != g30["config_sha256"] or int(config["training"]["buffer_size"]) != 10_000:
        raise ValueError("G30 source training config does not match its state")
    config_dest = artifact / "config/reference_training_config.json"
    if config_dest.exists() and config_dest.read_bytes() != config_src.read_bytes():
        raise ValueError("V7.2 training source config changed after registration")
    if not config_dest.exists():
        shutil.copy2(config_src, config_dest)

    # Retain immutable model-only checkpoints in the branch, while full Adam/replay
    # states remain in the Drive recovery stream.
    g30_model_dest = artifact / "models/G30000.pt"
    if not g30_model_dest.exists():
        shutil.copy2(src["g30_model"], g30_model_dest)
    g35_model_dest = artifact / "models/R1_G35000.pt"
    if not g35_model_dest.exists():
        shutil.copy2(src["g35_model"], g35_model_dest)
    if sha_file(g30_model_dest) != G30_MODEL_SHA256 or sha_file(g35_model_dest) != G35_MODEL_SHA256:
        raise ValueError("staged model weights changed")

    for arm, capacity in (("R2_buffer50000", 50_000), ("R3_buffer100000", 100_000)):
        state_path = artifact / "e2/checkpoints" / arm / "training_state.pt"
        if state_path.exists():
            payload = torch.load(state_path, map_location="cpu", weights_only=False)
            if payload.get("arm_id") != arm:
                raise ValueError(f"existing {arm} checkpoint has a mismatched arm id")
        else:
            payload = dict(g30)
            payload["arm_id"] = arm
            atomic_torch_save(state_path, payload)
        if payload["game_count"] < 30_000 or payload["game_count"] > 35_000:
            raise ValueError(f"{arm} state is outside its registered training range")
        if len(payload["replay_buffer"]) > capacity:
            raise ValueError(f"{arm} checkpoint replay exceeds its configured capacity")
        if not _equal_payload(payload, g30) and int(payload["game_count"]) == 30_000:
            raise ValueError(f"{arm} initial weights diverge from G30K")

    openings = _register_openings(root)
    variants = {}
    for arm, capacity in (("R1_historical_G35K", 10_000), ("R2_buffer50000", 50_000),
                          ("R3_buffer100000", 100_000)):
        changed = json.loads(config_dest.read_text(encoding="utf-8"))
        changed["training"]["buffer_size"] = capacity
        variants[arm] = {
            "buffer_capacity_augmented_rows": capacity,
            "training_config_sha256": hashlib.sha256(json.dumps(changed, sort_keys=True).encode()).hexdigest(),
            "source_core_config_sha256": config["config_sha256"],
        }
    model_manifest = {
        "experiment_id": EXPERIMENT_ID, "frozen_source": "G30000 full state",
        "board_size": BOARD_SIZE, "n_in_row": N_IN_ROW,
        "network": "V6 standard AlphaZero reference 4-plane CNN, 32/64/128 channels",
        "training_search_simulations": 400, "inference_search_noise": False,
        "models": [
            {"id": "G30000", "games": 30_000, "path": str(g30_model_dest.relative_to(root)),
             "sha256": sha_file(g30_model_dest), "environment_states": 522270,
             "optimizer_updates": 29999, "buffer_rows": 10000},
            {"id": "R1_G35000", "games": 35_000, "path": str(g35_model_dest.relative_to(root)),
             "sha256": sha_file(g35_model_dest), "environment_states": 609232,
             "optimizer_updates": 34999, "buffer_rows": 10000},
        ],
    }
    atomic_json(artifact / "config/model_manifest.json", model_manifest)
    registration_path = artifact / "config/registration.json"
    registration = {
        "experiment_id": EXPERIMENT_ID, "branch": BRANCH,
        "training_base_commit": TRAINING_BASE_COMMIT,
        "evaluation_base_commit": EVALUATION_BASE_COMMIT,
        "g30000_state_sha256": G30_STATE_SHA256, "g30000_model_sha256": G30_MODEL_SHA256,
        "g35000_reuse_state_sha256": G35_STATE_SHA256, "g35000_reuse_model_sha256": G35_MODEL_SHA256,
        "training": {"board_size": BOARD_SIZE, "n_in_row": N_IN_ROW,
            "simulations_per_move": 400, "batch_size": 512, "adam": True,
            "learning_rate": 0.002, "kl_target": 0.02, "epochs": 5,
            "augmentation_factor": 8, "opening_distribution": "empty board",
            "seed": TRAINING_SEED, "milestones": list(MILESTONE_GAMES),
            "max_additional_games_per_arm": 5000, "variable_only": "replay buffer capacity"},
        "arms": variants,
        "E1": {"budgets": list(PUCT_BUDGETS), "opponents": list(E1_OPPONENTS),
               "pairs_per_condition": OPENING_GROUPS, "games_per_condition": 40,
               "total_games": len(PUCT_BUDGETS)*len(E1_OPPONENTS)*OPENING_GROUPS*2,
               "root_noise": False, "c_puct": 5.0, "temperature": 1e-3},
        "E2": {"models": ["G30000", "R1_G35000", "R2_G35000", "R3_G35000"],
               "opponents": list(E2_OPPONENTS), "pairs_per_condition": OPENING_GROUPS,
               "games_per_condition": 40, "planned_games": 640,
               "reuse_from_E1": ["G30000 vs C@50ms at PUCT-400", "G30000 vs C@200ms at PUCT-400"]},
        "opening_schedule_sha256": openings["opening_schedule_sha256"],
        "drive_folder_id": DRIVE_FOLDER_ID, "drive_folder_url": DRIVE_FOLDER_URL,
        "registered_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if registration_path.exists():
        old = json.loads(registration_path.read_text(encoding="utf-8"))
        for key in ("experiment_id", "g30000_state_sha256", "g30000_model_sha256", "opening_schedule_sha256"):
            if old.get(key) != registration.get(key):
                raise ValueError(f"V7.2 registration immutable field changed: {key}")
        registration = old
    else:
        atomic_json(registration_path, registration)
    atomic_json(artifact / "config/resources_preflight.json", _resource_metadata())
    atomic_json(artifact / "results/source_validation.json", {
        "G30000": g30_validation, "R1_G35000": g35_validation,
        "R1_eligibility": {
            "reused": True, "source": "V6.9 serial reference400_empty arm",
            "same_G30000_parent_sha256": G30_STATE_SHA256,
            "same_seed": True, "same_core_config_sha256": True,
            "same_replay_capacity": True, "optimizer_and_rng_continued": True,
            "limitations": ["V6.9 did not preserve complete G31K-G34K full training states locally; only G35K is reused."],
        },
        "drive_source_folder_read_only": "https://drive.google.com/drive/folders/1Tk9gkA0MwzMMB6rueZB-IpFWLVrVx6Qq",
        "g30000_archive_sha256": "6c7725ae3963789c99e3801d322fc552e6d3df1604905bc27e70e17aa132008f",
        "g35000_archive_sha256": "ec55cf32e67f225f692981c41b68cba8eddb1ce91ccf205d0ca44ff8db5c82af",
    })
    return {"registration": registration, "models_verified": model_manifest["models"],
            "opening_groups": OPENING_GROUPS, "opening_schedule_sha256": openings["opening_schedule_sha256"],
            "resources": _resource_metadata()}


def _load_e2_config(artifact: Path, capacity: int) -> dict[str, Any]:
    config = json.loads((artifact / "config/reference_training_config.json").read_text(encoding="utf-8"))
    config["training"]["buffer_size"] = int(capacity)
    # Preserve the upstream core hash used by G30 to verify Adam/RNG continuation;
    # the separate V7.2 variant hash documents the sole experimental change.
    return config


def _read_training_state(artifact: Path, arm: str) -> tuple[Path, dict[str, Any]]:
    path = artifact / "e2/checkpoints" / arm / "training_state.pt"
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return path, payload


def _reconcile_age_events(artifact: Path, arm: str, checkpoint_games: int) -> list[dict[str, Any]]:
    event_path = artifact / "e2/results/training" / f"{arm}_replay_events.jsonl"
    if not event_path.exists():
        return []
    events = [json.loads(line) for line in event_path.read_text(encoding="utf-8").splitlines() if line]
    events = [event for event in events if int(event["game_count"]) <= checkpoint_games]
    temp = event_path.with_suffix(".jsonl.tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush(); os.fsync(handle.fileno())
    os.replace(temp, event_path)
    return events


def _age_callback(path: Path, arm: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    def observe(item: dict[str, Any]) -> None:
        event = {"arm": arm, **item, "recorded_at_utc": datetime.now(timezone.utc).isoformat()}
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush(); os.fsync(handle.fileno())
    return observe


def replay_age_summary(events: list[dict[str, Any]], *, current_games: int,
                       capacity: int, initial_rows: int = 10_000) -> dict[str, Any]:
    cohorts: deque[list[Any]] = deque()
    cohorts.append([None, min(initial_rows, capacity)])
    rows = cohorts[0][1]
    for event in events:
        added = int(event["augmented_rows_added"])
        if added:
            cohorts.append([int(event["game_count"]), added])
            rows += added
        excess = max(0, rows - capacity)
        while excess and cohorts:
            remove = min(excess, int(cohorts[0][1]))
            cohorts[0][1] -= remove
            rows -= remove
            excess -= remove
            if cohorts[0][1] == 0:
                cohorts.popleft()
    ages: list[tuple[int | None, int]] = []
    for game, count in cohorts:
        if count:
            ages.append((None if game is None else current_games - int(game), int(count)))
    bins = {"checkpoint_origin_unknown": 0, "0_99_games": 0, "100_499_games": 0,
            "500_999_games": 0, "1000_1999_games": 0, "2000_4999_games": 0, "5000_plus_games": 0}
    known_ages = []
    for age, count in ages:
        if age is None:
            bins["checkpoint_origin_unknown"] += count
            continue
        known_ages.extend([age] * count)
        label = ("0_99_games" if age < 100 else "100_499_games" if age < 500 else
                 "500_999_games" if age < 1000 else "1000_1999_games" if age < 2000 else
                 "2000_4999_games" if age < 5000 else "5000_plus_games")
        bins[label] += count
    return {"current_games": int(current_games), "capacity_augmented_rows": int(capacity),
            "buffer_rows_reconstructed": int(rows), "age_bins_rows": bins,
            "known_age_rows": len(known_ages),
            "mean_age_games_known_rows": float(np.mean(known_ages)) if known_ages else None,
            "median_age_games_known_rows": float(np.median(known_ages)) if known_ages else None,
            "initial_G30000_rows_age": "left-censored; original source game IDs were not stored"}


def _write_milestone(artifact: Path, arm: str, payload: dict[str, Any], games: int,
                     capacity: int) -> dict[str, Any]:
    arm_dir = artifact / "e2/checkpoints" / arm
    milestone_dir = arm_dir / "milestones"
    milestone_dir.mkdir(parents=True, exist_ok=True)
    full_path = milestone_dir / f"G{games}_training_state.pt"
    if not full_path.exists():
        shutil.copy2(arm_dir / "training_state.pt", full_path)
    state = torch.load(full_path, map_location="cpu", weights_only=False)
    if int(state["game_count"]) != games:
        raise ValueError(f"milestone {arm} G{games} is not at the registered game count")
    node = _model_node_from_training(state, arm=arm, games=games)
    model_path = artifact / "models" / f"{arm}_G{games}.pt"
    atomic_torch_save(model_path, node)
    event_path = artifact / "e2/results/training" / f"{arm}_replay_events.jsonl"
    events = _reconcile_age_events(artifact, arm, games)
    age = replay_age_summary(events, current_games=games, capacity=capacity)
    atomic_json(artifact / "e2/results/replay_age" / f"{arm}_G{games}.json", age)
    history_path = artifact / "e2/results/training" / f"{arm}.jsonl"
    recent = {}
    if history_path.exists():
        for line in history_path.read_text(encoding="utf-8").splitlines()[-250:]:
            row = json.loads(line)
            if int(row["game_id"].split("-")[-1]) + 1 == games:
                recent = row
    meta = {"arm": arm, "game_count": games, "environment_states": int(state["environment_states"]),
            "optimizer_updates": int(state["update_count"]), "replay_rows": len(state["replay_buffer"]),
            "buffer_capacity_augmented_rows": capacity,
            "lr_multiplier": float(state["lr_multiplier"]),
            "cumulative_training_cpu_seconds_in_state": float(state["cumulative_cpu_seconds"]),
            "model_path": str(model_path.relative_to(ROOT)), "model_sha256": sha_file(model_path),
            "full_state_path": str(full_path.relative_to(ROOT)), "full_state_sha256": sha_file(full_path),
            "loss": recent.get("loss"), "policy_loss": recent.get("policy_loss"),
            "value_loss": recent.get("value_loss"), "entropy": recent.get("entropy"),
            "replay_age": age}
    atomic_json(artifact / "e2/results/training" / f"{arm}_G{games}.json", meta)
    return meta


def train_batch(root: str | Path = ROOT, *, games_per_arm: int = 125) -> dict[str, Any]:
    """Advance R2 and R3 by the requested number of games; checkpoints per game."""
    root = Path(root).resolve()
    artifact = artifact_path(root)
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    starting_counts = {
        arm: int(_read_training_state(artifact, arm)[1]["game_count"])
        for arm in ("R2_buffer50000", "R3_buffer100000")
    }
    require_synchronized_counts(starting_counts)
    starts = {}
    results = {}
    for arm, capacity in (("R2_buffer50000", 50_000), ("R3_buffer100000", 100_000)):
        state_path, payload = _read_training_state(artifact, arm)
        starts[arm] = int(payload["game_count"])
        if starts[arm] in MILESTONE_GAMES:
            expected_milestone = artifact / "e2/checkpoints" / arm / "milestones" / f"G{starts[arm]}_training_state.pt"
            if not expected_milestone.exists():
                _write_milestone(artifact, arm, payload, starts[arm], capacity)
        if payload["game_count"] >= 35_000:
            continue
        _reconcile_age_events(artifact, arm, int(payload["game_count"]))
        current_games = int(payload["game_count"])
        target = min(35_000, current_games + int(games_per_arm))
        next_boundary = min((m for m in MILESTONE_GAMES if current_games < m <= target), default=None)
        if next_boundary is not None:
            target = int(next_boundary)
        config = _load_e2_config(artifact, capacity)
        event_path = artifact / "e2/results/training" / f"{arm}_replay_events.jsonl"
        result = v5_training.train_reference_arm(
            root, arm=arm, board_size=BOARD_SIZE, n_in_row=N_IN_ROW,
            simulations=SIMULATIONS_PER_TRAINING_MOVE, target_states=2_000_000,
            target_games=target, milestones=[], seed=TRAINING_SEED, config=config,
            artifact_dir=ARTIFACT / "e2", progress_experiment_id=f"{EXPERIMENT_ID}-E2",
            on_game_complete=_age_callback(event_path, arm),
        )
        state_path, payload = _read_training_state(artifact, arm)
        if int(payload["game_count"]) != target:
            raise ValueError(f"{arm} training batch stopped at {payload['game_count']} instead of {target}")
        events = _reconcile_age_events(artifact, arm, target)
        expected_rows = min(capacity, 10_000 + sum(int(e["augmented_rows_added"]) for e in events))
        if len(payload["replay_buffer"]) != expected_rows:
            raise ValueError(f"{arm} replay rows {len(payload['replay_buffer'])} != tracked {expected_rows}")
        results[arm] = {"from_games": starts[arm], "to_games": target,
                        "environment_states": int(payload["environment_states"]),
                        "optimizer_updates": int(payload["update_count"]),
                        "replay_rows": len(payload["replay_buffer"]),
                        "cumulative_training_cpu_seconds_in_state": float(payload["cumulative_cpu_seconds"]),
                        "result": result}
        atomic_json(artifact / "e2/results/training_progress.json", {
            "experiment_id": f"{EXPERIMENT_ID}-E2", "arm_progress": {
                name: int(_read_training_state(artifact, name)[1]["game_count"])
                for name in ("R2_buffer50000", "R3_buffer100000")},
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        })
        for milestone in MILESTONE_GAMES:
            if target == milestone:
                meta = _write_milestone(artifact, arm, payload, milestone, capacity)
                results[arm]["milestone"] = meta
    progress = {arm: int(_read_training_state(artifact, arm)[1]["game_count"])
                for arm in ("R2_buffer50000", "R3_buffer100000")}
    return {"games_per_arm_requested": games_per_arm, "starts": starts,
            "results": results, "progress": progress,
            "new_training_games": sum(progress[a] - starts[a] for a in progress),
            "resources": _resource_metadata()}


def require_synchronized_counts(counts: dict[str, int]) -> None:
    """Prevent paired arms from silently drifting after an interrupted batch."""
    required = {"R2_buffer50000", "R3_buffer100000"}
    if set(counts) != required:
        raise ValueError(f"training count map must contain {sorted(required)}")
    values = {int(value) for value in counts.values()}
    if len(values) != 1:
        raise ValueError(f"paired replay-buffer arms are not synchronized: {counts}")


def advance_arm_to(root: str | Path = ROOT, *, arm: str, target_games: int) -> dict[str, Any]:
    """Resume only a lagging arm to the other arm's saved game count.

    This is recovery orchestration only: the same checkpoint, config, seed,
    optimizer, replay buffer and per-game training function are used.
    """
    root = Path(root).resolve()
    artifact = artifact_path(root)
    capacities = {"R2_buffer50000": 50_000, "R3_buffer100000": 100_000}
    if arm not in capacities:
        raise ValueError(f"unknown training arm: {arm}")
    if not 30_000 < int(target_games) <= 35_000:
        raise ValueError("catch-up target must be between 30,001 and 35,000 games")
    other = "R3_buffer100000" if arm == "R2_buffer50000" else "R2_buffer50000"
    state_path, state = _read_training_state(artifact, arm)
    other_state = _read_training_state(artifact, other)[1]
    current = int(state["game_count"])
    if current >= int(target_games):
        raise ValueError(f"{arm} is already at {current}, target {target_games}")
    if int(other_state["game_count"]) != int(target_games):
        raise ValueError("catch-up target must equal the other arm's current game count")
    capacity = capacities[arm]
    events_path = artifact / "e2/results/training" / f"{arm}_replay_events.jsonl"
    _reconcile_age_events(artifact, arm, current)
    config = _load_e2_config(artifact, capacity)
    result = v5_training.train_reference_arm(
        root, arm=arm, board_size=BOARD_SIZE, n_in_row=N_IN_ROW,
        simulations=SIMULATIONS_PER_TRAINING_MOVE, target_states=2_000_000,
        target_games=int(target_games), milestones=[], seed=TRAINING_SEED, config=config,
        artifact_dir=ARTIFACT / "e2", progress_experiment_id=f"{EXPERIMENT_ID}-E2",
        on_game_complete=_age_callback(events_path, arm),
    )
    _, final_state = _read_training_state(artifact, arm)
    if int(final_state["game_count"]) != int(target_games):
        raise ValueError(f"{arm} catch-up stopped at {final_state['game_count']}")
    events = _reconcile_age_events(artifact, arm, int(target_games))
    expected_rows = min(capacity, 10_000 + sum(int(e["augmented_rows_added"]) for e in events))
    if len(final_state["replay_buffer"]) != expected_rows:
        raise ValueError("catch-up replay rows differ from recorded augmented-row events")
    if int(target_games) in MILESTONE_GAMES:
        _write_milestone(artifact, arm, final_state, int(target_games), capacity)
    progress = {name: int(_read_training_state(artifact, name)[1]["game_count"])
                for name in capacities}
    atomic_json(artifact / "e2/results/training_progress.json", {
        "experiment_id": f"{EXPERIMENT_ID}-E2", "arm_progress": progress,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    require_synchronized_counts(progress)
    return {"arm": arm, "from_games": current, "to_games": int(target_games),
            "progress": progress, "result": result, "replay_rows": len(final_state["replay_buffer"])}


def _development_openings(root: Path) -> dict[str, Any]:
    artifact = artifact_path(root)
    path = artifact / "config/development_opening_schedule.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    final = json.loads((artifact / "config/opening_schedule.json").read_text(encoding="utf-8"))
    final_keys = {v5_eval.opening_key(o["moves"], BOARD_SIZE) for o in final["openings"]}
    engine.ARTIFACT = ARTIFACT
    history = engine.scan_historical_openings(root)
    historic = set(history["opening_keys"])
    for seed in range(720_101, 721_101):
        candidate = v5_eval.generate_opening_pool(size=BOARD_SIZE, n_in_row=N_IN_ROW,
                                                   groups=4, plies=OPENING_PLIES, seed=seed)
        keys = {v5_eval.opening_key(o["moves"], BOARD_SIZE) for o in candidate}
        if len(keys) == 4 and not (keys & historic) and not (keys & final_keys):
            for i, opening in enumerate(candidate):
                opening["opening_group_id"] = f"v7.2-dev-9x9-{seed}-{i:03d}"
                opening["seed"] = seed + i
                engine._validate_opening(opening)
            result = {"experiment_id": EXPERIMENT_ID, "purpose": "intermediate checkpoint development evaluation",
                      "seed": seed, "board_size": BOARD_SIZE, "n_in_row": N_IN_ROW,
                      "opening_plies": OPENING_PLIES, "pairs_per_condition": 4,
                      "historical_d4_overlap": 0, "final_test_d4_overlap": 0,
                      "openings": candidate,
                      "opening_schedule_sha256": hashlib.sha256(json.dumps(candidate, sort_keys=True).encode()).hexdigest()}
            atomic_json(path, result)
            return result
    raise RuntimeError("could not create a disjoint four-opening development schedule")


def _configure_engine(root: Path, *, budget: int, model_id: str, model_path: Path,
                      model_games: int, model_sha: str, eval_artifact: Path) -> None:
    """Reuse the V6.8 rules, match loop, opponent adapters and tree instrumentation."""
    engine.ARTIFACT = eval_artifact.relative_to(root)
    engine.MODELS = (int(model_games),)
    engine.SIMULATIONS = int(budget)
    engine.BOARD_SIZE = BOARD_SIZE
    engine.N_IN_ROW = N_IN_ROW
    engine.OPENING_GROUPS = OPENING_GROUPS
    engine.SOURCE_COMMIT = TRAINING_BASE_COMMIT
    engine.G5000_SOURCE_SHA256 = model_sha
    active = {"model_id": model_id, "model_path": model_path, "budget": int(budget),
              "model_sha": model_sha, "games": int(model_games)}

    def path_override(_root: Path, _games: int) -> Path:
        return active["model_path"]

    def make_candidate(_root: Path, _games: int, cache: dict) -> dict[str, Any]:
        net_key = ("model", active["model_id"])
        if net_key not in cache:
            node = torch.load(active["model_path"], map_location="cpu", weights_only=False)
            net = engine.ReferencePolicyValueNet(BOARD_SIZE, seed=590_501)
            net.load_policy_param(node["model_state"])
            net.network.eval()
            cache[net_key] = net
        net = cache[net_key]
        player = engine.instrumented_player(net.policy_value_fn, c_puct=5.0,
                                            n_playout=active["budget"], is_selfplay=False)
        return {"kind": "G", "games": active["games"], "player": player}

    def game_id(_games: int, opponent: str, opening_index: int, color: str) -> str:
        return f"{active['model_id']}_PUCT{active['budget']}_vs_{engine._slug(opponent)}_o{opening_index:02d}_{color}"

    engine._model_path = path_override
    engine._make_candidate = make_candidate
    engine._game_id = game_id


def _condition_seed(schedule: dict[str, Any], opening_index: int, color: str) -> int:
    return int(schedule["seed"] * 100 + opening_index * 2 + (0 if color == "B" else 1))


def _opening_for(schedule: dict[str, Any], idx: int) -> dict[str, Any]:
    if "openings" in schedule:
        return schedule["openings"][idx]
    return schedule["opening_groups"][idx]


def _game_path(eval_artifact: Path, game_id: str) -> Path:
    path = eval_artifact / "results/games" / f"{game_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _registered_game_id(model_id: str, budget: int, opponent: str,
                        opening_index: int, color: str,
                        namespace: str | None = None) -> str:
    """Build a deterministic match ID, keeping development sets disjoint."""
    scope = f"_{namespace}" if namespace else ""
    return (f"{model_id}_PUCT{budget}_vs_{engine._slug(opponent)}"
            f"{scope}_o{opening_index:02d}_{color}")


def _verify_game_header(row: dict[str, Any], *, game_id: str, model_id: str,
                        model_sha: str, opponent: str, budget: int,
                        opening: dict[str, Any], index: int, color: str, seed: int) -> None:
    expected = {"game_id": game_id, "candidate_model_sha256": model_sha,
                "opponent": opponent, "candidate_color": color, "seed": seed,
                "opening_group_id": opening["opening_group_id"],
                "opening_index": index, "puct_budget": budget, "candidate_model_id": model_id}
    for key, value in expected.items():
        if row.get(key) != value:
            raise ValueError(f"existing game does not match registered schedule: {game_id} field={key}")
    if len(row.get("moves", [])) != int(row.get("move_count", -1)) or row.get("termination") not in {"five_in_row", "full_board"}:
        raise ValueError(f"incomplete game record {game_id}")


def _play_registered_game(root: Path, *, model_id: str, model_path: Path,
                          model_games: int, model_sha: str, opponent: str,
                          budget: int, schedule: dict[str, Any], opening_index: int,
                          color: str, cache: dict, eval_artifact: Path,
                          namespace: str | None = None) -> dict[str, Any]:
    opening = _opening_for(schedule, opening_index)
    seed = _condition_seed(schedule, opening_index, color)
    gid = _registered_game_id(model_id, budget, opponent, opening_index, color, namespace)
    path = _game_path(eval_artifact, gid)
    if path.is_file():
        row = json.loads(path.read_text(encoding="utf-8"))
        _verify_game_header(row, game_id=gid, model_id=model_id, model_sha=model_sha,
                            opponent=opponent, budget=budget, opening=opening,
                            index=opening_index, color=color, seed=seed)
        return row
    _configure_engine(root, budget=budget, model_id=model_id, model_path=model_path,
                      model_games=model_games, model_sha=model_sha, eval_artifact=eval_artifact)
    row = engine.play_match(root=root, games=model_games, opponent=opponent,
                            opening=opening, opening_index=opening_index,
                            candidate_color=color, seed=seed, model_cache=cache)
    row.update({"experiment_id": f"{EXPERIMENT_ID}-{eval_artifact.name.upper()}",
                "game_id": gid, "candidate_model_id": model_id,
                "candidate_model_sha256": model_sha, "puct_budget": int(budget),
                "candidate_games": int(model_games),
                "evaluation_branch": BRANCH, "training": False,
                "candidate_config": {**row["candidate_config"],
                    "configured_simulations": int(budget),
                    "actual_root_action_visits": int(budget - 1),
                    "c_puct": 5.0, "root_noise": False, "temperature": 1e-3}})
    atomic_json(path, row)
    return row


def _completed_ids(folder: Path) -> set[str]:
    return {path.stem for path in folder.glob("*.json")}


def _refresh_eval_progress(eval_artifact: Path, *, planned_games: int,
                           reused_games: int = 0, last_game_id: str | None = None) -> dict[str, Any]:
    paths = sorted((eval_artifact / "results/games").glob("*.json"))
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    value = {"experiment_id": f"{EXPERIMENT_ID}-{eval_artifact.name.upper()}",
             "completed_game_ids": [row["game_id"] for row in rows],
             "completed_games": len(rows), "reused_games": int(reused_games),
             "total_effective_games": len(rows) + int(reused_games),
             "planned_games": int(planned_games), "last_game_id": last_game_id,
             "cumulative_game_cpu_seconds": round(sum(float(r.get("total_cpu_seconds", 0)) for r in rows), 6),
             "updated_at_utc": datetime.now(timezone.utc).isoformat()}
    atomic_json(eval_artifact / "results/progress.json", value)
    return value


def run_e1_batch(root: str | Path = ROOT, *, max_new_games: int = 40) -> dict[str, Any]:
    root = Path(root).resolve()
    artifact = artifact_path(root)
    schedule = json.loads((artifact / "config/opening_schedule.json").read_text(encoding="utf-8"))
    model_path = artifact / "models/G30000.pt"
    model_sha = sha_file(model_path)
    eval_artifact = artifact / "e1"
    added, last = 0, None
    for budget in PUCT_BUDGETS:
        for opponent in E1_OPPONENTS:
            cache: dict[Any, Any] = {}
            for index in range(OPENING_GROUPS):
                for color in ("B", "W"):
                    gid = f"G30000_PUCT{budget}_vs_{engine._slug(opponent)}_o{index:02d}_{color}"
                    if _game_path(eval_artifact, gid).is_file():
                        _verify_game_header(json.loads(_game_path(eval_artifact, gid).read_text()),
                            game_id=gid, model_id="G30000", model_sha=model_sha, opponent=opponent,
                            budget=budget, opening=schedule["openings"][index], index=index,
                            color=color, seed=_condition_seed(schedule, index, color))
                        continue
                    if added >= max_new_games:
                        progress = _refresh_eval_progress(eval_artifact, planned_games=320)
                        return {"new_games": added, "last_game_id": last, "progress": progress}
                    row = _play_registered_game(root, model_id="G30000", model_path=model_path,
                        model_games=30_000, model_sha=model_sha, opponent=opponent, budget=budget,
                        schedule=schedule, opening_index=index, color=color, cache=cache,
                        eval_artifact=eval_artifact)
                    added += 1; last = row["game_id"]
    progress = _refresh_eval_progress(eval_artifact, planned_games=320, last_game_id=last)
    return {"new_games": added, "last_game_id": last, "progress": progress}


def _final_models(artifact: Path) -> list[dict[str, Any]]:
    rows = [
        {"id": "G30000", "games": 30_000, "path": artifact / "models/G30000.pt"},
        {"id": "R1_G35000", "games": 35_000, "path": artifact / "models/R1_G35000.pt"},
        {"id": "R2_buffer50000_G35000", "games": 35_000, "path": artifact / "models/R2_buffer50000_G35000.pt"},
        {"id": "R3_buffer100000_G35000", "games": 35_000, "path": artifact / "models/R3_buffer100000_G35000.pt"},
    ]
    for row in rows:
        if not Path(row["path"]).is_file():
            continue
        row["sha256"] = sha_file(row["path"])
    return rows


def run_e2_batch(root: str | Path = ROOT, *, max_new_games: int = 40) -> dict[str, Any]:
    root = Path(root).resolve()
    artifact = artifact_path(root)
    schedule = json.loads((artifact / "config/opening_schedule.json").read_text(encoding="utf-8"))
    e2_artifact = artifact / "e2"
    model_entries = _final_models(artifact)
    if len(model_entries) != 4:
        raise RuntimeError("R2/R3 G35K models are not both available yet")
    added, reused, last = 0, 0, None
    for model in model_entries:
        cache: dict[Any, Any] = {}
        for opponent in E2_OPPONENTS:
            budget = 400
            for index in range(OPENING_GROUPS):
                for color in ("B", "W"):
                    gid = f"{model['id']}_PUCT400_vs_{engine._slug(opponent)}_o{index:02d}_{color}"
                    # G30K/C at PUCT-400 is exactly the E1 S1 measurement.
                    if model["id"] == "G30000" and opponent in E1_OPPONENTS:
                        e1_id = f"G30000_PUCT400_vs_{engine._slug(opponent)}_o{index:02d}_{color}"
                        e1_path = artifact / "e1/results/games" / f"{e1_id}.json"
                        if e1_path.is_file():
                            row = json.loads(e1_path.read_text(encoding="utf-8"))
                            _verify_game_header(row, game_id=e1_id, model_id="G30000",
                                model_sha=model["sha256"], opponent=opponent, budget=400,
                                opening=schedule["openings"][index], index=index, color=color,
                                seed=_condition_seed(schedule, index, color))
                            reuse_path = e2_artifact / "results/reused_E1_games.jsonl"
                            prior = set()
                            if reuse_path.exists():
                                prior = {json.loads(line)["game_id"] for line in reuse_path.read_text().splitlines() if line}
                            if e1_id not in prior:
                                with reuse_path.open("a", encoding="utf-8") as handle:
                                    handle.write(json.dumps({"game_id": e1_id, "source": "e1/results/games/" + e1_path.name,
                                                             "model_id": model["id"], "opponent": opponent,
                                                             "puct_budget": 400}, sort_keys=True) + "\n")
                                    handle.flush(); os.fsync(handle.fileno())
                            reused += 1
                            continue
                    target_path = _game_path(e2_artifact, gid)
                    if target_path.is_file():
                        row = json.loads(target_path.read_text(encoding="utf-8"))
                        _verify_game_header(row, game_id=gid, model_id=model["id"],
                            model_sha=model["sha256"], opponent=opponent, budget=budget,
                            opening=schedule["openings"][index], index=index, color=color,
                            seed=_condition_seed(schedule, index, color))
                        continue
                    if added >= max_new_games:
                        progress = _refresh_eval_progress(e2_artifact, planned_games=640,
                                                         reused_games=80)
                        progress["run_reused"] = reused
                        return {"new_games": added, "reused_games": reused,
                                "last_game_id": last, "progress": progress}
                    row = _play_registered_game(root, model_id=model["id"], model_path=model["path"],
                        model_games=model["games"], model_sha=model["sha256"], opponent=opponent,
                        budget=budget, schedule=schedule, opening_index=index, color=color,
                        cache=cache, eval_artifact=e2_artifact)
                    added += 1; last = row["game_id"]
    progress = _refresh_eval_progress(e2_artifact, planned_games=640, reused_games=80,
                                      last_game_id=last)
    progress["run_reused"] = reused
    return {"new_games": added, "reused_games": reused, "last_game_id": last, "progress": progress}


def run_stage_evaluation(root: str | Path = ROOT, *, arm: str, games: int,
                         pairs: int = 4, max_new_games: int = 8) -> dict[str, Any]:
    root = Path(root).resolve()
    artifact = artifact_path(root)
    schedule = _development_openings(root)
    if pairs != 4:
        raise ValueError("V7.2 checkpoint development schedule is frozen at four opening pairs")
    state_path, state = _read_training_state(artifact, arm)
    if int(state["game_count"]) != games:
        raise ValueError("stage evaluation requested at the wrong checkpoint")
    model_id = f"{arm}_G{games}"
    model_path = artifact / "models" / f"{model_id}.pt"
    model_sha = sha_file(model_path)
    eval_artifact = artifact / "e2/stage_eval" / f"{model_id}"
    (eval_artifact / "results/games").mkdir(parents=True, exist_ok=True)
    added, last = 0, None
    cache: dict[Any, Any] = {}
    for index in range(pairs):
        for color in ("B", "W"):
            gid = _registered_game_id(model_id, 400, "C@200ms", index, color, "dev")
            path = _game_path(eval_artifact, gid)
            if path.is_file():
                _verify_game_header(json.loads(path.read_text()), game_id=gid, model_id=model_id,
                    model_sha=model_sha, opponent="C@200ms", budget=400,
                    opening=schedule["openings"][index], index=index, color=color,
                    seed=_condition_seed(schedule, index, color))
                continue
            if added >= max_new_games:
                break
            row = _play_registered_game(root, model_id=model_id, model_path=model_path,
                model_games=games, model_sha=model_sha, opponent="C@200ms", budget=400,
                schedule=schedule, opening_index=index, color=color,
                cache=cache, eval_artifact=eval_artifact, namespace="dev")
            added += 1; last = row["game_id"]
        if added >= max_new_games:
            break
    rows = [json.loads(p.read_text()) for p in sorted((eval_artifact / "results/games").glob("*.json"))]
    progress = _refresh_eval_progress(eval_artifact, planned_games=8, last_game_id=last)
    if len(rows) == 8:
        summary = engine._summarize(rows, seed=int(hashlib.sha256(model_id.encode()).hexdigest()[:8], 16))
        summary["complete"] = len(rows) == pairs * 2
        summary["evaluation_scope"] = "development"
        atomic_json(eval_artifact / "results/summary.json", summary)
    return {"model": model_id, "new_games": added, "progress": progress}


def run_preflight(root: str | Path = ROOT) -> dict[str, Any]:
    """Run small official pilots, measure CPU costs and register an 80-hour plan."""
    root = Path(root).resolve()
    artifact = artifact_path(root)
    registration = json.loads((artifact / "config/registration.json").read_text(encoding="utf-8"))
    baseline = torch.load(_source_paths()["g30_state"], map_location="cpu", weights_only=False)
    # One complete game at opening 0/black for every E1 cell. These pilots are
    # part of, and are not duplicated in, the registered 320-game tournament.
    schedule = json.loads((artifact / "config/opening_schedule.json").read_text(encoding="utf-8"))
    e1_artifact = artifact / "e1"
    e1_added = 0
    model_path = artifact / "models/G30000.pt"
    model_sha = sha_file(model_path)
    for budget in PUCT_BUDGETS:
        for opponent in E1_OPPONENTS:
            _play_registered_game(root, model_id="G30000", model_path=model_path,
                model_games=30_000, model_sha=model_sha, opponent=opponent, budget=budget,
                schedule=schedule, opening_index=0, color="B", cache={}, eval_artifact=e1_artifact)
            e1_added += 1
    e1_progress = _refresh_eval_progress(e1_artifact, planned_games=320)
    # 10 new self-play games per arm are counted as the first continuation step.
    start_progress = {arm: int(_read_training_state(artifact, arm)[1]["game_count"])
                      for arm in ("R2_buffer50000", "R3_buffer100000")}
    if all(value >= 30_010 for value in start_progress.values()):
        train_progress = start_progress
    else:
        train = train_batch(root, games_per_arm=10)
        train_progress = train["progress"]
    # Two rule-opponent pilots complement the C pilots above; they are E2 games.
    e2_artifact = artifact / "e2"
    e2_added = 0
    for opponent in ("A", "B@50ms"):
        _play_registered_game(root, model_id="G30000", model_path=model_path,
            model_games=30_000, model_sha=model_sha, opponent=opponent, budget=400,
            schedule=schedule, opening_index=0, color="B", cache={}, eval_artifact=e2_artifact)
        e2_added += 1
    e2_progress = _refresh_eval_progress(e2_artifact, planned_games=640, reused_games=0)
    e1_paths = list((artifact / "e1/results/games").glob("*.json"))
    e1_rows = [json.loads(p.read_text()) for p in e1_paths]
    e1_costs = {}
    for row in e1_rows:
        key = (int(row["puct_budget"]), str(row["opponent"]))
        e1_costs.setdefault(key, []).append(float(row["total_cpu_seconds"]))
    e1_normal = sum(float(np.mean(values)) * 40 for values in e1_costs.values())
    e2_rows = [json.loads(p.read_text()) for p in (artifact / "e2/results/games").glob("*.json")]
    e2_costs = {}
    for row in e2_rows:
        key = str(row["opponent"])
        e2_costs.setdefault(key, []).append(float(row["total_cpu_seconds"]))
    # 560 new E2 games: all four models vs A/B, but only the three G35 arms
    # vs C; G30/C at PUCT-400 is reused exactly from E1.
    e2_normal = (float(np.mean(e2_costs.get("A", [0.0]))) * 160
                 + float(np.mean(e2_costs.get("B@50ms", [0.0]))) * 160
                 + float(np.mean(e1_costs.get((400, "C@50ms"), [0.0]))) * 120
                 + float(np.mean(e1_costs.get((400, "C@200ms"), [0.0]))) * 120)
    g30_cpu_base = float(baseline["cumulative_cpu_seconds"])
    train_rates = {}
    for arm in ("R2_buffer50000", "R3_buffer100000"):
        _, payload = _read_training_state(artifact, arm)
        games_done = int(payload["game_count"]) - 30_000
        cpu = max(0.0, float(payload["cumulative_cpu_seconds"]) - g30_cpu_base)
        train_rates[arm] = {"games_done": games_done, "cpu_seconds": cpu,
                            "cpu_seconds_per_game": cpu / games_done if games_done else None}
    per_game = [x["cpu_seconds_per_game"] for x in train_rates.values() if x["cpu_seconds_per_game"]]
    avg_training_cpu = float(np.mean(per_game)) if per_game else 0.0
    training_normal = 10_000 * avg_training_cpu
    # 80 intermediate games plus four sets of 40 stage/end-state conditions
    # beyond the 560 new final games; use observed PUCT-400 match cost.
    puct400_costs = [float(r["total_cpu_seconds"]) for r in e1_rows if int(r["puct_budget"]) == 400]
    stage_eval_normal = (80 + 0) * (float(np.mean(puct400_costs)) if puct400_costs else 0.0)
    total_normal = e1_normal + e2_normal + training_normal + stage_eval_normal
    estimate = {"optimistic": total_normal * 0.75, "normal": total_normal,
                "conservative": total_normal * 1.6}
    mem_limit = int(_resource_metadata()["memory_limit_bytes"])
    # Estimate augmented tuple memory from the actual G30 replay sample sizes.
    row_bytes = sum(np.asarray(x).nbytes for x in baseline["replay_buffer"][0])
    projected_replay_bytes_100k = int(row_bytes * 100_000 * 1.45)
    resources = _resource_metadata()
    result = {
        "experiment_id": EXPERIMENT_ID, "preflight_complete": True,
        "official_pilot_games": {"E1": e1_added, "E2": e2_added,
                                  "E1_progress": e1_progress, "E2_progress": e2_progress},
        "training_pilot_games": {k: int(v) - 30_000 for k, v in train_progress.items()},
        "training_measured_cpu_per_game": train_rates,
        "E1_pilot_mean_cpu_seconds_by_budget_opponent": {
            f"{k[0]}:{k[1]}": float(np.mean(v)) for k, v in e1_costs.items()},
        "E2_pilot_mean_cpu_seconds_by_opponent": {
            k: float(np.mean(v)) for k, v in e2_costs.items()},
        "estimate_cpu_hours": {k: round(v / 3600, 2) for k, v in estimate.items()},
        "estimate_components_cpu_hours": {"E1": round(e1_normal/3600,2),
            "E2_final_new_games": round(e2_normal/3600,2),
            "R2_R3_training_remaining": round(training_normal/3600,2),
            "stage_checkpoint_evaluations": round(stage_eval_normal/3600,2)},
        "estimated_wall_hours_at_2_cpu_quota": {k: round(v/7200,2) for k,v in estimate.items()},
        "cpu_budget_hard_cap_hours": 80,
        "budget_fits": estimate["conservative"] <= 80*3600,
        "replay_memory_estimate": {"actual_sample_row_numpy_bytes": int(row_bytes),
            "R3_100k_rows_estimated_bytes_including_python_overhead": projected_replay_bytes_100k,
            "memory_limit_bytes": mem_limit},
        "resource_snapshot": resources,
        "basis": "Measured official game CPU from E1/E2 pilots and measured self-play training state cost; 0.75x/1.0x/1.6x variance band; 2-core CPU quota converts CPU to wall estimate.",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(artifact / "results/preflight.json", result)
    return result


def _snapshot_state(artifact: Path) -> dict[str, Any]:
    def progress(path: Path) -> dict[str, Any]:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"completed_games": 0}
    arms = {}
    for arm in ("R2_buffer50000", "R3_buffer100000"):
        state_path = artifact / "e2/checkpoints" / arm / "training_state.pt"
        if state_path.exists():
            payload = torch.load(state_path, map_location="cpu", weights_only=False)
            arms[arm] = {"games": int(payload["game_count"]), "states": int(payload["environment_states"]),
                         "updates": int(payload["update_count"]), "replay_rows": len(payload["replay_buffer"]),
                         "state_sha256": sha_file(state_path)}
    return {"E1": progress(artifact / "e1/results/progress.json"),
            "E2": progress(artifact / "e2/results/progress.json"),
            "training": arms}


def create_snapshot(root: str | Path = ROOT, *, label: str,
                    kind: str = "rolling") -> dict[str, Any]:
    """Package only code/config/results and full resumable optimizer states."""
    root = Path(root).resolve()
    artifact = artifact_path(root)
    if kind not in {"rolling", "milestone", "final", "initial"}:
        raise ValueError("unsupported snapshot kind")
    include: set[Path] = set()
    for subdir in ("config", "models", "results", "e1/results", "e2/results"):
        folder = artifact / subdir
        if folder.exists():
            include.update(p for p in folder.rglob("*") if p.is_file() and p.suffix not in {".tmp", ".npz"})
    for arm in ("R2_buffer50000", "R3_buffer100000"):
        state_path = artifact / "e2/checkpoints" / arm / "training_state.pt"
        if state_path.is_file():
            include.add(state_path)
        # Milestones are uploaded as separate verified Drive archives.  Keep
        # the final recovery package focused on the current full training
        # state; bundling every historical optimizer/replay state here can
        # exceed the Drive connector's single-download limit.
        if kind == "milestone":
            milestones = artifact / "e2/checkpoints" / arm / "milestones"
            if milestones.exists():
                # A milestone archive keeps only that checkpoint.
                selected = sorted(milestones.glob("G*_training_state.pt"))
                if label.startswith("G"):
                    selected = [p for p in selected if p.name.startswith(label + "_")]
                # At a milestone, the live resumable state and the immutable
                # milestone copy are byte-identical.  The live state is
                # already in the archive; omitting the duplicate keeps the
                # snapshot below Drive's single-file download limit.
                if state_path.is_file():
                    live_sha = sha_file(state_path)
                    selected = [p for p in selected if sha_file(p) != live_sha]
                include.update(selected)
    for code in (root / "src/research/alphazero_g/v7_2_sensitivity.py",
                 root / "src/research/alphazero_g/v5_training.py",
                 root / "src/research/alphazero_g/v6_8_tournament.py",
                 root / "scripts/run_g_v7_2.py", root / "scripts/restore_g_v7_2_snapshot.py"):
        if code.is_file():
            include.add(code)
    files = [{"path": str(p.relative_to(root)), "bytes": p.stat().st_size, "sha256": sha_file(p)}
             for p in sorted(include)]
    state = _snapshot_state(artifact)
    manifest = {"format_version": 1, "experiment_id": EXPERIMENT_ID, "branch": BRANCH,
        "kind": kind, "label": label, "base_commits": {"training": TRAINING_BASE_COMMIT,
        "evaluation": EVALUATION_BASE_COMMIT}, "registration_sha256": sha_file(artifact / "config/registration.json"),
        "file_count": len(files), "files": files, "progress": state,
        "code_commit": subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
        "created_at_utc": datetime.now(timezone.utc).isoformat()}
    output = artifact / "recovery/snapshots" / f"{label}.zip"
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr("V72_SNAPSHOT_MANIFEST.json", json.dumps(manifest, sort_keys=True, indent=2) + "\n")
        for path in sorted(include):
            archive.write(path, path.relative_to(root).as_posix())
    os.replace(temp, output)
    return {"path": str(output), "bytes": output.stat().st_size, "sha256": sha_file(output),
            "file_count": len(files), "kind": kind, "label": label, "progress": state}


def restore_snapshot_archive(archive_path: str | Path, destination: str | Path) -> dict[str, Any]:
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise ValueError("restore destination must be empty")
    archive_path = Path(archive_path)
    with zipfile.ZipFile(archive_path, "r") as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"snapshot ZIP CRC failure: {bad}")
        manifest = json.loads(archive.read("V72_SNAPSHOT_MANIFEST.json"))
        for name in archive.namelist():
            rel = Path(name)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError("snapshot contains an unsafe path")
        archive.extractall(destination)
    checked = 0
    for item in manifest["files"]:
        path = destination / item["path"]
        if not path.is_file() or path.stat().st_size != int(item["bytes"]) or sha_file(path) != item["sha256"]:
            raise ValueError(f"restored file failed integrity check: {item['path']}")
        checked += 1
    for arm, data in manifest["progress"].get("training", {}).items():
        state_path = destination / ARTIFACT / "e2/checkpoints" / arm / "training_state.pt"
        payload = torch.load(state_path, map_location="cpu", weights_only=False)
        if (int(payload["game_count"]) != int(data["games"])
                or int(payload["environment_states"]) != int(data["states"])
                or len(payload["replay_buffer"]) != int(data["replay_rows"])):
            raise ValueError(f"recovered {arm} state counters mismatch")
    return {"valid": True, "label": manifest["label"], "kind": manifest["kind"],
            "checked_files": checked, "archive_sha256": sha_file(archive_path),
            "training_progress": manifest["progress"].get("training", {})}


def register_drive_snapshot(root: str | Path = ROOT, *, row: dict[str, Any]) -> dict[str, Any]:
    if row.get("folder_id") != DRIVE_FOLDER_ID or not row.get("download_verified") or not row.get("empty_restore_verified"):
        raise ValueError("Drive snapshot registration requires verified download, hash and empty restore")
    if row.get("snapshot_sha256") is None or not row.get("snapshot_id"):
        raise ValueError("Drive snapshot registration lacks ID or SHA-256")
    root = Path(root).resolve()
    artifact = artifact_path(root)
    status_path = artifact / "results/drive_backup_status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {
        "experiment_id": EXPERIMENT_ID, "folder_id": DRIVE_FOLDER_ID,
        "folder_url": DRIVE_FOLDER_URL, "snapshots": []}
    if any(item.get("snapshot_id") == row["snapshot_id"] for item in status["snapshots"]):
        return status
    status["snapshots"].append(row)
    status["latest_verified_snapshot"] = row["snapshot_id"]
    status["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    atomic_json(status_path, status)
    return status


def _bootstrap_ci(values: list[float], *, seed: int) -> list[float]:
    rng = np.random.default_rng(int(seed))
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return [float("nan"), float("nan")]
    samples = rng.integers(0, len(array), size=(BOOTSTRAP_REPS, len(array)))
    means = array[samples].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def _paired_summary(rows: list[dict[str, Any]], *, seed: int) -> dict[str, Any]:
    if not rows:
        return {"games": 0, "complete": False}
    result = engine._summarize(rows, seed=seed)
    by_opening: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_opening.setdefault(str(row["opening_group_id"]), []).append(row)
    opening_scores = {}
    for opening, pair in sorted(by_opening.items()):
        if len(pair) != 2 or {row["candidate_color"] for row in pair} != {"B", "W"}:
            raise ValueError(f"incomplete exchange-of-colors pair for {opening}")
        opening_scores[opening] = float(np.mean([float(row["points"]) for row in pair]))
    result["opening_scores"] = opening_scores
    result["mean_candidate_simulations_per_decision"] = float(np.mean([
        m.get("configured_simulations", 0) for row in rows for m in row["moves"]
        if not m.get("opening") and str(m.get("actor", "")).startswith("G")]))
    result["mean_candidate_search_depth"] = float(np.mean([
        m.get("search_depth", 0) for row in rows for m in row["moves"]
        if not m.get("opening") and str(m.get("actor", "")).startswith("G")]))
    result["mean_candidate_nodes"] = float(np.mean([
        m.get("search_nodes", 0) for row in rows for m in row["moves"]
        if not m.get("opening") and str(m.get("actor", "")).startswith("G")]))
    result["mean_candidate_decision_seconds"] = float(np.mean([
        m.get("cpu_seconds", 0) for row in rows for m in row["moves"]
        if not m.get("opening") and str(m.get("actor", "")).startswith("G")]))
    result["mean_opponent_search_depth"] = float(np.mean([
        m.get("search_depth", 0) for row in rows for m in row["moves"]
        if not m.get("opening") and not str(m.get("actor", "")).startswith("G")]))
    result["mean_opponent_nodes"] = float(np.mean([
        m.get("search_nodes", 0) for row in rows for m in row["moves"]
        if not m.get("opening") and not str(m.get("actor", "")).startswith("G")]))
    return result


def _load_e1_rows(artifact: Path, *, budget: int | None = None,
                  opponent: str | None = None) -> list[dict[str, Any]]:
    rows = [json.loads(p.read_text(encoding="utf-8"))
            for p in (artifact / "e1/results/games").glob("*.json")]
    return [r for r in rows if (budget is None or int(r["puct_budget"]) == budget)
            and (opponent is None or r["opponent"] == opponent)]


def _condition_rows(artifact: Path, *, model_id: str, opponent: str) -> list[dict[str, Any]]:
    if model_id == "G30000" and opponent in E1_OPPONENTS:
        return _load_e1_rows(artifact, budget=400, opponent=opponent)
    folder = artifact / "e2/results/games"
    return [json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*.json")
            if json.loads(p.read_text(encoding="utf-8")).get("candidate_model_id") == model_id
            and json.loads(p.read_text(encoding="utf-8")).get("opponent") == opponent]


def audit(root: str | Path = ROOT) -> dict[str, Any]:
    """Replay every completed match and verify condition pairing/IDs."""
    root = Path(root).resolve()
    artifact = artifact_path(root)
    schedule = json.loads((artifact / "config/opening_schedule.json").read_text(encoding="utf-8"))
    development = _development_openings(root)
    all_ids: set[str] = set()
    counts = {"E1": 0, "E2_new": 0, "E2_reused": 0, "stage": 0}
    errors = []
    e1_rows = _load_e1_rows(artifact)
    for row in e1_rows:
        try:
            if row["game_id"] in all_ids:
                raise ValueError("duplicate match ID")
            all_ids.add(row["game_id"])
            engine.SIMULATIONS = int(row["puct_budget"])
            _verify_game_header(row, game_id=row["game_id"], model_id="G30000",
                model_sha=G30_MODEL_SHA256, opponent=row["opponent"], budget=int(row["puct_budget"]),
                opening=schedule["openings"][int(row["opening_index"])], index=int(row["opening_index"]),
                color=row["candidate_color"], seed=_condition_seed(schedule, int(row["opening_index"]), row["candidate_color"]))
            engine._replay_game(row, schedule)
        except Exception as exc:
            errors.append({"game_id": row.get("game_id"), "error": f"{type(exc).__name__}: {exc}"})
    counts["E1"] = len(e1_rows)
    e2_rows = [json.loads(p.read_text(encoding="utf-8"))
               for p in (artifact / "e2/results/games").glob("*.json")]
    for row in e2_rows:
        try:
            if row["game_id"] in all_ids:
                raise ValueError("duplicate match ID")
            all_ids.add(row["game_id"])
            engine.SIMULATIONS = 400
            model_id = row["candidate_model_id"]
            model = next(m for m in _final_models(artifact) if m["id"] == model_id)
            _verify_game_header(row, game_id=row["game_id"], model_id=model_id,
                model_sha=model["sha256"], opponent=row["opponent"], budget=400,
                opening=schedule["openings"][int(row["opening_index"])], index=int(row["opening_index"]),
                color=row["candidate_color"], seed=_condition_seed(schedule, int(row["opening_index"]), row["candidate_color"]))
            engine._replay_game(row, schedule)
        except Exception as exc:
            errors.append({"game_id": row.get("game_id"), "error": f"{type(exc).__name__}: {exc}"})
    counts["E2_new"] = len(e2_rows)
    reused_path = artifact / "e2/results/reused_E1_games.jsonl"
    reused = [json.loads(line) for line in reused_path.read_text().splitlines() if line] if reused_path.exists() else []
    counts["E2_reused"] = len({x["game_id"] for x in reused})
    stage_rows = []
    stage_root = artifact / "e2/stage_eval"
    for path in stage_root.glob("*/results/games/*.json") if stage_root.exists() else []:
        row = json.loads(path.read_text(encoding="utf-8")); stage_rows.append(row)
        try:
            if path.stem != row.get("game_id"):
                raise ValueError("game filename and embedded match ID differ")
            if row["game_id"] in all_ids:
                raise ValueError("duplicate match ID")
            all_ids.add(row["game_id"])
            engine.SIMULATIONS = 400
            engine._replay_game(row, development)
        except Exception as exc:
            errors.append({"game_id": row.get("game_id"), "error": f"{type(exc).__name__}: {exc}"})
    counts["stage"] = len(stage_rows)

    expected_e1 = len(PUCT_BUDGETS) * len(E1_OPPONENTS) * OPENING_GROUPS * 2
    expected_e2_new = 560
    expected_reuse = 80
    expected_stage = 2 * len(MILESTONE_GAMES) * 8
    e1_complete = True
    for budget in PUCT_BUDGETS:
        for opp in E1_OPPONENTS:
            cell = [r for r in e1_rows if int(r["puct_budget"]) == budget and r["opponent"] == opp]
            e1_complete &= len(cell) == 40 and {r["candidate_color"] for r in cell} == {"B", "W"}
    e2_complete = True
    model_ids = ["G30000", "R1_G35000", "R2_buffer50000_G35000", "R3_buffer100000_G35000"]
    for model_id in model_ids:
        for opp in E2_OPPONENTS:
            cell = _condition_rows(artifact, model_id=model_id, opponent=opp)
            e2_complete &= len(cell) == 40 and {r["candidate_color"] for r in cell} == {"B", "W"}
    stage_complete = all(len([r for r in stage_rows if r["candidate_model_id"] == f"{arm}_G{games}"]) == 8
                         for arm in ("R2_buffer50000", "R3_buffer100000") for games in MILESTONE_GAMES)
    result = {"experiment_id": EXPERIMENT_ID, "complete": bool(e1_complete and e2_complete and stage_complete and not errors),
        "expected": {"E1_unique_games": expected_e1, "E2_new_games": expected_e2_new,
                     "E2_reused_games": expected_reuse, "stage_games": expected_stage,
                     "unique_total_games": expected_e1 + expected_e2_new + expected_stage},
        "audited": {**counts, "unique_game_ids": len(all_ids),
                    "legal_replays": counts["E1"] + counts["E2_new"] + counts["stage"],
                    "reused_game_references": counts["E2_reused"]},
        "condition_completeness": {"E1": bool(e1_complete), "E2": bool(e2_complete), "stage": bool(stage_complete)},
        "opening_schedule_sha256": schedule["opening_schedule_sha256"],
        "error_count": len(errors), "errors": errors[:100],
        "audit_rule_engine": "v6_8_tournament._replay_game plus independent V5 plain-array rule oracle",
        "audited_at_utc": datetime.now(timezone.utc).isoformat()}
    atomic_json(artifact / "results/audit.json", result)
    return result


def summarize(root: str | Path = ROOT) -> dict[str, Any]:
    root = Path(root).resolve()
    artifact = artifact_path(root)
    summaries: dict[str, Any] = {"E1": [], "E2": [], "stage": [],
                                 "paired_differences": [], "capacity_differences": []}
    for budget in PUCT_BUDGETS:
        for opponent in E1_OPPONENTS:
            rows = [r for r in _load_e1_rows(artifact, budget=budget, opponent=opponent)]
            if rows:
                key = f"PUCT{budget}_{engine._slug(opponent)}"
                s = _paired_summary(rows, seed=int(hashlib.sha256(key.encode()).hexdigest()[:8], 16))
                s.update({"puct_budget": budget, "opponent": opponent, "model_id": "G30000"})
                atomic_json(artifact / "e1/results/summaries" / f"{key}.json", s)
                summaries["E1"].append(s)
    model_ids = ["G30000", "R1_G35000", "R2_buffer50000_G35000", "R3_buffer100000_G35000"]
    for model_id in model_ids:
        for opponent in E2_OPPONENTS:
            rows = _condition_rows(artifact, model_id=model_id, opponent=opponent)
            if rows:
                key = f"{model_id}_{engine._slug(opponent)}"
                s = _paired_summary(rows, seed=int(hashlib.sha256(key.encode()).hexdigest()[:8], 16))
                s.update({"model_id": model_id, "opponent": opponent, "puct_budget": 400})
                atomic_json(artifact / "e2/results/summaries" / f"{key}.json", s)
                summaries["E2"].append(s)
    # Intermediate checkpoints are a development-only, four-opening sample.
    stage_root = artifact / "e2/stage_eval"
    for result_dir in sorted(stage_root.glob("*/results")) if stage_root.exists() else []:
        rows = [json.loads(p.read_text(encoding="utf-8"))
                for p in sorted((result_dir / "games").glob("*.json"))]
        if rows:
            model_id = rows[0]["candidate_model_id"]
            key = f"stage_{model_id}"
            s = _paired_summary(rows, seed=int(hashlib.sha256(key.encode()).hexdigest()[:8], 16))
            s.update({"model_id": model_id, "opponent": "C@200ms", "puct_budget": 400,
                      "evaluation_scope": "development", "complete": len(rows) == 8})
            summaries["stage"].append(s)
    # Same-opening paired differences isolate replay-capacity effect from opening/colour.
    for opponent in E2_OPPONENTS:
        r1 = _condition_rows(artifact, model_id="R1_G35000", opponent=opponent)
        by = {mid: _condition_rows(artifact, model_id=mid, opponent=opponent)
              for mid in ("R2_buffer50000_G35000", "R3_buffer100000_G35000")}
        if len(r1) != 40:
            continue
        scores1 = {key: np.mean([r["points"] for r in r1 if r["opening_group_id"] == key])
                   for key in {r["opening_group_id"] for r in r1}}
        for model_id, rows in by.items():
            if len(rows) != 40:
                continue
            scores = {key: np.mean([r["points"] for r in rows if r["opening_group_id"] == key])
                      for key in {r["opening_group_id"] for r in rows}}
            diffs = [float(scores[k] - scores1[k]) for k in sorted(scores1)]
            seed = int(hashlib.sha256(f"v72:{model_id}:{opponent}:vsR1".encode()).hexdigest()[:8], 16)
            item = {"model_id": model_id, "baseline": "R1_G35000", "opponent": opponent,
                    "paired_openings": len(diffs), "mean_same_opening_score_difference": float(np.mean(diffs)),
                    "paired_bootstrap_ci95": _bootstrap_ci(diffs, seed=seed),
                    "difference_definition": "mean over 20 opening pairs of (challenger's two-color score - R1's two-color score)"}
            summaries["paired_differences"].append(item)
        # Direct same-opening comparison between the two new replay capacities.
        r2_rows = by["R2_buffer50000_G35000"]
        r3_rows = by["R3_buffer100000_G35000"]
        if len(r2_rows) == 40 and len(r3_rows) == 40:
            score_by_model = {}
            for model_id, rows in (("R2_buffer50000_G35000", r2_rows),
                                   ("R3_buffer100000_G35000", r3_rows)):
                score_by_model[model_id] = {
                    key: float(np.mean([r["points"] for r in rows if r["opening_group_id"] == key]))
                    for key in {r["opening_group_id"] for r in rows}}
            diffs = [score_by_model["R3_buffer100000_G35000"][key]
                     - score_by_model["R2_buffer50000_G35000"][key]
                     for key in sorted(score_by_model["R2_buffer50000_G35000"])]
            seed = int(hashlib.sha256(f"v72:R3-vs-R2:{opponent}".encode()).hexdigest()[:8], 16)
            summaries["capacity_differences"].append({
                "higher_capacity": "R3_buffer100000_G35000",
                "lower_capacity": "R2_buffer50000_G35000", "opponent": opponent,
                "paired_openings": len(diffs), "mean_same_opening_score_difference": float(np.mean(diffs)),
                "paired_bootstrap_ci95": _bootstrap_ci(diffs, seed=seed),
                "difference_definition": "R3 minus R2, each opening score averages the two color-swapped games",
            })
    atomic_json(artifact / "results/summary.json", summaries)
    return summaries


def make_charts(root: str | Path = ROOT, summaries: dict[str, Any] | None = None) -> list[str]:
    root = Path(root).resolve()
    artifact = artifact_path(root)
    summaries = summaries or summarize(root)
    # Ensure Chinese labels render on the Linux research runtime.
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    chart_dir = artifact / "results/charts"
    chart_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    for opponent, color in (("C@50ms", "#2a6fbb"), ("C@200ms", "#c25e32")):
        rows = sorted([r for r in summaries["E1"] if r["opponent"] == opponent], key=lambda x: x["puct_budget"])
        if not rows:
            continue
        x = [r["puct_budget"] for r in rows]
        y = [r["score_rate"] for r in rows]
        ci = [r["paired_opening_bootstrap_ci95"] for r in rows]
        err = np.array([[max(0, a-b) for a,b in zip(y, [c[0] for c in ci])],
                        [max(0, b-a) for a,b in zip(y, [c[1] for c in ci])]])
        ax.errorbar(x, y, yerr=err, marker="o", linewidth=2, capsize=4, label=opponent, color=color)
    ax.set_xscale("log", base=2); ax.set_xticks(list(PUCT_BUDGETS), labels=[str(x) for x in PUCT_BUDGETS])
    ax.set_ylim(0, 1); ax.set_xlabel("PUCT 配置模拟次数/步"); ax.set_ylabel("配对得分率")
    ax.set_title("G30K 实战搜索预算与棋力（95% 配对 bootstrap 区间）")
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    path = chart_dir / "e1_puct_budget_vs_score.png"; fig.savefig(path, dpi=170); plt.close(fig); paths.append(str(path))
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    for opponent, color in (("C@50ms", "#2a6fbb"), ("C@200ms", "#c25e32")):
        rows = sorted([r for r in summaries["E1"] if r["opponent"] == opponent], key=lambda x: x["puct_budget"])
        if rows:
            ax.plot([r["puct_budget"] for r in rows], [r.get("mean_candidate_decision_seconds", 0) for r in rows],
                    marker="o", linewidth=2, label=opponent, color=color)
    ax.set_xscale("log", base=2); ax.set_xticks(list(PUCT_BUDGETS), labels=[str(x) for x in PUCT_BUDGETS])
    ax.set_yscale("log"); ax.set_xlabel("PUCT 配置模拟次数/步"); ax.set_ylabel("单步平均 CPU 秒（对局中）")
    ax.set_title("PUCT 搜索计算成本趋势"); ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    path = chart_dir / "e1_puct_budget_vs_cpu.png"; fig.savefig(path, dpi=170); plt.close(fig); paths.append(str(path))
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    ordered = [("R1_G35000", "10K 基准"), ("R2_buffer50000_G35000", "50K"),
               ("R3_buffer100000_G35000", "100K")]
    for opponent, color in zip(E2_OPPONENTS, ("#2878b5", "#45a778", "#d39132", "#b45252")):
        ys, lows, highs = [], [], []
        for model_id, _label in ordered:
            r = next((x for x in summaries["E2"] if x["model_id"] == model_id and x["opponent"] == opponent), None)
            ys.append(r["score_rate"] if r else np.nan)
            ci = r["paired_opening_bootstrap_ci95"] if r else [np.nan, np.nan]
            lows.append(ci[0] if r else np.nan); highs.append(ci[1] if r else np.nan)
        y = np.asarray(ys, dtype=float)
        err = np.vstack([np.maximum(0, y-np.asarray(lows)), np.maximum(0, np.asarray(highs)-y)])
        ax.errorbar(range(3), y, yerr=err, marker="o", capsize=3, linewidth=2, label=opponent, color=color)
    ax.set_xticks(range(3), [x[1] for x in ordered]); ax.set_ylim(0, 1)
    ax.set_xlabel("回放池容量（增强后样本行）"); ax.set_ylabel("配对得分率")
    ax.set_title("G35K 检查点：回放池容量与对战成绩")
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    path = chart_dir / "e2_replay_capacity_vs_score.png"; fig.savefig(path, dpi=170); plt.close(fig); paths.append(str(path))
    return paths


def write_report(root: str | Path = ROOT) -> dict[str, Any]:
    root = Path(root).resolve()
    artifact = artifact_path(root)
    stage_root = artifact / "e2/stage_eval"
    audit_result = audit(root)
    summaries = summarize(root)
    charts = make_charts(root, summaries)
    registration = json.loads((artifact / "config/registration.json").read_text(encoding="utf-8"))
    preflight_path = artifact / "results/preflight.json"
    preflight = json.loads(preflight_path.read_text()) if preflight_path.exists() else {}
    def fmt(rows: list[dict[str, Any]], labels: list[str]) -> str:
        lines = ["| 模型/预算 | 对手 | W-D-L | 得分率 | 配对95%区间 | 候选单步CPU秒 | 对手搜索深度/节点 |", "|---|---|---:|---:|---:|---:|---:|"]
        for r in rows:
            ci = r.get("paired_opening_bootstrap_ci95", [float("nan"), float("nan")])
            lines.append(f"| {r.get('model_id', r.get('puct_budget'))} | {r['opponent']} | {r.get('wins',0)}-{r.get('draws',0)}-{r.get('losses',0)} | {r.get('score_rate',float('nan')):.1%} | {ci[0]:.1%}–{ci[1]:.1%} | {r.get('mean_candidate_decision_seconds',float('nan')):.3f} | {r.get('mean_opponent_search_depth',float('nan')):.1f} / {r.get('mean_opponent_nodes',float('nan')):.0f} |")
        return "\n".join(lines)
    e1_markdown = fmt(summaries["E1"], [])
    e2_markdown = fmt(summaries["E2"], [])
    diff_lines = ["| 对手 | 对比模型 | 相对R1同开局得分差 | 配对95%区间 |", "|---|---|---:|---:|"]
    for row in summaries["paired_differences"]:
        ci = row["paired_bootstrap_ci95"]
        diff_lines.append(f"| {row['opponent']} | {row['model_id']} | {row['mean_same_opening_score_difference']:+.1%} | {ci[0]:+.1%}–{ci[1]:+.1%} |")
    capacity_diff_lines = ["| 对手 | R3(100K)-R2(50K)同开局得分差 | 配对95%区间 |", "|---|---:|---:|"]
    for row in summaries["capacity_differences"]:
        ci = row["paired_bootstrap_ci95"]
        capacity_diff_lines.append(f"| {row['opponent']} | {row['mean_same_opening_score_difference']:+.1%} | {ci[0]:+.1%}–{ci[1]:+.1%} |")
    training_rows = []
    model_ids = ["G30000", "R1_G35000", "R2_buffer50000_G35000", "R3_buffer100000_G35000"]
    for arm in ("R2_buffer50000", "R3_buffer100000"):
        for games in MILESTONE_GAMES:
            p = artifact / "e2/results/training" / f"{arm}_G{games}.json"
            if not p.exists():
                continue
            meta = json.loads(p.read_text(encoding="utf-8"))
            cpu = float(meta["cumulative_training_cpu_seconds_in_state"]) - 503_594.31278602185
            age = meta["replay_age"]
            training_rows.append(
                f"| {arm} | {games:,} | {meta['environment_states']:,} | {meta['optimizer_updates']:,} | "
                f"{meta['replay_rows']:,} | {age['mean_age_games_known_rows']:.1f}/{age['median_age_games_known_rows']:.1f} | "
                f"{meta['loss']:.3f} | {meta['entropy']:.3f} | {cpu/3600:.2f} |")
    e2_model_avgs = []
    for model_id in model_ids:
        cells = [r["score_rate"] for r in summaries["E2"] if r["model_id"] == model_id]
        if len(cells) == len(E2_OPPONENTS):
            e2_model_avgs.append((model_id, float(np.mean(cells))))
    e2_average_lines = ["| 模型 | 四对手等权平均得分率 |", "|---|---:|"]
    e2_average_lines.extend(f"| {model_id} | {score:.1%} |" for model_id, score in e2_model_avgs)
    match_cpu_seconds = 0.0
    for folder in (artifact / "e1/results/games", artifact / "e2/results/games", stage_root):
        paths = folder.glob("*.json") if folder.name == "games" else folder.glob("*/results/games/*.json")
        for game_path in paths:
            row = json.loads(game_path.read_text(encoding="utf-8"))
            match_cpu_seconds += float(row.get("total_cpu_seconds", 0.0))
    training_cpu_hours = sum(
        max(0.0, float(torch.load(artifact / "e2/checkpoints" / arm / "training_state.pt",
                                  map_location="cpu", weights_only=False)["cumulative_cpu_seconds"])
            - 503_594.31278602185) / 3600
        for arm in ("R2_buffer50000", "R3_buffer100000"))
    e1_scores = {(int(r["puct_budget"]), r["opponent"]): r["score_rate"] for r in summaries["E1"]}
    e1_times = {(int(r["puct_budget"]), r["opponent"]): r["mean_candidate_decision_seconds"] for r in summaries["E1"]}
    capacity_50_vs_r1_a = next(r for r in summaries["paired_differences"]
                               if r["model_id"] == "R2_buffer50000_G35000" and r["opponent"] == "A")
    capacity_100_vs_r1_a = next(r for r in summaries["paired_differences"]
                                if r["model_id"] == "R3_buffer100000_G35000" and r["opponent"] == "A")
    memory_peak = None
    try:
        memory_peak = int(Path("/sys/fs/cgroup/memory.peak").read_text().strip())
    except OSError:
        pass
    selfplay_archive_path = artifact / "results/selfplay_archive_manifest.json"
    selfplay_archive = json.loads(selfplay_archive_path.read_text(encoding="utf-8")) if selfplay_archive_path.exists() else None
    report = f"""# WuziQ V7.2｜AlphaZero关键因素敏感性实验

## 实验状态与复现信息

- 分支：`{BRANCH}`；训练基线 `{TRAINING_BASE_COMMIT}`；评测基线 `{EVALUATION_BASE_COMMIT}`。
- 共同起点：G30000 完整训练状态 SHA-256 `{G30_STATE_SHA256}`；模型 SHA-256 `{G30_MODEL_SHA256}`。Adam、10,000增强后回放行、随机数状态和计数均已校验。
- E1计划 320 局；E2计划 640 个条件局，其中 G30000 对 C@50ms/C@200ms 的 80 局与 E1 PUCT-400 完全一致并只引用一次。R1按严格匹配的V6.9串行G30000→G35000续训复用；R2/R3从G30000独立恢复。
- 开局池：{OPENING_GROUPS}组、每组6手、换色；SHA-256 `{registration['opening_schedule_sha256']}`；历史D4等价开局重合数为0。
- 当前核验：{audit_result['audited']['legal_replays']}局合法回放；E1 {audit_result['audited']['E1']}/320，E2新跑 {audit_result['audited']['E2_new']}/560、复用引用 {audit_result['audited']['E2_reused']}/80，阶段局 {audit_result['audited']['stage']}/80。完整验收：**{audit_result['complete']}**。
- CPU预检估算（乐观/中性/保守）：{preflight.get('estimate_cpu_hours', {})} CPU小时；计算硬上限80小时。预计墙钟时间（2核配额）：{preflight.get('estimated_wall_hours_at_2_cpu_quota', {})}小时。
- 硬件：{preflight.get('resource_snapshot', {}).get('cpu_quota', 'n/a')} CPU配额、8 GiB内存上限、CPU-only；峰值cgroup内存 `{memory_peak}` 字节。实际CPU由训练状态累计差值与每局计时分别列示。
- 实测新增训练CPU累计值：R2+R3 为 `{training_cpu_hours:.2f}` 小时；960份唯一比赛记录的双方CPU计时合计 `{match_cpu_seconds/3600:.2f}` 小时；两项合计 `{training_cpu_hours + match_cpu_seconds/3600:.2f}` CPU小时（不含历史R1训练和编排/备份开销）。
- Drive恢复目录：[WuziQ V7.2 Sensitivity Recovery]({DRIVE_FOLDER_URL})；最新快照、SHA-256与恢复验证记录保存在 `results/drive_backup_status.json`。
{f"- 完整自我对弈样本归档：[Drive ZIP]({selfplay_archive['drive_url']})；{selfplay_archive['file_count']:,}个文件（R2/R3各5,000局JSON与NPZ），原始字节{selfplay_archive['source_bytes']:,}，ZIP SHA-256 `{selfplay_archive['sha256']}`，回下载校验和ZIP CRC均通过。" if selfplay_archive else "- 完整自我对弈样本归档尚未登记。"}

## E1：冻结网络的实战搜索预算

G30000权重完全冻结，四档搜索分别对C@50ms与C@200ms。配置模拟次数按原参考实现计数，根扩展包含在预算内，预期根动作访问数为预算减1；每步实测耗时、树深和节点写入逐局记录。实战根噪声关闭，其他PUCT参数固定。

{e1_markdown}

![搜索预算与棋力](results/charts/e1_puct_budget_vs_score.png)

![搜索预算与计算成本](results/charts/e1_puct_budget_vs_cpu.png)

这里的差异是冻结网络上的搜索收益，不代表训练所得网络能力。每档仅20组换色开局，区间较宽；若相邻档位区间重叠，应视为探索性趋势而非稳定提升。

## E2：回放池容量敏感性

| 训练组 | 缓冲容量（增强后样本行） | 新增局数 | 训练起点 |
|---|---:|---:|---|
| R1 | 10,000 | 5,000（历史复用） | G30000完整状态 |
| R2 | 50,000 | 5,000 | G30000完整状态克隆 |
| R3 | 100,000 | 5,000 | G30000完整状态克隆 |

同一条原始训练记录产生8条旋转/镜像增强记录；容量统计按增强后的记录行计数。扩大容量时原始10,000行及顺序未改，后续样本自然填充。R1的G31K–G34K完整状态在V6.9未留存，所以不能补报这些历史节点；R2/R3每1,000局保存完整检查点并做独立C@200ms阶段评测。

### 终点对战

{e2_markdown}

### R2/R3相对R1同开局得分差

{chr(10).join(diff_lines)}

### R3(100K)相对R2(50K)同开局得分差

{chr(10).join(capacity_diff_lines)}

### 四对手等权平均（描述性汇总）

{chr(10).join(e2_average_lines)}

该平均仅作概览；四位对手的强度和计算预算不同，不能解释为绝对棋力排名。

### 中间检查点开发赛（每点4组换色，共8局）

| 检查点 | 对手 | W-D-L | 得分率 | 配对95%区间 |
|---|---|---:|---:|---:|
{chr(10).join(f"| {r['model_id']} | {r['opponent']} | {r.get('wins',0)}-{r.get('draws',0)}-{r.get('losses',0)} | {r['score_rate']:.1%} | {r['paired_opening_bootstrap_ci95'][0]:.1%}–{r['paired_opening_bootstrap_ci95'][1]:.1%} |" for r in summaries['stage'])}

阶段赛只有4组开局，用于观察波动，不作为强结论。

![回放池容量与棋力](results/charts/e2_replay_capacity_vs_score.png)

### 训练进度

| 组 | 累计局数 | 累计原始状态 | 优化更新 | 增强后缓冲行 | 年龄均值/中位数(局) | Loss | 策略熵 | 自G30累计CPU小时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(training_rows) if training_rows else '| 尚未启动 | — | — | — | — | — | — | — | — |'}

完整Adam/Replay/RNG状态和里程碑训练状态通过独立Drive恢复包保存；模型权重、训练摘要、阶段评测、逐局棋谱及本报告放在本分支。R1源于V6.9同一串行训练臂，G30000/G35000状态hash、seed、核心config hash、buffer容量和优化更新计数均一致，但历史训练中间状态缺失使得它不能用于完整的逐1K年龄重建。

## 解释与结论边界

本实验每个回放容量只有一个训练种子，R2/R3采用同一初始化与随机状态，可形成同开局配对的容量对照，但不能估计跨种子方差。训练组间唯一区别为缓冲容量；PUCT预算的E1使用同一个G30000冻结权重。得分率是实战测量，Loss、搜索次数或单局胜负都不单独作为棋力结论。

最终是否扩池由40局对手赛及配对区间共同判断：如果对R1的配对区间覆盖0，证据只支持尚未区分；若对部分对手提升而对其他对手下降，需按对手分开解释。回放年龄只对V7.2新加入的样本可精确追踪；G30000已有行是左截尾未知，报告中不会伪造其绝对年龄。

### 关键发现与下一步

- **实战搜索：**对C@50ms，PUCT-400得分率 `{e1_scores[(400, 'C@50ms')]:.1%}`，最高观测点PUCT-1600为 `{e1_scores[(1600, 'C@50ms')]:.1%}`，PUCT-3200回落到 `{e1_scores[(3200, 'C@50ms')]:.1%}`；平均单步CPU从 `{e1_times[(400, 'C@50ms')]:.2f}` 秒升至 `{e1_times[(3200, 'C@50ms')]:.2f}` 秒。对C@200ms，PUCT-3200为 `{e1_scores[(3200, 'C@200ms')]:.1%}`，仍远低于50%。样本下未观察到稳定突破，收益非单调且计算成本显著增加。
- **回放容量：**R2/R3对A相对R1的配对得分分别变化 `{capacity_50_vs_r1_a['mean_same_opening_score_difference']:+.1%}`（95%区间 `{capacity_50_vs_r1_a['paired_bootstrap_ci95'][0]:+.1%}–{capacity_50_vs_r1_a['paired_bootstrap_ci95'][1]:+.1%}`）和 `{capacity_100_vs_r1_a['mean_same_opening_score_difference']:+.1%}`（`{capacity_100_vs_r1_a['paired_bootstrap_ci95'][0]:+.1%}–{capacity_100_vs_r1_a['paired_bootstrap_ci95'][1]:+.1%}`）。但相对R1对两档C的区间覆盖0；100K相对50K的直接区间亦见表。单训练种子不足以判断池容量的普遍因果效应。
- **训练过程：**R2阶段开发分数在31K–35K之间波动，R3也有明显波动；100K池的样本年龄更大。本次小样本未证明扩大容量可以减少棋力退化。建议下一轮用多个训练种子复现实验，并预先选定A/B与C对手分别作为目标指标；不建议直接把池容量继续放大。

## 文件与审计

- 注册配置：`config/registration.json`
- 预检估算：`results/preflight.json`
- E1逐局：`e1/results/games/*.json`
- E2逐局：`e2/results/games/*.json`；E1精确复用清单：`e2/results/reused_E1_games.jsonl`
- 阶段对局：`e2/stage_eval/`
- 汇总/配对差：`results/summary.json`
- 回放年龄：`e2/results/replay_age/`
- 检查点核验：`results/source_validation.json`
- 棋谱审计：`results/audit.json`
- Drive状态：`results/drive_backup_status.json`
- 全量机器可读原始数据和报告随分支一并提交；完整训练状态从上方Drive目录恢复。
"""
    path = artifact / "REPORT.md"
    path.write_text(report, encoding="utf-8")
    return {"report_path": str(path), "audit_complete": audit_result["complete"],
            "charts": charts, "audit": audit_result, "summaries": summaries}


