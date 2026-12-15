"""V7.8 E6: compare only self-play PUCT budget, with resumable snapshots."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile

import torch

from .v5_reference import ReferencePolicyValueNet
from .v5_training import load_training_checkpoint, train_reference_arm
from .v7_8_common import (ROOT, audited_player, atomic_json, copy_full_state_for_arm,
                          sha_file, verified_training_state)

ARTIFACT = ROOT / "research/g_v7_8_e6_training_search"
E7 = ROOT / "research/g_v7_8_e7_tactical_replay"
EXPERIMENT_ID = "WuziQ-V7.8-E6-training-search"
SEED = 590502
START_GAMES = 30000
TARGET_GAMES = 31000
MILESTONES = (30250, 30500, 30750, 31000)
ARM_SIMS = {"Q1": 800, "Q2": 1600}


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def prepare() -> dict:
    torch.set_num_threads(1)
    source = verified_training_state()
    config_source = ROOT / "research/g_v6_9/config/reference_training_config.json"
    config_path = ARTIFACT / "config/reference_training_config.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    if not config_path.exists():
        config_path.write_bytes(config_source.read_bytes())
    code_copy = ARTIFACT / "config/v7_8_e6_training_search.py"
    if not code_copy.exists():
        code_copy.write_bytes(Path(__file__).read_bytes())
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["config_sha256"] != json.loads(config_source.read_text(encoding="utf-8"))["config_sha256"]:
        raise ValueError("E6 training config differs from frozen V6.9 config")

    # Q0 is exactly E7 S0: the same complete G30K state, seed, 400 simulations,
    # uniform replay sampler and original update loop. Reuse its real result.
    e7reg = json.loads((E7 / "config/registration.json").read_text(encoding="utf-8"))
    e7_progress = json.loads((E7 / "results/training_progress.json").read_text(encoding="utf-8"))
    s0state = torch.load(E7 / "checkpoints/S0/training_state.pt", map_location="cpu", weights_only=False)
    reuse = {
        "source_branch": "research/alphazero-g-v7-8-e7-tactical-replay",
        "source_commit": "24d9376054b752bc5e3fc6130a7f7cda3ddccd74",
        "source_arm": "S0", "simulations_per_move": 400,
        "seed": int(e7reg["seed"]), "config_sha256": config["config_sha256"],
        "sampler": e7reg["arms"]["S0"]["sampler"], "games": int(s0state["game_count"]),
        "states": int(s0state["environment_states"]), "updates": int(s0state["update_count"]),
        "training_state_sha256": sha_file(E7 / "checkpoints/S0/training_state.pt"),
        "model_sha256": sha_file(E7 / "checkpoints/S0/final.model"),
        "progress_complete": bool(e7_progress["completed"]),
    }
    expected_reuse = (reuse["games"] == TARGET_GAMES and reuse["updates"] == TARGET_GAMES - 1 and
                      reuse["simulations_per_move"] == 400 and reuse["seed"] == SEED and
                      reuse["progress_complete"] and reuse["config_sha256"] == config["config_sha256"])
    if not expected_reuse:
        raise ValueError(f"E7 S0 does not meet strict Q0 reuse conditions: {reuse}")

    for arm, sims in ARM_SIMS.items():
        path = ARTIFACT / "checkpoints" / arm / "training_state.pt"
        if not path.exists():
            copy_full_state_for_arm(path, arm)
        state = torch.load(path, map_location="cpu", weights_only=False)
        if (state["game_count"] != START_GAMES or state["environment_states"] != 522270 or
                state["update_count"] != 29999 or len(state["replay_buffer"]) != 10000 or
                state["base_seed"] != SEED):
            raise ValueError(f"{arm} did not restore the exact full G30K source state")

    registration = {
        "experiment_id": EXPERIMENT_ID, "branch": "research/alphazero-g-v7-8-e6-training-search",
        "base_commit": "a89545fe2de9b4b936b71d9d2a0d7026b71699d3",
        "training_baseline_commit": "ee21194909002628318f7b0bb546aec63e8936d0",
        "source_training_state_sha256": source["state_sha256"], "source_model_sha256": source["model_sha256"],
        "source_games": 30000, "seed": SEED, "game_seed_formula": f"{SEED} + cumulative_game_count * 10007",
        "config_sha256": config["config_sha256"], "fixed_parameters": {
            "board_size": 9, "n_in_row": 5, "network": "original CNN 32/64/128",
            "c_puct": 5.0, "replay_capacity_augmented_rows": 10000,
            "batch_size": config["training"]["batch_size"], "epochs": config["training"]["epochs"],
            "learning_rate": config["training"]["learning_rate"], "sampler": "uniform replay rows",
            "opening": "empty board", "optimizer": "restored Adam", "weight_decay": 1e-4,
        },
        "arms": {"Q0": {"simulations_per_move": 400, "reused_from": reuse},
                 "Q1": {"simulations_per_move": 800, "new_games": 1000},
                 "Q2": {"simulations_per_move": 1600, "new_games": 1000, "budget_contingent": True}},
        "milestones": list(MILESTONES), "recovery_folder_id": "1qc6VOyPAo0GqfKJtMMSl4eyECmmuy1ZX",
    }
    atomic_json(ARTIFACT / "config/registration.json", registration)
    return {"source": source, "Q0_reuse_verified": expected_reuse, "registration": registration}


def run_arm(arm: str, *, max_cpu_seconds: float = 6900.0) -> dict:
    if arm not in ARM_SIMS:
        raise ValueError(f"arm must be one of {sorted(ARM_SIMS)}")
    torch.set_num_threads(1)
    config = json.loads((ARTIFACT / "config/reference_training_config.json").read_text(encoding="utf-8"))
    checkpoint_path = ARTIFACT / "checkpoints" / arm / "training_state.pt"
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    current = int(payload["game_count"])
    start_states, start_updates = int(payload["environment_states"]), int(payload["update_count"])
    start_cumulative_cpu = float(payload["cumulative_cpu_seconds"])
    if current >= TARGET_GAMES:
        return verify_checkpoint(arm)
    next_milestone = next(x for x in MILESTONES if x > current)
    cpu_start = time.process_time()
    result = train_reference_arm(
        ROOT, arm=arm, board_size=9, n_in_row=5, simulations=ARM_SIMS[arm],
        target_states=10**12, target_games=next_milestone, milestones=[], seed=SEED,
        config=config, stop_at_cpu_seconds=cpu_start + max_cpu_seconds,
        artifact_dir=ARTIFACT, progress_experiment_id=EXPERIMENT_ID,
        batch_sampler=None, game_milestones=list(MILESTONES), capture_distributions=True,
        tactical_audit=True, player_factory=audited_player,
    )
    result["session_cpu_seconds"] = time.process_time() - cpu_start
    result["configured_simulations"] = ARM_SIMS[arm]
    result["segment_target_games"] = next_milestone
    result["segment_completed"] = int(result["game_count"]) >= next_milestone
    result["completed"] = int(result["game_count"]) >= TARGET_GAMES
    progress = {
        "experiment_id": EXPERIMENT_ID, "active_arm": arm if not result["completed"] else None,
        "arm_game_count": int(result["game_count"]), "environment_states": int(result["environment_states"]),
        "optimizer_updates": int(result["update_count"]), "replay_rows": int(result["replay_rows"]),
        "cumulative_cpu_seconds": float(result["cumulative_cpu_seconds"]),
        "session_cpu_seconds": result["session_cpu_seconds"], "simulations": ARM_SIMS[arm],
        "completed": bool(result["completed"]), "phase": "self_play_training",
    }
    atomic_json(ARTIFACT / "results/training_progress.json", progress)
    last = _read_jsonl(ARTIFACT / "results/training" / f"{arm}.jsonl")[-1]
    segment = {
        "arm": arm, "simulations": ARM_SIMS[arm], "from_games": current,
        "to_games": int(result["game_count"]), "games": int(result["game_count"]) - current,
        "from_states": start_states, "to_states": int(result["environment_states"]),
        "state_delta": int(result["environment_states"]) - start_states,
        "from_updates": start_updates, "to_updates": int(result["update_count"]),
        "cpu_seconds": float(result["cumulative_cpu_seconds"]) - start_cumulative_cpu,
        "session_cpu_seconds": float(result["session_cpu_seconds"]),
        "last_loss": last.get("loss"), "last_entropy": last.get("entropy"),
        "completed_target": bool(result["segment_completed"]),
    }
    segment_path = ARTIFACT / "results/training_segments.jsonl"
    segment_path.parent.mkdir(parents=True, exist_ok=True)
    with segment_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(segment, ensure_ascii=False, sort_keys=True) + "\n")
        f.flush(); os.fsync(f.fileno())
    verify_checkpoint(arm)
    return result


def verify_checkpoint(arm: str) -> dict:
    path = ARTIFACT / "checkpoints" / arm / "training_state.pt"
    state = torch.load(path, map_location="cpu", weights_only=False)
    good = {
        "arm": state.get("arm_id") == arm, "games_in_range": START_GAMES <= int(state["game_count"]) <= TARGET_GAMES,
        "updates_equal_games_minus_one": int(state["update_count"]) == int(state["game_count"]) - 1,
        "replay_capacity": len(state["replay_buffer"]) == 10000,
        "adam_state": len(state["optimizer_state"].get("state", {})) == 16,
        "rng_state": all(k in state for k in ("python_rng_state", "numpy_rng_state", "torch_rng_state")),
        "config_sha256": state["config_sha256"] == json.loads((ARTIFACT / "config/reference_training_config.json").read_text())["config_sha256"],
    }
    if not all(good.values()):
        raise ValueError(f"incomplete {arm} training state: {good}")
    return {"arm": arm, "game_count": int(state["game_count"]), "states": int(state["environment_states"]),
            "updates": int(state["update_count"]), "replay_rows": len(state["replay_buffer"]),
            "state_sha256": sha_file(path), "model_sha256": sha_file(path.parent / "final.model") if (path.parent / "final.model").exists() else None,
            "valid": all(good.values()), "checks": good}


def snapshot(arm: str, destination: str | Path | None = None) -> dict:
    """Make a resumable, content-manifested archive for the current arm."""
    verify = verify_checkpoint(arm)
    art = ARTIFACT
    state_path = art / "checkpoints" / arm / "training_state.pt"
    game_count = verify["game_count"]
    progress_path = art / "results/training_progress.json"
    reg_path = art / "config/registration.json"
    log_path = art / "results/training" / f"{arm}.jsonl"
    metric_path = art / "results/training" / f"{arm}_metrics.jsonl"
    files = [state_path, reg_path, art / "config/reference_training_config.json", progress_path,
             log_path, metric_path, art / "config/v7_8_e6_training_search.py"]
    for ledger in (art / "results/training_segments.jsonl", art / "results/recovery_log.jsonl"):
        if ledger.is_file():
            files.append(ledger)
    start = max(START_GAMES, game_count - 250)
    raw_dir = art / "raw/selfplay" / arm
    files += [p for p in raw_dir.glob(f"{arm}-game-*.json")
              if start <= int(p.stem.rsplit("-", 1)[-1]) < game_count]
    files += [p.with_suffix(".npz") for p in list(files) if p.suffix == ".json" and p.parent == raw_dir]
    files = sorted({p for p in files if p.is_file()})
    manifest = [{"path": str(p.relative_to(art)), "sha256": sha_file(p), "bytes": p.stat().st_size} for p in files]
    if destination is None:
        destination = art / "recovery" / f"{arm}_G{game_count}_snapshot.zip"
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for p in files:
            archive.write(p, arcname=str(p.relative_to(art)))
        archive.writestr("snapshot_manifest.json", json.dumps({
            "experiment_id": EXPERIMENT_ID, "arm": arm, "game_count": game_count,
            "captured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "state_sha256": verify["state_sha256"], "files": manifest,
        }, sort_keys=True, indent=2))
    return {"path": str(dest), "sha256": sha_file(dest), "bytes": dest.stat().st_size,
            "files": len(manifest), "state": verify}


def restore_snapshot(archive_path: str | Path, restore_dir: str | Path) -> dict:
    target = Path(restore_dir)
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(target)
    manifest = json.loads((target / "snapshot_manifest.json").read_text(encoding="utf-8"))
    for row in manifest["files"]:
        p = target / row["path"]
        if not p.is_file() or sha_file(p) != row["sha256"]:
            raise ValueError(f"recovery member hash mismatch: {row['path']}")
    restored = target / f"checkpoints/{manifest['arm']}/training_state.pt"
    if sha_file(restored) != manifest["state_sha256"]:
        raise ValueError("recovered training state hash mismatch")
    state = torch.load(restored, map_location="cpu", weights_only=False)
    if state["game_count"] != manifest["game_count"] or len(state["replay_buffer"]) != 10000:
        raise ValueError("recovered state counters/replay do not match archive manifest")
    config = json.loads((target / "config/reference_training_config.json").read_text(encoding="utf-8"))
    model = ReferencePolicyValueNet(9, seed=SEED)
    restored_counters = load_training_checkpoint(
        restored, model=model, arm=manifest["arm"], config_hash=config["config_sha256"], buffer_size=10000)
    if (restored_counters[0] != manifest["game_count"] or restored_counters[2] != manifest["game_count"] - 1 or
            len(restored_counters[4]) != 10000 or restored_counters[5] != SEED):
        raise ValueError("recovered model, Adam, replay or RNG failed the training loader")
    return {"valid": True, "arm": manifest["arm"], "game_count": manifest["game_count"],
            "sha256": sha_file(restored), "files": len(manifest["files"]),
            "optimizer_loaded": True, "rng_loaded": True, "replay_rows": len(restored_counters[4])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "verify", "snapshot"))
    parser.add_argument("arm", nargs="?")
    parser.add_argument("--max-cpu-seconds", type=float, default=6900.0)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare()
    elif args.command == "run":
        result = run_arm(args.arm, max_cpu_seconds=args.max_cpu_seconds)
    elif args.command == "verify":
        result = verify_checkpoint(args.arm)
    else:
        result = snapshot(args.arm)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
