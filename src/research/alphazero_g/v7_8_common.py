"""Shared, reproducible utilities for the sequential V7.8 arms."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np
import torch

from third_party.AlphaZero_Gomoku.game import Board
from third_party.AlphaZero_Gomoku.mcts_alphaZero import MCTSPlayer
from .v5_reference import ReferencePolicyValueNet, instrumented_player, make_board
from .v7_7_e0_diagnosis import winning_moves

ROOT = Path(__file__).resolve().parents[3]
BASE_COMMIT = "a89545fe2de9b4b936b71d9d2a0d7026b71699d3"
BASE_TRAINING_STATE = ROOT / "research/g_v6_9/checkpoints/reference400_empty/training_state_games_30000.pt"
BASE_MODEL_NODE = ROOT / "research/g_v6_9/models/G30000.pt"
BASE_STATE_SHA256 = "e9a44473fe788d095bb72210f9093ff60ede59dcc8e107a55708fd90917c118d"
BASE_MODEL_SHA256 = "fe8bfbac45ba1dcce090c48aedcbf7b1cac457ad3c21621192ad6f2dabc2cb2c"
SOURCE_CONFIG = ROOT / "research/g_v6_9/config/reference_training_config.json"


def sha_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _deep_equal(left: Any, right: Any) -> bool:
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, np.ndarray):
        return isinstance(right, np.ndarray) and np.array_equal(left, right)
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(_deep_equal(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return isinstance(right, type(left)) and len(left) == len(right) and all(_deep_equal(a, b) for a, b in zip(left, right))
    return left == right


def atomic_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    with temp.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temp, path)


def load_frozen_model(path: str | Path, seed: int = 590502) -> ReferencePolicyValueNet:
    # Match the frozen V7.5 evaluator's single-thread CPU execution for fair
    # wall/CPU-cost logging across every model and recovery environment.
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    path = Path(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("model_state", payload)
    model = ReferencePolicyValueNet(9, seed=seed)
    model.load_policy_param(state)
    model.network.eval()
    return model


def external_benchmark_adapter(path: str | Path) -> ReferencePolicyValueNet:
    return load_frozen_model(path)


def verified_training_state(path: str | Path = BASE_TRAINING_STATE) -> dict[str, Any]:
    path = Path(path)
    state_sha, model_sha = sha_file(path), sha_file(BASE_MODEL_NODE)
    if state_sha != BASE_STATE_SHA256 or model_sha != BASE_MODEL_SHA256:
        raise ValueError(f"frozen G30K hash mismatch: state={state_sha}, model={model_sha}")
    config = json.loads(SOURCE_CONFIG.read_text(encoding="utf-8"))
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model_node = torch.load(BASE_MODEL_NODE, map_location="cpu", weights_only=False)
    model = ReferencePolicyValueNet(9, seed=590502)
    model.load_policy_param(payload["model_state"])
    model.optimizer.load_state_dict(payload["optimizer_state"])
    checks = {
        "games": int(payload["game_count"]) == 30000,
        "states": int(payload["environment_states"]) == 522270,
        "updates": int(payload["update_count"]) == 29999,
        "replay_rows": len(payload["replay_buffer"]) == 10000,
        "adam_present": len(payload["optimizer_state"].get("state", {})) == 16,
        "rng_present": all(k in payload for k in ("python_rng_state", "numpy_rng_state", "torch_rng_state")),
        "model_matches_node": all(torch.equal(payload["model_state"][k], model_node["model_state"][k])
                                   for k in payload["model_state"]),
        "reference_config": payload["config_sha256"] == config["config_sha256"],
    }
    if not all(checks.values()):
        raise ValueError(f"G30K restore verification failed: {checks}")
    return {
        "state_path": str(path), "state_sha256": state_sha,
        "model_path": str(BASE_MODEL_NODE), "model_sha256": model_sha,
        "game_count": payload["game_count"], "environment_states": payload["environment_states"],
        "update_count": payload["update_count"], "replay_rows": len(payload["replay_buffer"]),
        "optimizer_slots": len(payload["optimizer_state"]["state"]),
        "cumulative_training_cpu_seconds": float(payload["cumulative_cpu_seconds"]),
        "checks": checks, "valid": True,
    }


def copy_full_state_for_arm(destination: str | Path, arm: str) -> dict[str, Any]:
    """Repackage without touching parameters, optimizer, replay or RNG."""
    source = verified_training_state()
    payload = torch.load(BASE_TRAINING_STATE, map_location="cpu", weights_only=False)
    source_payload = payload
    payload["arm_id"] = arm
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".tmp")
    with temp.open("wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, target)
    check = torch.load(target, map_location="cpu", weights_only=False)
    if (check["game_count"] != 30000 or check["update_count"] != 29999 or
            len(check["replay_buffer"]) != 10000 or not torch.equal(check["torch_rng_state"], payload["torch_rng_state"])):
        raise ValueError("repacked experiment state is incomplete")
    if not all(_deep_equal(source_payload[key], check[key]) for key in source_payload if key != "arm_id"):
        raise ValueError("repack changed a frozen model, optimizer, replay, counter, or RNG field")
    return {"source": source, "destination": str(target), "destination_sha256": sha_file(target),
            "arm_id": arm, "state_transferred_without_weight_or_optimizer_change": True}


def audited_player(policy_value_fn, *, c_puct: float, n_playout: int, is_selfplay: bool,
                   capture_distributions: bool = False) -> MCTSPlayer:
    """V5 instrumented player plus lossless per-move search/sampling audit."""
    player = instrumented_player(policy_value_fn, c_puct=c_puct,
                                 n_playout=n_playout, is_selfplay=is_selfplay)
    if not capture_distributions:
        return player
    measured = player.mcts.get_move_probs

    def audited_probs(state, temp=1e-3):
        actions, probs = measured(state, temp)
        player.last_search_stats["pre_noise_policy"] = [
            [int(a), float(p)] for a, p in zip(actions, probs)
        ]
        return actions, probs

    player.mcts.get_move_probs = audited_probs

    def audited_get_action(board: Board, temp=1e-3, return_prob=0):
        legal = board.availables
        move_probs = np.zeros(board.width * board.height)
        if not legal:
            return None
        actions, probs = player.mcts.get_move_probs(board, temp)
        move_probs[list(actions)] = probs
        if player._is_selfplay:
            sample_probs = 0.75 * probs + 0.25 * np.random.dirichlet(0.3 * np.ones(len(probs)))
            move = int(np.random.choice(actions, p=sample_probs))
            player.last_search_stats["sampling_policy"] = [
                [int(a), float(p)] for a, p in zip(actions, sample_probs)
            ]
            player.last_search_stats["sampled_action"] = move
            player.mcts.update_with_move(move)
        else:
            move = int(np.random.choice(actions, p=probs))
            player.last_search_stats["sampling_policy"] = [
                [int(a), float(p)] for a, p in zip(actions, probs)
            ]
            player.last_search_stats["sampled_action"] = move
            player.mcts.update_with_move(-1)
        return (move, move_probs) if return_prob else move

    player.get_action = audited_get_action
    return player


def copy_opening_schedule(destination: str | Path) -> dict[str, Any]:
    source = ROOT / "research/g_v7_6_fixed_node_growth/config/opening_schedule.json"
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return {"source": str(source.relative_to(ROOT)), "sha256": sha_file(source),
            "copy": str(target)}
