"""V7.8 E7: replay-only tactical stratification, sequential and resumable."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import argparse
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from third_party.AlphaZero_Gomoku.game import Board
from . import v7_7_e0_diagnosis as e0
from .v5_reference import ReferencePolicyValueNet, make_board
from .v5_training import train_reference_arm
from .v7_8_common import (ROOT, audited_player, atomic_json, copy_full_state_for_arm,
                          load_frozen_model, sha_file, verified_training_state)
from .v7_8_tactical_sampler import TacticalReplaySampler, exact_tactical_label

ARTIFACT = ROOT / "research/g_v7_8_e7_tactical_replay"
DRIVE_FOLDER_ID = "1kDW9LW-3Uwfp8VN0GBOcqRv1G_ynBz1f"
EXPERIMENT_ID = "WuziQ-V7.8-E7-tactical-replay"
SEED = 590502
TARGET_GAMES = 31000
MILESTONES = (30250, 30500, 30750, 31000)
MODEL_SHA = "fe8bfbac45ba1dcce090c48aedcbf7b1cac457ad3c21621192ad6f2dabc2cb2c"
INDEPENDENT_TACTICS = ARTIFACT / "config/tactical_validation_independent.jsonl"


def _canonical_board_key(board: Board) -> str:
    grid = np.zeros((9, 9), dtype=np.int8)
    sign = 1 if board.current_player == 1 else -1
    for action, player in board.states.items():
        row, col = divmod(int(action), 9)
        grid[row, col] = (1 if player == 1 else -1) * sign
    forms = []
    for turns in range(4):
        rotated = np.rot90(grid, turns)
        forms.extend((rotated.tobytes(), np.fliplr(rotated).tobytes()))
    return min(forms).hex()


def build_independent_tactics(target_each: int = 100) -> dict[str, Any]:
    """Select held-out evaluation-game positions, disjoint by source game and D4."""
    existing_manifest = ARTIFACT / "results/tactical_validation_manifest.json"
    if INDEPENDENT_TACTICS.exists() and existing_manifest.exists():
        frozen = json.loads(existing_manifest.read_text(encoding="utf-8"))
        if sha_file(INDEPENDENT_TACTICS) != frozen.get("sha256"):
            raise ValueError("frozen independent tactical set hash mismatch")
        return frozen
    e0_rows = [json.loads(line) for line in (e0.ART / "results/tactical_positions.jsonl").read_text().splitlines()]
    excluded_games = {str(row.get("source_game_id")) for row in e0_rows}
    source_paths = e0._game_files()
    wanted = {"immediate_win": [], "mandatory_block": []}
    seen_keys: set[str] = set()
    seen_game_category: set[tuple[str, str]] = set()
    for path in source_paths:
        try:
            game = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        game_id = str(game.get("game_id", path.stem))
        if game_id in excluded_games or int(game.get("board_size", 9)) != 9:
            continue
        board = e0.make_board(9, 5, 0)
        prefix: list[dict[str, Any]] = []
        for move_index, move in enumerate(game.get("moves", [])):
            color = "B" if board.current_player == 1 else "W"
            if move.get("player") != color:
                break
            if move_index >= 2:
                category, targets = exact_tactical_label(board.current_state())
                if category and len(wanted[category]) < target_each:
                    family = _canonical_board_key(board)
                    group_key = (game_id, category)
                    if family not in seen_keys and group_key not in seen_game_category:
                        proof = ("enumerate every legal current-player move; all immediate wins listed"
                                 if category == "immediate_win" else
                                 "enumerate all legal opponent winning cells; exactly one exists and every other move leaves it available")
                        row = {
                            "position_id": f"V78_{category}_{len(wanted[category]):03d}",
                            "source_game_id": game_id,
                            "source_file": str(path.relative_to(ROOT)),
                            "source_experiment": game.get("experiment_id", "unknown"),
                            "game_outcome": game.get("outcome", game.get("termination")),
                            "candidate_training_games": game.get("candidate_games"),
                            "opponent": game.get("opponent"),
                            "move_index": move_index,
                            "prefix_moves": list(prefix),
                            "category": category,
                            "correct_actions": list(targets),
                            "proof_status": "proved_exact",
                            "proof_scope": proof,
                            "canonical_d4_key": family,
                        }
                        wanted[category].append(row)
                        seen_keys.add(family)
                        seen_game_category.add(group_key)
            action = int(move["row"]) * 9 + int(move["col"])
            if action not in board.availables:
                break
            board.do_move(action)
            prefix.append({"player": color, "row": int(move["row"]), "col": int(move["col"])})
            if board.game_end()[0]:
                break
        if all(len(rows) >= target_each for rows in wanted.values()):
            break
    if any(len(rows) < target_each for rows in wanted.values()):
        raise RuntimeError(f"held-out tactical inventory insufficient: { {k: len(v) for k,v in wanted.items()} }")
    rows = wanted["immediate_win"] + wanted["mandatory_block"]
    target = INDEPENDENT_TACTICS
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    manifest = {
        "positions": len(rows), "counts": {k: len(v) for k, v in wanted.items()},
        "source_games": len({r["source_game_id"] for r in rows}),
        "E0_source_games_excluded": len(excluded_games), "D4_unique": len({r["canonical_d4_key"] for r in rows}) == len(rows),
        "all_proofs_exact": all(r["proof_status"] == "proved_exact" for r in rows),
        "sha256": sha_file(target), "source_inventory_count": len(source_paths),
        "source_inventory_sha256": hashlib.sha256("\n".join(str(p.relative_to(ROOT)) for p in source_paths).encode()).hexdigest(),
    }
    atomic_json(ARTIFACT / "results/tactical_validation_manifest.json", manifest)
    return manifest


def prepare() -> dict[str, Any]:
    torch.set_num_threads(1)
    state = verified_training_state()
    config_source = ROOT / "research/g_v6_9/config/reference_training_config.json"
    config_dest = ARTIFACT / "config/reference_training_config.json"
    config_dest.parent.mkdir(parents=True, exist_ok=True)
    config_dest.write_bytes(config_source.read_bytes())
    for arm in ("S0", "S1"):
        path = ARTIFACT / "checkpoints" / arm / "training_state.pt"
        if not path.exists():
            copy_full_state_for_arm(path, arm)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload["game_count"] != 30000 or payload["update_count"] != 29999 or len(payload["replay_buffer"]) != 10000:
            raise ValueError(f"{arm} did not begin from the complete G30K state")
    tactics = build_independent_tactics(100)
    return {"source": state, "tactical_validation": tactics,
            "opening_schedule_sha256": sha_file(ARTIFACT / "config/opening_schedule.json"),
            "benchmark_standard_sha256": sha_file(ARTIFACT / "config/benchmark_standard.json")}


def run_arm(arm: str, *, max_cpu_seconds: float | None = None) -> dict[str, Any]:
    if arm not in {"S0", "S1"}:
        raise ValueError("arm must be S0 or S1")
    torch.set_num_threads(1)
    config = json.loads((ARTIFACT / "config/reference_training_config.json").read_text(encoding="utf-8"))
    sampler = TacticalReplaySampler() if arm == "S1" else None
    checkpoint_path = ARTIFACT / "checkpoints" / arm / "training_state.pt"
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    current_games = int(payload["game_count"])
    next_boundary = next((x for x in MILESTONES if x > current_games), None)
    if next_boundary is None:
        return {"arm_id": arm, "game_count": current_games, "completed": True,
                "checkpoint": str(checkpoint_path), "session_cpu_seconds": 0.0}
    start_cpu = time.process_time()
    stop_cpu = None if max_cpu_seconds is None else start_cpu + max_cpu_seconds
    result = train_reference_arm(
        ROOT, arm=arm, board_size=9, n_in_row=5, simulations=400,
        target_states=10**12, target_games=next_boundary, milestones=[],
        seed=SEED, config=config, stop_at_cpu_seconds=stop_cpu,
        artifact_dir=ARTIFACT, progress_experiment_id=EXPERIMENT_ID,
        batch_sampler=sampler, game_milestones=list(MILESTONES),
        capture_distributions=True, tactical_audit=True, player_factory=audited_player,
    )
    result["session_cpu_seconds"] = time.process_time() - start_cpu
    result["segment_target_games"] = next_boundary
    result["segment_completed"] = result["game_count"] == next_boundary
    result["completed"] = result["game_count"] == TARGET_GAMES
    return result


def _load_positions(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def evaluate_tactics(model_path: str | Path, model_id: str, *, position_rows: list[dict[str, Any]],
                     simulations: int = 400) -> list[dict[str, Any]]:
    model = load_frozen_model(model_path)
    model.__dict__["e0_model_id"] = model_id
    output: list[dict[str, Any]] = []
    for index, original in enumerate(position_rows):
        row = dict(original)
        if "tactical" not in row:
            row["tactical"] = {
                "category": row["category"], "proof_status": row["proof_status"],
                "correct_actions": row["correct_actions"],
                "exact_value": 1 if row["category"] == "immediate_win" else None,
            }
        net = e0.policy_metrics(model, row)
        model._last_policy_metrics = {row["position_id"]: net}
        mcts = e0.mcts_metrics(model, row, simulations)
        mcts["model_id"] = model_id
        output.append({"network": net, "mcts": mcts})
    return output


def summarize_games(arm: str) -> dict[str, Any]:
    files = sorted((ARTIFACT / "raw/selfplay" / arm).glob("*.json"))
    counts: dict[str, Counter] = {"immediate_win": Counter(), "mandatory_block": Counter()}
    outcomes = Counter()
    states = 0
    for path in files:
        row = json.loads(path.read_text(encoding="utf-8"))
        states += int(row["training_state_count"])
        outcomes[row["outcome"]] += 1
        for move in row["moves"]:
            category = move.get("tactical_category")
            if category in counts:
                counts[category]["opportunities"] += 1
                counts[category]["correct"] += int(bool(move.get("tactical_correct")))
    return {"arm": arm, "games": len(files), "states": states, "outcomes": dict(outcomes),
            "tactical_play": {k: {**dict(v), "accuracy": v["correct"] / v["opportunities"] if v["opportunities"] else None}
                              for k, v in counts.items()}}


def verify_arm(arm: str, expected_games: int = TARGET_GAMES) -> dict[str, Any]:
    path = ARTIFACT / "checkpoints" / arm / "training_state.pt"
    state = torch.load(path, map_location="cpu", weights_only=False)
    game_files = list((ARTIFACT / "raw/selfplay" / arm).glob("*.json"))
    ids = [json.loads(p.read_text(encoding="utf-8"))["game_id"] for p in game_files]
    if len(ids) != len(set(ids)) or len(game_files) != int(state["game_count"]) - 30000:
        raise ValueError(f"{arm} unique raw game inventory does not match the full state")
    if int(state["game_count"]) != expected_games or int(state["update_count"]) != expected_games - 1:
        raise ValueError(f"{arm} counters do not match target games")
    bad = []
    states_total = 0
    moves_total = 0
    for path in game_files:
        rec = json.loads(path.read_text(encoding="utf-8"))
        states_total += int(rec["training_state_count"])
        moves_total += int(rec["move_count"])
        npz_path = path.with_suffix(".npz")
        with np.load(npz_path, allow_pickle=False) as sample:
            n = len(sample["states"])
            if not {"states", "policies", "values", "sampling_policies", "pre_noise_policies"}.issubset(sample.files):
                bad.append(path.name); continue
            if len(sample["sampling_policies"]) != n or n != int(rec["training_state_count"]):
                bad.append(path.name); continue
            if len(sample["pre_noise_policies"]) != n:
                bad.append(path.name); continue
            if n and (not np.allclose(sample["sampling_policies"].sum(axis=1), 1.0, atol=2e-3)
                      or not np.allclose(sample["pre_noise_policies"].sum(axis=1), 1.0, atol=1e-5)):
                bad.append(path.name); continue
        board = make_board(9, 5, 0)
        terminal_winner = -1
        for move in rec["moves"]:
            if move.get("opening"):
                continue
            action = int(move["row"]) * 9 + int(move["col"])
            if action not in board.availables:
                bad.append(path.name); break
            board.do_move(action)
            ended, terminal_winner = board.game_end()
            if ended and move is not rec["moves"][-1]:
                bad.append(path.name); break
        ended, terminal_winner = board.game_end()
        winner_color = None if terminal_winner == -1 else ("B" if terminal_winner == 1 else "W")
        outcome = "draw" if terminal_winner == -1 else f"{winner_color}_win"
        if not ended or winner_color != rec.get("winner_color") or outcome != rec.get("outcome"):
            bad.append(path.name)
    if bad:
        raise ValueError(f"invalid self-play records: {bad[:5]}")
    return {"arm": arm, "games": len(game_files), "unique_ids": len(set(ids)),
            "state_games": int(state["game_count"]), "training_states": int(state["environment_states"]),
            "raw_training_states": states_total, "recorded_move_count": moves_total,
            "optimizer_updates": int(state["update_count"]), "replay_rows": len(state["replay_buffer"]),
            "full_training_state_sha256": sha_file(ARTIFACT / "checkpoints" / arm / "training_state.pt"),
            "model_sha256": sha_file(ARTIFACT / "checkpoints" / arm / "final.model"),
            "legal_game_replay": True, "sampling_distributions_present": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "verify", "summary"))
    parser.add_argument("arm", nargs="?", choices=("S0", "S1"))
    parser.add_argument("--cpu-seconds", type=float)
    parser.add_argument("--expected-games", type=int, default=TARGET_GAMES)
    args = parser.parse_args()
    if args.action == "prepare":
        result = prepare()
    elif args.action == "run":
        if not args.arm:
            parser.error("run requires S0 or S1")
        result = run_arm(args.arm, max_cpu_seconds=args.cpu_seconds)
    elif args.action == "verify":
        if not args.arm:
            parser.error("verify requires S0 or S1")
        result = verify_arm(args.arm, args.expected_games)
    else:
        if not args.arm:
            parser.error("summary requires S0 or S1")
        result = summarize_games(args.arm)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
