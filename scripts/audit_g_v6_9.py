#!/usr/bin/env python3
"""Replay and cross-check every raw self-play record from the V6.9 continuation."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.gomoku import GomokuBoard  # noqa: E402


def audit_record(path: Path, sample_path: Path) -> dict:
    record = json.loads(path.read_text(encoding="utf-8"))
    game_id = str(record.get("game_id", ""))
    match = re.search(r"-(\d+)$", game_id)
    if not match:
        raise ValueError(f"{path.name}: malformed game_id")
    number = int(match.group(1))
    if path.stem != game_id:
        raise ValueError(f"{path.name}: game_id does not match its filename")
    if (record.get("board_size"), record.get("n_in_row")) != (9, 5):
        raise ValueError(f"{game_id}: unexpected board rules")
    if record.get("source") != "self_play" or record.get("simulations_configured_per_move") != 400:
        raise ValueError(f"{game_id}: unexpected self-play configuration")

    moves = record.get("moves")
    if not isinstance(moves, list) or not moves:
        raise ValueError(f"{game_id}: missing moves")
    if record.get("move_count") != len(moves):
        raise ValueError(f"{game_id}: move_count mismatch")
    opening = record.get("opening", [])
    if not isinstance(opening, list) or len(opening) > len(moves):
        raise ValueError(f"{game_id}: malformed opening")
    for i, move in enumerate(opening):
        if moves[i].get("player") != move.get("player") or (moves[i].get("row"), moves[i].get("col")) != (move.get("row"), move.get("col")):
            raise ValueError(f"{game_id}: opening does not match move prefix")

    board = GomokuBoard(size=9)
    expected_player = "B"
    winner = None
    training_decisions = 0
    for index, move in enumerate(moves):
        if winner is not None:
            raise ValueError(f"{game_id}: moves continue after a terminal position")
        if move.get("player") != expected_player:
            raise ValueError(f"{game_id}: turn order error at ply {index}")
        if not move.get("opening", False) and move.get("move_index") != index:
            raise ValueError(f"{game_id}: move_index error at ply {index}")
        row, col = move.get("row"), move.get("col")
        if not isinstance(row, int) or not isinstance(col, int):
            raise ValueError(f"{game_id}: non-integer coordinate at ply {index}")
        try:
            board.place_stone(expected_player, (row, col))
        except ValueError as exc:
            raise ValueError(f"{game_id}: illegal move at ply {index}: {exc}") from exc
        if not move.get("opening", False):
            training_decisions += 1
            if move.get("configured_playouts") != 400:
                raise ValueError(f"{game_id}: move {index} does not record 400 configured PUCT simulations")
        elif index >= len(opening):
            raise ValueError(f"{game_id}: unexpected opening-marked move")
        if board.check_victory((row, col), expected_player):
            winner = expected_player
            if index != len(moves) - 1:
                raise ValueError(f"{game_id}: winner appears before the recorded final move")
        elif board.is_full():
            if index != len(moves) - 1:
                raise ValueError(f"{game_id}: full board appears before the recorded final move")
        expected_player = "W" if expected_player == "B" else "B"

    expected_termination = "five_in_row" if winner is not None else "full_board"
    expected_outcome = "draw" if winner is None else f"{winner}_win"
    expected_winner = winner
    if not board.is_full() and winner is None:
        raise ValueError(f"{game_id}: record ends before terminal position")
    if record.get("winner_color") != expected_winner:
        raise ValueError(f"{game_id}: winner_color mismatch")
    if record.get("termination") != expected_termination:
        raise ValueError(f"{game_id}: termination mismatch")
    if record.get("outcome") != expected_outcome:
        raise ValueError(f"{game_id}: outcome mismatch")
    if record.get("training_state_count") != training_decisions:
        raise ValueError(f"{game_id}: training_state_count mismatch")

    with np.load(sample_path, allow_pickle=False) as arrays:
        if set(arrays.files) != {"states", "policies", "values"}:
            raise ValueError(f"{game_id}: unexpected sample arrays")
        states, policies, values = arrays["states"], arrays["policies"], arrays["values"]
        if states.shape != (training_decisions, 4, 9, 9):
            raise ValueError(f"{game_id}: states shape mismatch: {states.shape}")
        if policies.shape != (training_decisions, 81) or values.shape != (training_decisions,):
            raise ValueError(f"{game_id}: policy/value shape mismatch")
        if not (np.isfinite(states).all() and np.isfinite(policies).all() and np.isfinite(values).all()):
            raise ValueError(f"{game_id}: non-finite sample data")
        if np.any(policies < 0) or np.any(np.abs(policies.sum(axis=1) - 1.0) > 0.02):
            raise ValueError(f"{game_id}: policy target is not a probability distribution")
        decision_players = [m["player"] for m in moves if not m.get("opening", False)]
        expected_values = np.array([
            0 if expected_winner is None else (1 if color == expected_winner else -1)
            for color in decision_players
        ], dtype=np.int8)
        if not np.array_equal(values, expected_values):
            raise ValueError(f"{game_id}: value targets do not match final outcome/player perspective")

    for key in ("runner_cpu_seconds", "runner_wall_seconds", "mean_search_cpu_seconds", "mean_tree_depth"):
        value = float(record.get(key, math.nan))
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{game_id}: invalid {key}")
    return {
        "number": number,
        "game_id": game_id,
        "winner_color": expected_winner,
        "move_count": len(moves),
        "training_states": training_decisions,
        "runner_cpu_seconds": float(record["runner_cpu_seconds"]),
        "mean_search_cpu_seconds": float(record["mean_search_cpu_seconds"]),
    }


def audit_dataset(raw_dir: Path, *, first_game: int, last_game_exclusive: int) -> dict:
    json_paths = sorted(raw_dir.glob("*.json"))
    npz_paths = sorted(raw_dir.glob("*.npz"))
    if len(json_paths) != last_game_exclusive - first_game:
        raise ValueError(f"expected {last_game_exclusive-first_game} JSON records, found {len(json_paths)}")
    if len(npz_paths) != len(json_paths):
        raise ValueError(f"JSON/NPZ count mismatch: {len(json_paths)} vs {len(npz_paths)}")
    by_id: dict[int, Path] = {}
    for path in json_paths:
        match = re.search(r"-(\d+)$", path.stem)
        if not match:
            raise ValueError(f"malformed filename: {path.name}")
        number = int(match.group(1))
        if number in by_id:
            raise ValueError(f"duplicate game number {number}")
        by_id[number] = path
    missing = sorted(set(range(first_game, last_game_exclusive)) - set(by_id))
    unexpected = sorted(set(by_id) - set(range(first_game, last_game_exclusive)))
    if missing or unexpected:
        raise ValueError(f"game ID coverage mismatch: missing={missing[:10]}, unexpected={unexpected[:10]}")

    started = time.perf_counter()
    rows = []
    for number in range(first_game, last_game_exclusive):
        path = by_id[number]
        sample = path.with_suffix(".npz")
        if not sample.is_file():
            raise ValueError(f"{path.name}: missing NPZ sidecar")
        rows.append(audit_record(path, sample))
    elapsed = time.perf_counter() - started
    total_states = sum(row["training_states"] for row in rows)
    counts = {color: sum(row["winner_color"] == color for row in rows) for color in ("B", "W", None)}
    counts["draw"] = counts.pop(None)
    return {
        "valid": True,
        "games": len(rows),
        "first_game_inclusive": first_game,
        "last_game_exclusive": last_game_exclusive,
        "json_count": len(json_paths),
        "npz_count": len(npz_paths),
        "unique_ids": len(by_id),
        "legal_complete_replays": len(rows),
        "terminal_results_match": len(rows),
        "sample_sidecars_valid": len(rows),
        "training_states_in_raw_games": total_states,
        "states_by_final_winner": counts,
        "mean_move_count": sum(row["move_count"] for row in rows) / len(rows),
        "mean_runner_cpu_seconds_per_game": sum(row["runner_cpu_seconds"] for row in rows) / len(rows),
        "mean_search_cpu_seconds_per_move": sum(row["mean_search_cpu_seconds"] * row["training_states"] for row in rows) / total_states,
        "audit_wall_seconds": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "research/g_v6_9/raw/selfplay/reference400_empty")
    parser.add_argument("--first-game", type=int, default=20_000)
    parser.add_argument("--last-game-exclusive", type=int, default=50_000)
    parser.add_argument("--output", type=Path, default=ROOT / "research/g_v6_9/results/raw_data_audit.json")
    args = parser.parse_args()
    result = audit_dataset(args.raw_dir, first_game=args.first_game, last_game_exclusive=args.last_game_exclusive)
    try:
        result["raw_dir"] = args.raw_dir.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        result["raw_dir"] = str(args.raw_dir.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
