from __future__ import annotations

import subprocess
import sys
import time
import json
from pathlib import Path

import torch

from src.ai import SearchConfig, choose_move
from src.gomoku import GomokuBoard
from src.research.alphazero_g.v7_5_calibration import build_match_cases, replay_game


def _position() -> GomokuBoard:
    board = GomokuBoard(9)
    for player, coord in [
        ("B", (4, 4)), ("W", (4, 5)), ("B", (3, 4)), ("W", (5, 5)),
        ("B", (5, 3)), ("W", (3, 5)), ("B", (4, 3)), ("W", (5, 4)),
    ]:
        board.place_stone(player, coord)
    return board


def _run(threads: int, seed: int = 750_501) -> tuple[tuple[int, int], int, int, int, bool]:
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        board = _position()
        history = list(board.history)
        result = choose_move(
            board,
            "B",
            "C",
            SearchConfig(max_depth=69, time_limit_seconds=20.0,
                         candidate_radius=2, node_limit=600),
            seed,
        )
        assert list(board.history) == history
        assert result.timed_out is False
        assert result.nodes == 600
        assert result.node_budget_exhausted is True
        assert result.completed_depth >= 1
        return result.move, result.nodes, result.completed_depth, result.cutoffs, result.node_budget_exhausted
    finally:
        torch.set_num_threads(previous_threads)


def _isolated_run(threads: int) -> list:
    # Torch thread settings are process global; do not leak them to timed tests.
    code = ("import json,runpy,sys; "
            "m=runpy.run_path(sys.argv[1]); print(json.dumps(m['_run'](int(sys.argv[2]))))")
    result = subprocess.run([sys.executable, "-c", code, str(Path(__file__).resolve()), str(threads)],
                            capture_output=True, text=True, check=True, timeout=30)
    return json.loads(result.stdout)


def test_node_budget_is_exact_and_returns_last_complete_depth() -> None:
    one = _isolated_run(1)
    four = _isolated_run(4)
    assert one == four


def test_node_budget_is_stable_under_external_cpu_load() -> None:
    burner = subprocess.Popen(
        [sys.executable, "-c",
         "x=0\nwhile True: x=(x+1)%1000003"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        time.sleep(0.05)
        under_load = _isolated_run(2)
    finally:
        burner.terminate()
        burner.wait(timeout=5)
    baseline = _isolated_run(1)
    assert under_load == baseline


def test_time_limited_c_default_is_unchanged_when_node_limit_is_none() -> None:
    board_a = _position()
    board_b = _position()
    base = choose_move(board_a, "B", "C", SearchConfig(max_depth=2, time_limit_seconds=10), 17)
    explicit_none = choose_move(
        board_b, "B", "C", SearchConfig(max_depth=2, time_limit_seconds=10, node_limit=None), 17
    )
    assert (base.move, base.root_value, base.nodes, base.completed_depth, base.cutoffs) == (
        explicit_none.move, explicit_none.root_value, explicit_none.nodes,
        explicit_none.completed_depth, explicit_none.cutoffs,
    )


def test_node_limit_validation_and_model_guard() -> None:
    try:
        SearchConfig(node_limit=0)
    except ValueError:
        pass
    else:
        raise AssertionError("node_limit=0 should be rejected")
    try:
        choose_move(_position(), "B", "B", SearchConfig(node_limit=300), 1)
    except ValueError as error:
        assert "only for Alpha-Beta" in str(error)
    else:
        raise AssertionError("fixed node mode must not silently alter pure Minimax")


def test_t1_and_t4_schedules_have_unique_paired_opening_ids() -> None:
    for phase in ("time", "fixed"):
        cases = build_match_cases(".", phase)
        assert len(cases) == 400
        assert len({row["game_id"] for row in cases}) == 400
        grouped: dict[tuple[str, str, int], set[str]] = {}
        for row in cases:
            key = (row["model_id"], row["opponent"], int(row["opening_index"]))
            grouped.setdefault(key, set()).add(row["candidate_color"])
        assert len(grouped) == 200
        assert all(colors == {"B", "W"} for colors in grouped.values())


def test_replay_game_requires_a_valid_terminal_result() -> None:
    coords = [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2),
              (1, 2), (0, 3), (1, 3), (0, 4)]
    moves = [{"player": "B" if i % 2 == 0 else "W", "row": row, "col": col}
             for i, (row, col) in enumerate(coords)]
    record = {"game_id": "legal-terminal", "board_size": 9, "n_in_row": 5,
              "candidate_color": "B", "moves": moves, "move_count": len(moves),
              "winner_color": "B", "termination": "five_in_row", "points": 1.0}
    assert replay_game(record)["winner_color"] == "B"
    record["termination"] = "draw"
    try:
        replay_game(record)
    except ValueError:
        pass
    else:
        raise AssertionError("a non-full board must not be accepted as a draw")
