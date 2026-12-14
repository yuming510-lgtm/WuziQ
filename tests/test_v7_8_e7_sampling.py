from __future__ import annotations

import random
from collections import deque

import numpy as np

from third_party.AlphaZero_Gomoku.game import Board
from src.research.alphazero_g.v5_reference import ReferencePolicyValueNet, instrumented_player
from src.research.alphazero_g.v7_8_common import audited_player
from src.research.alphazero_g.v7_8_tactical_sampler import TacticalReplaySampler, exact_tactical_label


def _position(own: list[tuple[int, int]], opponent: list[tuple[int, int]]) -> np.ndarray:
    board = Board(width=9, height=9, n_in_row=5)
    board.init_board(0)
    board.states = {r * 9 + c: 1 for r, c in own}
    board.states.update({r * 9 + c: 2 for r, c in opponent})
    board.availables = [a for a in range(81) if a not in board.states]
    board.current_player = 1
    board.last_move = -1
    return board.current_state().astype(np.float32)


def test_exact_tactics_prioritize_own_win_over_enemy_threat() -> None:
    state = _position([(0, 0), (0, 1), (0, 2), (0, 3)],
                      [(2, 0), (2, 1), (2, 2), (2, 3)])
    category, actions = exact_tactical_label(state)
    assert category == "immediate_win"
    assert set(actions) == {4}


def test_exact_tactics_detect_unique_block() -> None:
    state = _position([(0, 0), (1, 1)], [(4, 0), (4, 1), (4, 2), (4, 3)])
    category, actions = exact_tactical_label(state)
    assert category == "mandatory_block"
    assert actions == (4 * 9 + 4,)


def test_tactical_sampler_uses_rows_without_rewriting_labels() -> None:
    win = _position([(0, 0), (0, 1), (0, 2), (0, 3)], [])
    block = _position([], [(4, 0), (4, 1), (4, 2), (4, 3)])
    ordinary = _position([(0, 0)], [(8, 8)])
    replay = deque(maxlen=1000)
    for i in range(600):
        state = win if i % 3 == 0 else block if i % 3 == 1 else ordinary
        policy = np.full(81, 1 / 81, dtype=np.float32)
        replay.append((state.copy(), policy.copy(), float(i % 2)))
    before = [(row[1].copy(), row[2]) for row in replay]
    sampler = TacticalReplaySampler()
    random.seed(127)
    batch = sampler(replay, 512)
    assert len(batch) == 512
    assert sampler.last_metrics["uniform_rows"] == 256
    assert sampler.last_metrics["block_unique_d4_families"] == 1
    assert sampler.last_metrics["win_unique_d4_families"] == 1
    assert sampler.last_metrics["fallback_rows"] == 254
    assert all(np.array_equal(replay[i][1], before[i][0]) and replay[i][2] == before[i][1]
               for i in range(len(replay)))


def test_audit_player_records_distributions_without_changing_move() -> None:
    model = ReferencePolicyValueNet(9, seed=301)
    board = Board(width=9, height=9, n_in_row=5)
    board.init_board(0)
    board.do_move(40)
    plain = instrumented_player(model.policy_value_fn, c_puct=5, n_playout=16, is_selfplay=True)
    audited = audited_player(model.policy_value_fn, c_puct=5, n_playout=16,
                             is_selfplay=True, capture_distributions=True)
    np.random.seed(999)
    plain_move, plain_target = plain.get_action(board, temp=1.0, return_prob=1)
    np.random.seed(999)
    audited_move, audited_target = audited.get_action(board, temp=1.0, return_prob=1)
    assert audited_move == plain_move
    assert np.array_equal(audited_target, plain_target)
    stats = audited.last_search_stats
    assert stats["sampled_action"] == audited_move
    assert abs(sum(p for _, p in stats["pre_noise_policy"]) - 1.0) < 1e-6
    assert abs(sum(p for _, p in stats["sampling_policy"]) - 1.0) < 1e-6
