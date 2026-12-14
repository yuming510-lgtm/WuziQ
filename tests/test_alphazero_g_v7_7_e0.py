import numpy as np
import pytest

from third_party.AlphaZero_Gomoku.game import Board
from third_party.AlphaZero_Gomoku.mcts_alphaZero import MCTS, TreeNode
from src.research.alphazero_g.v5_reference import ReferencePolicyValueNet
from src.research.alphazero_g.v5_training import augment_reference_data, _policy_update
from src.research.alphazero_g.v7_7_e0_diagnosis import (
    board_from_prefix,
    tactical_label,
    winning_moves,
)


def board_with(stones, current=1):
    board = Board(width=9, height=9, n_in_row=5)
    board.init_board(0)
    board.states = {r * 9 + c: player for r, c, player in stones}
    board.availables = [i for i in range(81) if i not in board.states]
    board.current_player = current
    board.last_move = max(board.states, default=-1)
    return board


def test_state_encoding_current_player_and_action_index_mapping():
    board = board_from_prefix([
        {"row": 2, "col": 3, "player": "B"},
        {"row": 5, "col": 4, "player": "W"},
    ])
    state = board.current_state()
    assert board.current_player == 1
    assert state[0, 6, 3] == 1.0  # channel is current side; rows are vertically flipped
    assert state[1, 3, 4] == 1.0
    assert np.all(state[3] == 1.0)
    action = board.location_to_move([6, 7])
    assert action == 61
    assert board.move_to_location(action) == [6, 7]
    assert action in board.availables


def test_immediate_win_label_is_exhaustive_and_exact():
    board = board_with([(4, 0, 1), (4, 1, 1), (4, 2, 1), (4, 3, 1)])
    result = tactical_label(board)
    assert result["category"] == "immediate_win"
    assert result["correct_actions"] == [40]
    assert result["proof"]["legal_moves"] == 77


def test_unique_immediate_block_and_multiple_threat_loss():
    one = board_with([(0, 0, 2), (0, 1, 2), (0, 2, 2), (0, 3, 2)])
    label = tactical_label(one)
    assert label["category"] == "mandatory_block"
    assert label["correct_actions"] == [4]
    assert label["proof"]["checked_legal_actions"] == 77

    many = board_with([(0, 0, 2), (0, 1, 2), (0, 2, 2), (0, 3, 2),
                       (1, 0, 2), (1, 1, 2), (1, 2, 2), (1, 3, 2)])
    label = tactical_label(many)
    assert label["category"] == "forced_loss_no_single_block"
    assert label["exact_value"] == -1
    assert len(label["proof"]["opponent_winning_cells"]) == 2


def test_double_threat_proof_covers_every_defender_reply():
    # Black's move at (4, 3) creates two immediate winning cells at c=1,6.
    board = board_with([(4, 2, 1), (4, 4, 1), (4, 5, 1)])
    before = (dict(board.states), list(board.availables), board.current_player, board.last_move)
    label = tactical_label(board)
    assert label["category"] == "proved_double_threat"
    proof = label["proof"]["solutions"]
    entry = next(item for item in proof if item["action"] == 4 * 9 + 3)
    assert entry["threat_cells"] == [4 * 9 + 1, 4 * 9 + 6]
    assert entry["defender_reply_count"] == 77
    assert len(entry["responses"]) == 77
    assert all(item["remaining_wins"] for item in entry["responses"])
    assert (dict(board.states), list(board.availables), board.current_player, board.last_move) == before


def test_terminal_detection_and_value_target_perspective():
    board = board_with([(3, c, 1) for c in range(5)] + [(0, 0, 2), (0, 2, 2), (0, 4, 2), (1, 1, 2)], current=2)
    end, winner = board.game_end()
    assert end and winner == 1
    # Upstream Game.start_self_play stores +1 for winner-to-move samples,
    # -1 for loser-to-move samples, and 0 for a draw.
    def value_target(winner, player):
        return 0.0 if winner == -1 else (1.0 if player == winner else -1.0)
    assert value_target(1, 1) == 1.0
    assert value_target(1, 2) == -1.0
    assert value_target(-1, 1) == 0.0


def test_puct_backup_flips_value_to_action_maker():
    root = TreeNode(None, 1.0)
    child = TreeNode(root, 1.0)
    # Leaf evaluator says +1 for the side to move after the root move;
    # upstream _playout passes -leaf_value into update_recursive.
    child.update_recursive(-1.0)
    assert child._Q == -1.0
    assert root._Q == 1.0
    assert child._n_visits == root._n_visits == 1


def test_legal_action_mask_excludes_occupied_cells():
    net = ReferencePolicyValueNet(9, seed=770705)
    net.network.eval()
    board = board_with([(4, 4, 1)], current=2)
    pairs, value = net.policy_value_fn(board)
    actions = [int(action) for action, _ in pairs]
    assert 40 not in actions
    assert set(actions) == set(board.availables)
    # Upstream filters to legal cells but does not renormalize their softmax mass.
    assert sum(float(prob) for _, prob in pairs) < 1.0
    assert -1.0 <= float(value) <= 1.0


def test_rotation_reflection_augmentation_keeps_policy_on_stone_location():
    state = np.zeros((4, 9, 9), dtype=np.float32)
    r, c = 1, 5
    state[0, 8 - r, c] = 1.0  # current_state uses vertical row reversal
    state[3] = 1.0
    policy = np.zeros(81, dtype=np.float32)
    policy[r * 9 + c] = 1.0
    augmented = augment_reference_data([(state, policy, 1.0)])
    assert len(augmented) == 8
    seen = set()
    for aug_state, aug_policy, value in augmented:
        assert value == 1.0
        assert np.isclose(aug_policy.sum(), 1.0)
        sr, sc = np.argwhere(aug_state[0] == 1.0)[0]
        action = int(np.argmax(aug_policy))
        assert action == (8 - int(sr)) * 9 + int(sc)
        seen.add(action)
    assert len(seen) == 8


def test_tree_reuse_preserves_selected_subtree_and_resets_unknown_move():
    def policy(board):
        return [(a, 1.0 / len(board.availables)) for a in board.availables], 0.0
    mcts = MCTS(policy, c_puct=5.0, n_playout=2)
    mcts._root.expand([(7, 0.5), (8, 0.5)])
    retained = mcts._root._children[7]
    mcts.update_with_move(7)
    assert mcts._root is retained and mcts._root._parent is None
    mcts.update_with_move(80)
    assert mcts._root.is_root() and not mcts._root._children


def test_policy_update_loss_and_kl_adaptation_rules():
    net = ReferencePolicyValueNet(9, seed=770706)
    net.network.eval()
    states = np.zeros((2, 4, 9, 9), dtype=np.float32)
    policies = np.zeros((2, 81), dtype=np.float32)
    policies[0, 0] = 1.0
    policies[1, 1] = 1.0
    winners = np.asarray([1.0, -1.0], dtype=np.float32)
    loss, _ = net.train_step(states, policies, winners, 1e-4)
    assert loss == pytest.approx(net.last_policy_loss + net.last_value_loss, rel=1e-5, abs=1e-5)

    class FakeModel:
        def __init__(self, new_probs):
            self.calls = 0
            self.new_probs = new_probs
        def policy_value(self, states):
            p = np.zeros((len(states), 81), dtype=np.float64)
            if self.calls == 0:
                p[:, 0:2] = 0.5
            else:
                p[:, 0:2] = self.new_probs
            self.calls += 1
            return p, np.zeros((len(states), 1))
        def train_step(self, *args):
            return 1.0, 0.5

    replay = [(np.zeros((4, 9, 9)), np.eye(81, dtype=np.float32)[0], 1.0)]
    high = FakeModel((0.99, 0.01))
    _, _, multiplier = _policy_update(high, replay, batch_size=1, epochs=3,
                                      learning_rate=0.001, kl_target=0.01, lr_multiplier=1.0)
    assert multiplier == pytest.approx(1.0 / 1.5)
    low = FakeModel((0.5, 0.5))
    _, _, multiplier = _policy_update(low, replay, batch_size=1, epochs=3,
                                      learning_rate=0.001, kl_target=0.01, lr_multiplier=1.0)
    assert multiplier == pytest.approx(1.5)


def test_replay_sampling_without_replacement_matches_upstream_semantics():
    import random
    population = list(range(100))
    sample = random.Random(770707).sample(population, 32)
    assert len(sample) == len(set(sample)) == 32
    assert set(sample) <= set(population)
