"""Exact one-ply tactical stratification for the V7.8 E7 replay ablation.

Only sample indices change. The stored search-policy and terminal-value labels
are passed through unchanged.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
import hashlib
import random
from typing import Any

import numpy as np

from third_party.AlphaZero_Gomoku.game import Board
from .v7_7_e0_diagnosis import winning_moves


def board_from_state(state: np.ndarray) -> Board:
    data = np.asarray(state)
    if data.shape != (4, 9, 9):
        raise ValueError(f"expected (4,9,9) state, got {data.shape}")
    board = Board(width=9, height=9, n_in_row=5)
    board.init_board(0)
    own = np.flip(data[0], axis=0)
    opp = np.flip(data[1], axis=0)
    for row, col in np.argwhere(own > 0.5):
        board.states[int(row) * 9 + int(col)] = 1
    for row, col in np.argwhere(opp > 0.5):
        board.states[int(row) * 9 + int(col)] = 2
    board.availables = [a for a in range(81) if a not in board.states]
    board.current_player = 1
    board.last_move = -1
    return board


def exact_tactical_label(state: np.ndarray) -> tuple[str | None, tuple[int, ...]]:
    """Classify only exhaustive immediate wins and unique immediate blocks."""
    board = board_from_state(state)
    own = tuple(winning_moves(board, 1))
    if own:
        return "immediate_win", own
    opponent = tuple(winning_moves(board, 2))
    if len(opponent) == 1:
        return "mandatory_block", opponent
    return None, ()


def _canonical_d4(state: np.ndarray) -> bytes:
    own = np.flip(np.asarray(state)[0], axis=0).astype(np.int8)
    opp = np.flip(np.asarray(state)[1], axis=0).astype(np.int8)
    grid = own - opp
    forms = []
    for turns in range(4):
        rotated = np.rot90(grid, turns)
        forms.append(rotated.tobytes())
        forms.append(np.fliplr(rotated).tobytes())
    return min(forms)


def _row_signature(state: np.ndarray) -> bytes:
    return hashlib.blake2b(np.asarray(state, dtype=np.float16).tobytes(), digest_size=16).digest()


class TacticalReplaySampler:
    """50% uniform, 30% unique-block and 20% immediate-win batches.

    When a tactical stratum is too small, it is filled with uniformly sampled
    rows without replacement. Tactical quotas are sampled by D4-canonical
    position first, then by one stored orientation from that family.
    """

    def __init__(self) -> None:
        self._labels: dict[bytes, tuple[str | None, tuple[int, ...]]] = {}
        self.last_metrics: dict[str, Any] = {}
        self.refresh_metrics: dict[str, Any] = {}

    def _label(self, state: np.ndarray) -> tuple[str | None, tuple[int, ...]]:
        key = _row_signature(state)
        if key not in self._labels:
            self._labels[key] = exact_tactical_label(state)
        return self._labels[key]

    def _all_indices(self, replay: deque):
        labels: list[tuple[str | None, tuple[int, ...]]] = []
        families: dict[str, dict[bytes, list[int]]] = {
            "immediate_win": defaultdict(list), "mandatory_block": defaultdict(list)
        }
        for index, row in enumerate(replay):
            state, policy, _value = row
            category, actions = self._label(state)
            labels.append((category, actions))
            if category in families:
                families[category][_canonical_d4(state)].append(index)
        # Per-row target quality is diagnostic only; labels are never rewritten.
        mass_by_category: dict[str, list[float]] = {k: [] for k in families}
        top1_by_category: dict[str, list[bool]] = {k: [] for k in families}
        for index, (category, actions) in enumerate(labels):
            if category not in families:
                continue
            policy = np.asarray(replay[index][1], dtype=np.float32).reshape(-1)
            mass_by_category[category].append(float(policy[list(actions)].sum()))
            top1_by_category[category].append(int(np.argmax(policy)) in actions)
        self.refresh_metrics = {
            "buffer_rows": len(replay),
            "unique_d4_positions_by_category": {k: len(v) for k, v in families.items()},
            "row_count_by_category": dict(Counter(x[0] for x in labels if x[0] is not None)),
            "label_probability_mass_mean": {
                k: (float(np.mean(v)) if v else None) for k, v in mass_by_category.items()
            },
            "label_top1_rate": {
                k: (float(np.mean(v)) if v else None) for k, v in top1_by_category.items()
            },
            "classified_distinct_state_count": len(self._labels),
        }
        return labels, families

    @staticmethod
    def _take_families(families: dict[bytes, list[int]], count: int,
                       selected: set[int]) -> tuple[list[int], int]:
        available: dict[bytes, list[int]] = {}
        for key, indices in families.items():
            rows = [i for i in indices if i not in selected]
            if rows:
                available[key] = rows
        keys = list(available)
        chosen_keys = random.sample(keys, min(int(count), len(keys)))
        rows = [random.choice(available[key]) for key in chosen_keys]
        selected.update(rows)
        return rows, len(chosen_keys)

    def __call__(self, replay: deque, batch_size: int) -> list[tuple[np.ndarray, np.ndarray, float]]:
        if len(replay) < batch_size:
            raise ValueError("replay buffer is smaller than the requested batch")
        _, families = self._all_indices(replay)
        uniform_quota = int(batch_size * 0.50)
        block_quota = int(batch_size * 0.30)
        win_quota = int(batch_size) - uniform_quota - block_quota
        selected: set[int] = set()
        uniform = random.sample(range(len(replay)), uniform_quota)
        selected.update(uniform)
        blocks, block_families = self._take_families(families["mandatory_block"], block_quota, selected)
        wins, win_families = self._take_families(families["immediate_win"], win_quota, selected)
        fallback_count = batch_size - len(selected)
        if fallback_count:
            remaining = [i for i in range(len(replay)) if i not in selected]
            fallback = random.sample(remaining, min(fallback_count, len(remaining)))
            selected.update(fallback)
        indices = list(selected)
        if len(indices) < batch_size:
            remainder = [i for i in range(len(replay)) if i not in selected]
            indices.extend(random.sample(remainder, batch_size - len(indices)))
        random.shuffle(indices)
        selected_categories = Counter(self._label(replay[i][0])[0] for i in indices)
        self.last_metrics = {
            "requested_batch": batch_size,
            "selected_by_category": dict(selected_categories),
            "selected_unique_rows": len(set(indices)),
            "block_unique_d4_families": block_families,
            "win_unique_d4_families": win_families,
            "uniform_rows": uniform_quota,
            "fallback_rows": fallback_count,
            "actual_tactical_rows": sum(selected_categories[k] for k in ("immediate_win", "mandatory_block")),
            "actual_tactical_fraction": (sum(selected_categories[k] for k in ("immediate_win", "mandatory_block")) / batch_size),
            "source_label_probability_mass_mean": self.refresh_metrics["label_probability_mass_mean"],
            "source_label_top1_rate": self.refresh_metrics["label_top1_rate"],
            "unique_d4_positions_by_category": self.refresh_metrics["unique_d4_positions_by_category"],
        }
        return [replay[i] for i in indices]
