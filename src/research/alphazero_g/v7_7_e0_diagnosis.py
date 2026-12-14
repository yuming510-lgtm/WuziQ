"""V7.7 E0 frozen-checkpoint bottleneck diagnosis (no training).

All puzzle labels are rule-derived. Exact labels are limited to exhaustive
one-ply wins/blocks and fully checked immediate double threats. Deeper threats
remain unknown unless a proof-producing extension is added later.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import math
import os
import random
import statistics
import time
from typing import Any

import numpy as np
import torch

from third_party.AlphaZero_Gomoku.game import Board
from third_party.AlphaZero_Gomoku.mcts_alphaZero import TreeNode
from .v5_reference import ReferencePolicyValueNet, instrumented_player, make_board

ROOT = Path(__file__).resolve().parents[3]
ART = ROOT / "research/g_v7_7_e0_bottleneck_diagnosis"
BOARD_SIZE = 9
WIN_N = 5
PUCT = 5.0
MODEL_SPECS = {
    "G5K": {"path": "research/g_v6_8/models/G5000.pt", "games": 5000,
            "states": 87999, "updates": 4999,
            "sha256": "cc383f0667cfe02b8e8ccbaecf51eccc2c4f088d56c836a4e91e016cfae3ee97"},
    "G12K": {"path": "research/g_v6_8/models/G12000.pt", "games": 12000,
             "states": 209807, "updates": 11999,
             "sha256": "19a12ca8a860275cd3253e10d68cacf445965acd75dc1587ad614c2515e03bd2"},
    "G30K": {"path": "research/g_v7_1/models/G30000.pt", "games": 30000,
             "states": 522270, "updates": 29999,
             "sha256": "fe8bfbac45ba1dcce090c48aedcbf7b1cac457ad3c21621192ad6f2dabc2cb2c"},
    "G50K": {"path": "research/g_v7_1/models/G50000.pt", "games": 50000,
             "states": 868295, "updates": 49999,
             "sha256": "e6ace3ea35fe078a64ad961b1110892ebafc600e79b816cb26f86065d2abecf3"},
}


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: str | Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def setup_torch() -> None:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def load_model(model_id: str) -> tuple[ReferencePolicyValueNet, dict[str, Any]]:
    spec = MODEL_SPECS[model_id]
    path = ROOT / spec["path"]
    digest = sha256_file(path)
    if digest != spec["sha256"]:
        raise ValueError(f"{model_id} SHA mismatch: {digest}")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    for key, expected in (("games_completed", spec["games"]),
                          ("environment_states", spec["states"]),
                          ("optimizer_updates", spec["updates"]),
                          ("board_size", 9), ("n_in_row", 5)):
        if int(ck.get(key, -1)) != int(expected):
            raise ValueError(f"{model_id} {key} mismatch: {ck.get(key)} != {expected}")
    net = ReferencePolicyValueNet(9, seed=770700)
    net.load_policy_param(ck["model_state"])
    net.network.eval()
    return net, {**spec, "model_id": model_id, "sha256_verified": digest,
                 "architecture": "AlphaZero_Gomoku 4-plane CNN 32/64/128",
                 "parameter_count": sum(p.numel() for p in net.network.parameters()),
                 "frozen": True}


def board_from_prefix(prefix: list[dict[str, Any]]) -> Board:
    board = make_board(9, 5, 0)
    for row in prefix:
        action = int(row["row"]) * 9 + int(row["col"])
        if action not in board.availables:
            raise ValueError(f"illegal or duplicate move in prefix: {row}")
        board.do_move(action)
        ended, _ = board.game_end()
        if ended and row is not prefix[-1]:
            raise ValueError("prefix continues after a terminal move")
    return board


def _would_win(board: Board, action: int, player: int) -> bool:
    r, c = divmod(int(action), 9)
    for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
        total = 1
        for sign in (-1, 1):
            rr, cc = r + sign * dr, c + sign * dc
            while 0 <= rr < 9 and 0 <= cc < 9 and board.states.get(rr * 9 + cc) == player:
                total += 1
                rr += sign * dr
                cc += sign * dc
        if total >= 5:
            return True
    return False


def winning_moves(board: Board, player: int) -> list[int]:
    return [a for a in board.availables if _would_win(board, a, player)]


def _canonical_key(board: Board) -> str:
    grid = np.zeros((9, 9), dtype=np.int8)
    sign = 1 if board.current_player == 1 else -1
    for action, player in board.states.items():
        r, c = divmod(int(action), 9)
        grid[r, c] = (1 if player == 1 else -1) * sign
    forms = []
    for k in range(4):
        rot = np.rot90(grid, k)
        forms.append(rot.tobytes())
        forms.append(np.fliplr(rot).tobytes())
    return min(forms).hex()


def tactical_label(board: Board, current_player: int | None = None) -> dict[str, Any]:
    """Return exact labels for tactics provable within at most two plies."""
    player = int(current_player or board.current_player)
    own_wins = winning_moves(board, player)
    if own_wins:
        return {"category": "immediate_win", "proof_status": "proved_exact",
                "correct_actions": own_wins, "complete_solution_set": True,
                "proof": {"kind": "enumerate_all_legal_one_move_wins", "legal_moves": len(board.availables),
                          "winning_moves": own_wins,
                          "proof_paths": [{"moves": [a], "terminal": "current_player_five_in_row"} for a in own_wins],
                          "plies": 1, "search_scope": "all legal actions; exact five-in-row rule"}, "exact_value": 1}

    enemy_wins = winning_moves(board, 3 - player)
    if enemy_wins:
        if len(enemy_wins) == 1:
            block = enemy_wins[0]
            counterexamples = [{"root_action": a, "opponent_reply": block,
                                "path": [a, block], "terminal": "opponent_five_in_row"}
                               for a in board.availables if a != block]
            return {"category": "mandatory_block", "proof_status": "proved_exact",
                    "correct_actions": [block], "complete_solution_set": True,
                    "proof": {"kind": "exhaustive_immediate_block", "opponent_winning_cells": enemy_wins,
                              "all_other_legal_actions_leave_opponent_win": True,
                              "checked_legal_actions": len(board.availables), "plies": 2,
                              "proof_paths_for_every_non_block": counterexamples,
                              "search_scope": "all current legal actions and all direct opponent winning cells"},
                    "exact_value": None}
        counterexamples = []
        for a in board.availables:
            reply = next((w for w in enemy_wins if w != a), enemy_wins[0])
            counterexamples.append({"root_action": a, "opponent_reply": reply,
                                    "path": [a, reply], "terminal": "opponent_five_in_row"})
        return {"category": "forced_loss_no_single_block", "proof_status": "proved_exact",
                "correct_actions": [], "complete_solution_set": True,
                "proof": {"kind": "exhaustive_multiple_immediate_wins", "opponent_winning_cells": enemy_wins,
                          "one_move_cannot_block_all": True, "checked_legal_actions": len(board.availables),
                          "proof_paths_for_every_root_action": counterexamples,
                          "plies": 2, "search_scope": "all current legal actions and all direct opponent winning cells"},
                "exact_value": -1}

    # Exhaustive root actions, then enumerate every legal reply to verify that
    # a double threat survives every defense. A single created threat is kept
    # as an unproved forcing candidate, never called a win.
    double: list[dict[str, Any]] = []
    single_threats: list[dict[str, Any]] = []
    original_last_move = board.last_move
    for action in list(board.availables):
        board.do_move(action)
        actor = 3 - board.current_player
        next_wins = winning_moves(board, actor)
        defender_wins = winning_moves(board, board.current_player)
        if len(next_wins) >= 2 and not defender_wins:
            replies = list(board.availables)
            response_proofs = []
            all_covered = True
            for reply in replies:
                board.do_move(reply)
                remaining = [w for w in next_wins if w != reply]
                board.states.pop(reply)
                board.availables.append(reply)
                board.availables.sort()
                board.current_player = actor
                board.last_move = action
                response_proofs.append({"reply": reply, "remaining_wins": remaining})
                if not remaining:
                    all_covered = False
            if all_covered:
                double.append({"action": action, "threat_cells": next_wins,
                               "defender_reply_count": len(replies), "responses": response_proofs})
        elif len(next_wins) == 1 and not defender_wins:
            single_threats.append({"action": action, "threat_cell": next_wins[0]})
        board.states.pop(action)
        board.availables.append(action)
        board.availables.sort()
        board.current_player = player
        board.last_move = original_last_move

    if double:
        actions = [x["action"] for x in double]
        return {"category": "proved_double_threat", "proof_status": "proved_forcing_win",
                "correct_actions": actions, "complete_solution_set": False,
                "proof": {"kind": "all_defender_replies_leave_an_immediate_win", "solutions": double,
                          "plies": 3}, "exact_value": 1}
    if single_threats:
        return {"category": "unproved_continuous_threat_candidate", "proof_status": "unknown",
                "correct_actions": [], "complete_solution_set": False,
                "proof": {"kind": "single_next_ply_threat_only", "candidates": single_threats,
                          "stated_limit": "defense not searched beyond one reply; not a forced-win proof"},
                "exact_value": None}
    return {"category": "ordinary_or_deeper_unknown", "proof_status": "unknown",
            "correct_actions": [], "complete_solution_set": False, "proof": None, "exact_value": None}


def _game_files() -> list[Path]:
    files = list((ROOT / "research/g_v7_1/results/games").glob("*.json"))
    for mode in ("N300", "N1500"):
        files.extend((ROOT / f"research/g_v7_6_fixed_node_growth/results/runner/G30000_{mode}/games").glob("*.json"))
    # Include V7.4 E3 games only when their format is compatible and recorded.
    files.extend((ROOT / "research/g_v7_4_e3/results/games").glob("*.json"))
    return sorted(set(files))


def collect_puzzle_candidates() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in _game_files():
        try:
            game = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(game, dict) or not isinstance(game.get("moves"), list) or not game["moves"]:
            continue
        if int(game.get("board_size", 9)) != 9 or int(game.get("n_in_row", 5)) != 5:
            continue
        board = make_board(9, 5, 0)
        prefix: list[dict[str, Any]] = []
        for idx, move in enumerate(game["moves"]):
            if "row" not in move or "col" not in move or move.get("player") not in ("B", "W"):
                continue
            expected = "B" if board.current_player == 1 else "W"
            if move["player"] != expected:
                break
            if len(prefix) >= 2 and idx < len(game["moves"]):
                key = _canonical_key(board)
                if key not in seen:
                    seen.add(key)
                    own_wins = winning_moves(board, board.current_player)
                    opp_wins = winning_moves(board, 3 - board.current_player)
                    if own_wins:
                        quick = "immediate_win"
                    elif len(opp_wins) == 1:
                        quick = "mandatory_block"
                    elif len(opp_wins) > 1:
                        quick = "forced_loss_no_single_block"
                    else:
                        quick = "ordinary_or_deeper_unknown"
                    winner = game.get("winner_color")
                    candidate = game.get("candidate") or game.get("model_id") or "unknown"
                    outcome = "draw" if winner is None else ("candidate_win" if winner == game.get("candidate_color") else "candidate_loss")
                    rows.append({
                        "position_id": f"puzzle_{len(rows):05d}", "source_game_id": game.get("game_id", path.stem),
                        "source_file": str(path.relative_to(ROOT)), "source_experiment": game.get("experiment_id", "unknown"),
                        "candidate_model": candidate, "candidate_training_games": game.get("candidate_games"),
                        "opponent": game.get("opponent", "unknown"), "game_outcome": outcome,
                        "winner_color": winner, "candidate_color": game.get("candidate_color"),
                        "move_index": len(prefix), "phase": "opening" if len(prefix) < 8 else "midgame" if len(prefix) < 18 else "late_game",
                        "prefix_moves": list(prefix), "current_player": expected, "quick_category": quick,
                        "canonical_d4_key": key,
                    })
            action = int(move["row"]) * 9 + int(move["col"])
            if action not in board.availables:
                break
            board.do_move(action)
            prefix.append({"row": int(move["row"]), "col": int(move["col"]), "player": move["player"]})
            ended, _ = board.game_end()
            if ended:
                break
    return rows


def select_tactical_positions(candidates: list[dict[str, Any]], target: int = 500,
                              seed: int = 770701) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        buckets[row["quick_category"]].append(row)
    for values in buckets.values():
        rng.shuffle(values)
    quotas = {"immediate_win": 115, "mandatory_block": 115,
              "forced_loss_no_single_block": 25, "ordinary_or_deeper_unknown": target - 255}
    selected: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for category, quota in quotas.items():
        for row in buckets.get(category, [])[:quota]:
            row = dict(row)
            row["position_id"] = f"tactical_{len(selected):05d}"
            selected.append(row)
            used_ids.add(row["canonical_d4_key"])
    if len(selected) < target:
        remainder = [r for group in buckets.values() for r in group if r["canonical_d4_key"] not in used_ids]
        rng.shuffle(remainder)
        for row in remainder[: target - len(selected)]:
            row = dict(row)
            row["position_id"] = f"tactical_{len(selected):05d}"
            selected.append(row)
    selected = selected[:target]
    for row in selected:
        board = board_from_prefix(row["prefix_moves"])
        row["tactical"] = tactical_label(board)
        row["category"] = row["tactical"]["category"]
        row["proof_status"] = row["tactical"]["proof_status"]
    return selected


def policy_metrics(model: ReferencePolicyValueNet, row: dict[str, Any]) -> dict[str, Any]:
    board = board_from_prefix(row["prefix_moves"])
    state = np.ascontiguousarray(board.current_state()[None, ...], dtype=np.float32)
    inference_cpu_start = time.process_time()
    inference_wall_start = time.perf_counter()
    probs, values = model.policy_value(state)
    inference_cpu_seconds = time.process_time() - inference_cpu_start
    inference_wall_seconds = time.perf_counter() - inference_wall_start
    p = np.asarray(probs[0], dtype=np.float64)
    legal = np.asarray(board.availables, dtype=np.int64)
    legal_mass = float(p[legal].sum())
    order = legal[np.argsort(-p[legal], kind="stable")]
    tactics = row["tactical"]
    correct = set(int(a) for a in tactics.get("correct_actions", []))
    exact = tactics["proof_status"] in {"proved_exact", "proved_forcing_win"} and bool(correct)
    ranks = [int(np.where(order == action)[0][0]) + 1 for action in correct if action in order]
    return {
        "position_id": row["position_id"], "model_id": model.__dict__.get("e0_model_id"),
        "inference_cpu_seconds": inference_cpu_seconds, "inference_wall_seconds": inference_wall_seconds,
        "category": row["category"], "proof_status": row["proof_status"],
        "top1_action": int(order[0]), "top1_correct": bool(exact and int(order[0]) in correct),
        "top3_correct": bool(exact and bool(set(order[:3].tolist()) & correct)),
        "top5_correct": bool(exact and bool(set(order[:5].tolist()) & correct)),
        "correct_action_probability_mass": float(sum(p[a] for a in correct)),
        "best_correct_action_probability": float(max((p[a] for a in correct), default=0.0)),
        "best_correct_rank": min(ranks) if ranks else None,
        "policy_entropy_full": float(-np.sum(p[p > 0] * np.log(p[p > 0]))),
        "policy_entropy_legal_conditional": float(-np.sum((p[legal] / max(legal_mass, 1e-15)) * np.log(np.maximum(p[legal] / max(legal_mass, 1e-15), 1e-15)))),
        "legal_policy_mass": legal_mass, "illegal_policy_mass": max(0.0, 1.0 - legal_mass),
        "value_to_play": float(np.asarray(values).reshape(-1)[0]),
        "exact_value": tactics.get("exact_value"),
        "value_absolute_error": (abs(float(np.asarray(values).reshape(-1)[0]) - float(tactics["exact_value"]))
                                 if tactics.get("exact_value") is not None else None),
        "value_sign_correct": (float(np.asarray(values).reshape(-1)[0]) * float(tactics["exact_value"]) > 0
                               if tactics.get("exact_value") not in (None, 0) else None),
        "correct_actions": sorted(correct), "correct_set_scored": exact,
    }


def mcts_metrics(model: ReferencePolicyValueNet, row: dict[str, Any], simulations: int,
                 prior_mode: str = "raw") -> dict[str, Any]:
    board = board_from_prefix(row["prefix_moves"])
    if prior_mode == "raw":
        policy_fn = model.policy_value_fn
    elif prior_mode == "renormalized_legal":
        def policy_fn(state):
            priors, value = model.policy_value_fn(state)
            priors = list(priors)
            total = sum(float(p) for _, p in priors)
            return ([(a, float(p) / total) for a, p in priors] if total > 0 else priors), value
    else:
        raise ValueError(f"unknown prior mode {prior_mode}")
    player = instrumented_player(policy_fn, c_puct=PUCT, n_playout=int(simulations), is_selfplay=False)
    np.random.seed(770703 + int(row["position_id"].split("_")[-1]) + simulations)
    started = time.process_time()
    wall_started = time.perf_counter()
    actions, probs = player.mcts.get_move_probs(board, temp=0.001)
    cpu = time.process_time() - started
    wall = time.perf_counter() - wall_started
    selected = int(actions[int(np.argmax(probs))])
    root = player.mcts._root
    children = []
    for action, child in root._children.items():
        children.append({"action": int(action), "visits": int(child._n_visits), "q": float(child._Q),
                         "prior": float(child._P), "puct_score": float(child.get_value(PUCT))})
    children.sort(key=lambda x: (-x["visits"], x["action"]))
    correct = set(int(a) for a in row["tactical"].get("correct_actions", []))
    exact = row["tactical"]["proof_status"] in {"proved_exact", "proved_forcing_win"} and bool(correct)
    net = getattr(model, "_last_policy_metrics", {}).get(row["position_id"], {})
    return {
        "position_id": row["position_id"], "model_id": "G30K", "simulations_configured": simulations,
        "prior_mode": prior_mode,
        "selected_action": selected, "selected_correct": bool(exact and selected in correct),
        "correct_root_visits": int(sum(x["visits"] for x in children if x["action"] in correct)),
        "correct_initial_policy_mass": float(net.get("correct_action_probability_mass", 0.0)),
        "root_children": len(children), "root_child_visits": sum(x["visits"] for x in children),
        "tree_nodes": player.last_search_stats.get("tree_nodes"),
        "tree_depth": player.last_search_stats.get("tree_depth"),
        "cpu_seconds": cpu, "wall_seconds": wall,
        "children": children, "correct_actions": sorted(correct), "correct_set_scored": exact,
        "error_class": ("A" if exact and bool(net.get("top1_correct")) and selected in correct else
                        "B" if exact and not bool(net.get("top1_correct")) and selected in correct else
                        "C" if exact and bool(net.get("top1_correct")) and selected not in correct else
                        "D" if exact and not bool(net.get("top1_correct")) and selected not in correct else "unscored_unknown"),
    }


def audit_games(root: Path | None = None, sample_n: int = 1000, seed: int = 770704) -> dict[str, Any]:
    root = root or ROOT
    game_dir = root / "research/g_v6_9/raw/selfplay/reference400_empty"
    files = sorted(game_dir.glob("*.json"), key=lambda p: int(p.stem.rsplit("-", 1)[-1]))
    if not files:
        raise FileNotFoundError(game_dir)
    # Full-metadata census; sidecar checks use a deterministic time-stratified sample.
    all_rows = []
    for path in files:
        d = json.loads(path.read_text(encoding="utf-8"))
        all_rows.append({"path": path, "game_id": d["game_id"], "move_count": int(d["move_count"]),
                         "winner_color": d.get("winner_color"), "seed": d.get("seed"),
                         "moves": d["moves"], "training_state_count": d.get("training_state_count")})
    sample_n = min(sample_n, len(all_rows))
    # Equally spaced indices cover the complete 20K-50K training range.
    indices = sorted(set(int(x) for x in np.linspace(0, len(all_rows) - 1, sample_n)))
    sampled = [all_rows[i] for i in indices]
    outcomes = Counter(r["winner_color"] or "draw" for r in all_rows)
    lengths = [r["move_count"] for r in all_rows]
    opening_signatures = Counter(hashlib.sha256(json.dumps(
        [(m["player"], int(m["row"]), int(m["col"])) for m in r["moves"][:6]],
        separators=(",", ":")).encode()).hexdigest() for r in all_rows)
    stage_bins = Counter("20K-30K" if i < 10000 else "30K-40K" if i < 20000 else "40K-50K"
                         for i in range(len(all_rows)))
    sidecar_metrics = []
    sampled_value_counts = Counter()
    sampled_tactic_counts: dict[str, Counter] = defaultdict(Counter)
    sampled_policy_stage_counts: dict[str, Counter] = defaultdict(Counter)
    sampled_replay_checks = Counter()
    for row in sampled:
        idx = int(row["game_id"].rsplit("-", 1)[-1])
        sidecar = row["path"].with_suffix(".npz")
        with np.load(sidecar, allow_pickle=False) as data:
            states, policies, values = data["states"], data["policies"], data["values"]
        n = len(row["moves"])
        if states.shape != (n, 4, 9, 9) or policies.shape != (n, 81) or values.shape != (n,):
            raise ValueError(f"sidecar shape mismatch {row['game_id']}: {states.shape} {policies.shape} {values.shape}")
        if not np.isfinite(states).all() or not np.isfinite(policies).all() or np.any(policies < -1e-6):
            raise ValueError(f"nonfinite or negative sidecar values: {row['game_id']}")
        sums = np.sum(policies.astype(np.float64), axis=1)
        if not np.allclose(sums, 1.0, atol=0.02):
            raise ValueError(f"policy row not normalized: {row['game_id']} min/max={sums.min()}/{sums.max()}")
        expected_values = []
        win = row["winner_color"]
        for move in row["moves"]:
            expected_values.append(0 if win is None else 1 if move["player"] == win else -1)
        if not np.array_equal(values.astype(np.int8), np.asarray(expected_values, dtype=np.int8)):
            raise ValueError(f"value target perspective mismatch: {row['game_id']}")
        occupied = states[:, 0:2].astype(np.float32).sum(axis=(1, 2, 3))
        if not np.array_equal(np.rint(occupied).astype(np.int16), np.arange(n, dtype=np.int16)):
            raise ValueError(f"state occupancy does not align with move index: {row['game_id']}")
        sampled_value_counts.update({str(int(v)): int(np.sum(values == v)) for v in (-1, 0, 1)})
        taken_probs = [float(policies[i, int(m["row"]) * 9 + int(m["col"])]) for i, m in enumerate(row["moves"])]
        for i, move in enumerate(row["moves"]):
            ply_stage = "opening_0_5" if i < 6 else "middle_6_14" if i < 15 else "late_15_plus"
            action = int(move["row"]) * 9 + int(move["col"])
            sampled_policy_stage_counts[ply_stage]["moves"] += 1
            sampled_policy_stage_counts[ply_stage]["chosen_action_top1"] += int(int(np.argmax(policies[i])) == action)
            sampled_policy_stage_counts[ply_stage]["chosen_action_probability_sum"] += float(policies[i, action])
        board = make_board(9, 5, 0)
        stage = "20K-30K" if idx < 30000 else "30K-40K" if idx < 40000 else "40K-50K"
        for i, move in enumerate(row["moves"]):
            expected_player = "B" if board.current_player == 1 else "W"
            if move.get("player") != expected_player:
                raise ValueError(f"wrong side to move in {row['game_id']} at ply {i}")
            own_wins = winning_moves(board, board.current_player)
            opponent_wins = winning_moves(board, 3 - board.current_player)
            action = int(move["row"]) * 9 + int(move["col"])
            sampled_tactic_counts[stage]["moves"] += 1
            if own_wins:
                sampled_tactic_counts[stage]["immediate_win_opportunities"] += 1
                sampled_tactic_counts[stage]["immediate_win_misses"] += int(action not in own_wins)
            elif len(opponent_wins) == 1:
                sampled_tactic_counts[stage]["unique_block_opportunities"] += 1
                sampled_tactic_counts[stage]["unique_block_misses"] += int(action != opponent_wins[0])
            elif len(opponent_wins) > 1:
                sampled_tactic_counts[stage]["already_forced_positions"] += 1
            if action not in board.availables:
                raise ValueError(f"illegal self-play action in {row['game_id']} at ply {i}")
            board.do_move(action)
            ended, winner = board.game_end()
            if ended and i != n - 1:
                raise ValueError(f"self-play moves continue after terminal: {row['game_id']}")
        ended, winner = board.game_end()
        expected_winner = -1 if row["winner_color"] is None else 1 if row["winner_color"] == "B" else 2
        if not ended or winner != expected_winner:
            raise ValueError(f"self-play terminal result differs from replay: {row['game_id']}")
        sampled_replay_checks["legal_complete_games"] += 1
        sidecar_metrics.append({"game_id": row["game_id"], "move_count": n,
                                "policy_sum_mean": float(np.mean(sums)), "policy_min_taken_probability": min(taken_probs),
                                "policy_mean_taken_probability": float(np.mean(taken_probs)),
                                "chosen_action_top1_rate": float(np.mean([int(np.argmax(policies[i])) == int(m["row"]) * 9 + int(m["col"])
                                                                          for i, m in enumerate(row["moves"])])),
                                "values_match_game_outcome": True, "states_moves_align": True})
    # Reconstruct exact terminal and training-time replay window from all 30K games.
    replay_capacity_augmented = 10_000
    remaining = replay_capacity_augmented
    retained_fragments = []
    for row in reversed(all_rows):
        augmented = row["move_count"] * 8
        keep = min(remaining, augmented)
        if keep <= 0:
            break
        retained_fragments.append({"game_id": row["game_id"], "move_count": row["move_count"],
                                   "augmented_rows_retained": keep, "is_partial_game": keep < augmented})
        remaining -= keep
        if remaining == 0:
            break
    count = len(all_rows)
    return {
        "source": "V6.9 raw self-play reference400_empty, training games 20,000..49,999",
        "full_metadata_games": count, "sampled_sidecar_games": len(sidecar_metrics),
        "sample_indices_sha256": hashlib.sha256(",".join(map(str, indices)).encode()).hexdigest(),
        "game_length_mean": float(statistics.mean(lengths)), "game_length_median": float(statistics.median(lengths)),
        "game_length_min": min(lengths), "game_length_max": max(lengths),
        "outcome_counts": dict(outcomes), "stage_bins": dict(stage_bins),
        "six_ply_opening_repetition": {"unique_prefix_count": len(opening_signatures),
                                       "unique_prefix_rate": len(opening_signatures) / max(1, count),
                                       "most_repeated_prefix_games": max(opening_signatures.values()),
                                       "top_10_prefix_counts": opening_signatures.most_common(10)},
        "outcome_games_from_prior_v6_9_audit": {"B_win": 19504, "W_win": 10491, "draw": 5},
        "sidecar_checks": {"all_sampled_valid": True,
                           "sample_value_label_counts": dict(sampled_value_counts),
                           "sampled_complete_legal_replays": int(sampled_replay_checks["legal_complete_games"]),
                           "tactical_move_counts_by_training_stage": {k: dict(v) for k, v in sampled_tactic_counts.items()},
                           "chosen_action_relative_to_pre_noise_policy_by_ply_stage": {
                               k: {**dict(v),
                                   "chosen_action_top1_rate": v["chosen_action_top1"] / max(1, v["moves"]),
                                   "chosen_action_mean_policy_probability": v["chosen_action_probability_sum"] / max(1, v["moves"])}
                               for k, v in sampled_policy_stage_counts.items()},
                           "policy_sum_mean": float(np.mean([r["policy_sum_mean"] for r in sidecar_metrics])),
                           "chosen_action_top1_rate_mean": float(np.mean([r["chosen_action_top1_rate"] for r in sidecar_metrics])),
                           "chosen_action_probability_mean": float(np.mean([r["policy_mean_taken_probability"] for r in sidecar_metrics])),
                           "detailed_rows": sidecar_metrics},
        "replay_reconstruction": {"buffer_capacity_augmented_rows": replay_capacity_augmented,
                                  "augmentation_factor": 8, "rows_after_last_game": 0,
                                  "retained_game_fragments": retained_fragments,
                                  "approx_game_horizon": len(retained_fragments),
                                  "partial_oldest_game": bool(retained_fragments and retained_fragments[-1]["is_partial_game"]),
                                  "interpretation": "exact FIFO replay-window reconstruction assuming every game contributes 8 rows per state and the upstream deque is unchanged"},
        "action_sampling_audit": {"temperature": 1.0, "dirichlet_alpha": 0.3, "noise_fraction": 0.25,
                                  "noise_injection_location": "after MCTS probabilities, in MCTSPlayer.get_action before sampling",
                                  "per_move_noise_vector_saved": False, "rng_state_per_move_saved": False,
                                  "causal_attribution_of_individual_move_to_noise": "unidentifiable from archived logs",
                                  "stored_policy_is_pre_noise_search_distribution": True},
    }


def audit_c_losses(limit: int = 120) -> list[dict[str, Any]]:
    losses = []
    files = []
    files.extend((ROOT / "research/g_v7_1/results/games").glob("V71_G30000_vs_C*.json"))
    for mode in ("N300", "N1500"):
        files.extend((ROOT / f"research/g_v7_6_fixed_node_growth/results/runner/G30000_{mode}/games").glob("*.json"))
    for path in sorted(set(files)):
        game = json.loads(path.read_text(encoding="utf-8"))
        if game.get("winner_color") is None or game.get("winner_color") == game.get("candidate_color"):
            continue
        board = make_board(9, 5, 0)
        first_error = None
        forced_loss_observed = None
        g_moves = 0
        for index, move in enumerate(game["moves"]):
            actor = str(move.get("actor", ""))
            is_g = actor in {"G30000", "G30K"} or (not actor and move.get("player") == game.get("candidate_color") and move.get("algorithm", "").startswith("AlphaZero"))
            player = board.current_player
            own = winning_moves(board, player)
            opp = winning_moves(board, 3 - player)
            action = int(move["row"]) * 9 + int(move["col"])
            if is_g:
                g_moves += 1
                if own and action not in own:
                    first_error = {"move_index": index, "actor": actor or "G30000", "category": "missed_immediate_win",
                                   "available_wins": own, "played_action": action,
                                   "proof": "exhaustive one-move win enumeration"}
                elif not own and len(opp) == 1 and action not in opp:
                    first_error = {"move_index": index, "actor": actor or "G30000", "category": "missed_unique_block",
                                   "opponent_winning_cell": opp[0], "played_action": action,
                                   "proof": "opponent has exactly one immediate winning cell; this action leaves it open"}
                elif not own and len(opp) > 1:
                    forced_loss_observed = {"move_index": index, "opponent_winning_cells": opp,
                                            "played_action": action,
                                            "evidence": "the position is already lost within one reply; this alone does not identify which earlier move caused it"}
            if action not in board.availables:
                raise ValueError(f"illegal move in historical loss {game['game_id']}")
            board.do_move(action)
            ended, _ = board.game_end()
            if ended:
                break
            if first_error or forced_loss_observed:
                break
        losses.append({"game_id": game.get("game_id"), "source_file": str(path.relative_to(ROOT)),
                       "opponent": game.get("opponent"), "candidate_color": game.get("candidate_color"),
                       "winner_color": game.get("winner_color"), "move_count": game.get("move_count"),
                       "g_decision_count_scanned": g_moves, "earliest_verifiable_error": first_error,
                       "forced_loss_first_observed": forced_loss_observed,
                       "root_cause": first_error["category"] if first_error else "unknown_no_proven_local_tactic",
                       "full_pgn_moves": game["moves"]})
    return losses[:limit]


def core_implementation_audit() -> dict[str, Any]:
    source_paths = ["third_party/AlphaZero_Gomoku/game.py",
                    "third_party/AlphaZero_Gomoku/mcts_alphaZero.py",
                    "third_party/AlphaZero_Gomoku/policy_value_net_pytorch.py",
                    "src/research/alphazero_g/v5_training.py",
                    "src/research/alphazero_g/v6_9_training.py"]
    hashes = {p: sha256_file(ROOT / p) for p in source_paths}
    findings = [
        {"item": "state_encoding", "status": "correct_for_registered_start_player_0",
         "evidence": "Board.current_state encodes own/opponent stones in planes 0/1, last move in plane 2, and flips the row axis; plane 3 is set from move-count parity.",
         "limitation": "plane 3 is correct for the registered default start_player=0; a non-default starting color would not be represented by parity alone.",
         "test": "test_state_encoding_current_player_and_action_index_mapping"},
        {"item": "current_player_and_color_view", "status": "consistent",
         "evidence": "policy/value input is side-to-move relative; winner targets are +1 for winner-to-move and -1 for loser-to-move in upstream Game.start_self_play.",
         "test": "test_state_encoding_current_player_and_action_index_mapping; test_terminal_detection_and_value_target_perspective"},
        {"item": "policy_action_index", "status": "consistent",
         "evidence": "internal action is row*width+col; board move conversion is inverse; legal policy values are indexed by those internal actions. D4 augmentation applies the inverse vertical flip around the transformed state.",
         "test": "test_state_encoding_current_player_and_action_index_mapping; test_rotation_reflection_augmentation_keeps_policy_on_stone_location"},
        {"item": "value_label_sign", "status": "correct",
         "evidence": "upstream assigns winner_z by equality of current_players and winner; draw is 0." ,
         "test": "test_terminal_detection_and_value_target_perspective"},
        {"item": "mcts_value_backup_sign", "status": "correct",
         "evidence": "_playout passes -leaf_value into TreeNode.update_recursive; recursive backup alternates sign by parent edge. Terminal value is first expressed for side to move.",
         "test": "test_puct_backup_flips_value_to_action_maker; tests/test_alphazero_g_puct.py"},
        {"item": "rotation_mirror_augmentation", "status": "correct_in_tested_mapping",
         "evidence": "the stored state and action vector use complementary vertical flips; eight D4 transforms are generated.",
         "test": "test_rotation_reflection_augmentation_keeps_policy_on_stone_location"},
        {"item": "terminal_detection", "status": "correct_for_replayed_complete_games",
         "evidence": "Board.has_a_winner checks five directions; game_end handles a full board; sampled self-play terminal outcomes are replay checked.",
         "test": "test_terminal_detection_and_value_target_perspective; D5 1000-game replay audit"},
        {"item": "illegal_action_mask", "status": "legal_moves_only_in_MCTS_prior_list",
         "evidence": "policy_value_fn filters action priors to board.availables; the policy head itself remains a softmax over all 81 actions.",
         "test": "test_legal_action_mask_excludes_occupied_cells"},
        {"item": "tree_reuse", "status": "correct",
         "evidence": "self-play retains the played child and detaches it as root; non-self-play resets the root after each move.",
         "test": "test_tree_reuse_preserves_selected_subtree_and_resets_unknown_move"},
        {"item": "replay_sampling", "status": "uniform_over_augmented_state_rows_not_games",
         "evidence": "random.sample(replay,batch_size) samples rows without replacement. Each game contributes 8 augmented rows per state and the deque capacity is 10000.",
         "test": "test_replay_sampling_without_replacement_matches_upstream_semantics"},
        {"item": "kl_adaptive_learning_rate", "status": "matches_registered_rule",
         "evidence": "training stops after KL>4*target; multiplier divides by 1.5 if KL>2*target, multiplies by 1.5 if KL<target/2, bounded by 0.1 and 10.",
         "test": "test_policy_update_loss_and_kl_adaptation_rules"},
        {"item": "policy_value_loss", "status": "standard_objective",
         "evidence": "policy cross-entropy to MCTS visit distribution plus MSE to terminal winner target; Adam weight_decay=1e-4 applies L2 regularization.",
         "test": "test_policy_update_loss_and_kl_adaptation_rules"},
        {"item": "legal_prior_renormalization", "status": "confirmed_search_characteristic_and_candidate_issue",
         "evidence": "network softmax is over all 81 actions and policy_value_fn filters occupied cells without renormalizing remaining legal priors; PUCT uses the raw prior values.",
         "measured_effect": "D2 reports legal-policy mass; this is an implementation/search-scale concern, not a proven sole cause of weak play.",
         "test": "D3 raw-vs-renormalized legal-prior ablation"},
    ]
    return {"source_sha256": hashes, "findings": findings,
            "code_defect_confirmed": False,
            "verified_behavior_concern": "the current upstream PUCT uses unnormalized legal priors after masking, which reduces total exploration prior mass as illegal-action probability grows",
            "training_checkpoint_or_weights_modified": False}


def ci_wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float] | None:
    if total <= 0:
        return None
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["manifest", "collect", "d2", "d3", "d4", "d5", "d6"])
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--simulations", choices=["400", "1600", "both"], default="400")
    parser.add_argument("--prior-mode", choices=["raw", "renormalized_legal"], default="raw")
    parser.add_argument("--model", default="G30K")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--take", type=int, default=0)
    args = parser.parse_args()
    setup_torch()
    (ART / "results").mkdir(parents=True, exist_ok=True)
    if args.command == "manifest":
        models = []
        for model_id in MODEL_SPECS:
            _, row = load_model(model_id)
            models.append(row)
        payload = {"experiment_id": "WuziQ V7.7 E0", "training": False,
                   "weights_modified": False, "models": models,
                   "base_training_commit": "ee21194909002628318f7b0bb546aec63e8936d0",
                   "fixed_node_baseline": "7f99647e6bb789c905a07aedece282ff92dff409"}
        atomic_json(ART / "config/model_manifest.json", payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    elif args.command == "collect":
        candidates = collect_puzzle_candidates()
        rows = select_tactical_positions(candidates, args.limit)
        out = ART / "results/tactical_positions.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
        summary = {"candidate_positions_after_D4_dedup": len(candidates), "selected_positions": len(rows),
                   "category_counts": dict(Counter(r["category"] for r in rows)),
                   "proof_status_counts": dict(Counter(r["proof_status"] for r in rows)),
                   "source_games": dict(Counter(r["source_experiment"] for r in rows)),
                   "game_outcomes": dict(Counter(r["game_outcome"] for r in rows)),
                   "model_stages": dict(Counter(str(r["candidate_training_games"]) for r in rows)),
                   "d4_unique": len({r["canonical_d4_key"] for r in rows}) == len(rows)}
        atomic_json(ART / "results/tactical_positions_summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif args.command == "d2":
        positions = [json.loads(x) for x in (ART / "results/tactical_positions.jsonl").read_text(encoding="utf-8").splitlines()]
        subset = positions[args.offset: args.offset + args.take if args.take else None]
        out = ART / "results/d2_network_metrics_timed.jsonl"
        existing = out.read_text(encoding="utf-8").splitlines() if out.exists() else []
        done = {(json.loads(x)["position_id"], json.loads(x)["model_id"]) for x in existing}
        with out.open("a", encoding="utf-8") as f:
            for model_id in MODEL_SPECS:
                model, _ = load_model(model_id)
                model.e0_model_id = model_id
                for row in subset:
                    if (row["position_id"], model_id) in done:
                        continue
                    f.write(json.dumps(policy_metrics(model, row), ensure_ascii=False, sort_keys=True) + "\n")
                    f.flush()
            f.flush()
        print(f"d2 rows={sum(1 for _ in out.open())}; positions_in_batch={len(subset)}")
    elif args.command == "d3":
        positions = [json.loads(x) for x in (ART / "results/tactical_positions.jsonl").read_text(encoding="utf-8").splitlines()]
        subset = positions[args.offset: args.offset + args.take if args.take else None]
        net_path = ART / "results/d2_network_metrics.jsonl"
        if not net_path.exists():
            raise FileNotFoundError("D2 output is required so network/search error classes share the same policy result")
        net_rows = [json.loads(x) for x in net_path.read_text(encoding="utf-8").splitlines() if json.loads(x)["model_id"] == "G30K"]
        model, _ = load_model("G30K")
        model.e0_model_id = "G30K"
        model._last_policy_metrics = {r["position_id"]: r for r in net_rows}
        out = ART / ("results/d3_mcts_metrics.jsonl" if args.prior_mode == "raw"
                     else "results/d3_legal_prior_ablation.jsonl")
        existing = out.read_text(encoding="utf-8").splitlines() if out.exists() else []
        done = {(json.loads(x)["position_id"], int(json.loads(x)["simulations_configured"]), json.loads(x).get("prior_mode", "raw")) for x in existing}
        progress_path = ART / "recovery/progress.json"
        completed = len(done)
        with out.open("a", encoding="utf-8") as f:
            for row in subset:
                for sims in (args.simulations,):
                    budgets = (400, 1600) if sims == "both" else (int(sims),)
                    for budget in budgets:
                      if (row["position_id"], budget, args.prior_mode) in done:
                        continue
                      data = mcts_metrics(model, row, budget, prior_mode=args.prior_mode)
                      f.write(json.dumps(data, ensure_ascii=False, sort_keys=True) + "\n")
                      f.flush()
                      completed += 1
                      atomic_json(progress_path, {"phase": "D3", "simulation_budget": budget, "prior_mode": args.prior_mode,
                                    "latest_position_id": row["position_id"], "completed_rows": completed,
                                    "updated_unix": time.time()})
                if (int(row["position_id"].split("_")[-1]) + 1) % 10 == 0:
                    print(f"D3 progress: position={row['position_id']} rows={completed}", flush=True)
        print(f"d3 rows={sum(1 for _ in out.open())}; positions_in_batch={len(subset)}; sims={args.simulations}")
    elif args.command == "d4":
        rows = audit_c_losses(args.limit)
        path = ART / "results/d4_g30k_c_losses.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
        print(json.dumps({"analyzed_losses": len(rows), "first_verifiable_error_counts": dict(Counter(r["root_cause"] for r in rows)),
                          "total_c_loss_inventory": len(rows)}, ensure_ascii=False, indent=2))
    elif args.command == "d5":
        summary = audit_games(sample_n=args.limit)
        atomic_json(ART / "results/d5_selfplay_audit.json", summary)
        print(json.dumps({k: v for k, v in summary.items() if k != "sidecar_checks"}, ensure_ascii=False, indent=2))
    elif args.command == "d6":
        audit = core_implementation_audit()
        atomic_json(ART / "results/d6_core_implementation_audit.json", audit)
        print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
