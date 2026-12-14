"""Integrity audit for the frozen-model V7.7 E0 diagnosis artifacts."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import hashlib
import json

import numpy as np

from .v7_7_e0_diagnosis import (ART, ROOT, atomic_json, board_from_prefix, make_board,
                                sha256_file, winning_moves)
from .v7_7_e0_report import read_jsonl


def validate() -> dict:
    reg = json.loads((ART / "config/registration.json").read_text(encoding="utf-8"))
    puzzle_path = ART / "results/tactical_positions.jsonl"
    puzzles = read_jsonl(puzzle_path)
    puzzle_hash = sha256_file(puzzle_path)
    reg_unsigned = dict(reg)
    saved_reg_hash = reg_unsigned.pop("registration_sha256")
    actual_reg_hash = hashlib.sha256(json.dumps(
        reg_unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()).hexdigest()
    assert puzzle_hash == reg["puzzle_dataset_sha256"]
    assert actual_reg_hash == saved_reg_hash
    assert len(puzzles) == 500
    assert len({r["position_id"] for r in puzzles}) == 500
    assert len({r["canonical_d4_key"] for r in puzzles}) == 500

    proof_paths_checked = 0
    for row in puzzles:
        board = board_from_prefix(row["prefix_moves"])
        assert row["current_player"] == ("B" if board.current_player == 1 else "W")
        tactical = row["tactical"]
        if tactical.get("complete_solution_set"):
            if tactical.get("category") == "forced_loss_no_single_block":
                assert tactical.get("correct_actions") == []
            else:
                assert tactical.get("correct_actions")
        proof = tactical.get("proof") or {}
        if proof.get("kind") == "enumerate_all_legal_one_move_wins":
            assert sorted(proof["winning_moves"]) == sorted(tactical["correct_actions"])
            assert len(proof["proof_paths"]) == len(proof["winning_moves"])
            actor = board.current_player
            for path in proof["proof_paths"]:
                replay = board_from_prefix(row["prefix_moves"])
                replay.do_move(int(path["moves"][0]))
                ended, winner = replay.game_end()
                assert ended and winner == actor
                proof_paths_checked += 1
        elif proof.get("kind") == "exhaustive_immediate_block":
            paths = proof["proof_paths_for_every_non_block"]
            block = int(tactical["correct_actions"][0])
            assert len(paths) == len(board.availables) - 1
            assert proof.get("all_other_legal_actions_leave_opponent_win") is True
            assert {int(p["root_action"]) for p in paths} == set(board.availables) - {block}
            actor = board.current_player
            blocked = board_from_prefix(row["prefix_moves"])
            blocked.do_move(block)
            assert not winning_moves(blocked, blocked.current_player)
            for path in paths:
                replay = board_from_prefix(row["prefix_moves"])
                replay.do_move(int(path["root_action"]))
                assert int(path["opponent_reply"]) in winning_moves(replay, replay.current_player)
                replay.do_move(int(path["opponent_reply"]))
                ended, winner = replay.game_end()
                assert ended and winner == 3 - actor
                proof_paths_checked += 1
        elif proof.get("kind") == "exhaustive_multiple_immediate_wins":
            paths = proof["proof_paths_for_every_root_action"]
            actor = board.current_player
            assert len(paths) == len(board.availables)
            assert {int(p["root_action"]) for p in paths} == set(board.availables)
            for path in paths:
                replay = board_from_prefix(row["prefix_moves"])
                replay.do_move(int(path["root_action"]))
                assert int(path["opponent_reply"]) in winning_moves(replay, replay.current_player)
                replay.do_move(int(path["opponent_reply"]))
                ended, winner = replay.game_end()
                assert ended and winner == 3 - actor
                proof_paths_checked += 1
        elif proof.get("kind") == "all_defender_replies_leave_an_immediate_win":
            for solution in proof.get("solutions", []):
                assert int(solution["action"]) in board.availables
                after_attack = board_from_prefix(row["prefix_moves"])
                attacker = after_attack.current_player
                after_attack.do_move(int(solution["action"]))
                responses = solution["responses"]
                assert len(responses) == solution["defender_reply_count"] == len(after_attack.availables)
                assert {int(x["reply"]) for x in responses} == set(after_attack.availables)
                for response in responses:
                    replay = board_from_prefix(row["prefix_moves"])
                    replay.do_move(int(solution["action"]))
                    defender = replay.current_player
                    replay.do_move(int(response["reply"]))
                    ended, winner = replay.game_end()
                    assert not (ended and winner == defender)
                    remaining = [int(a) for a in response["remaining_wins"]]
                    assert remaining
                    assert any(a in winning_moves(replay, attacker) for a in remaining)
                    proof_paths_checked += 1

    manifest = json.loads((ART / "config/model_manifest.json").read_text(encoding="utf-8"))
    model_hashes = {}
    for model in manifest["models"]:
        path = ROOT / model["path"]
        digest = sha256_file(path)
        assert digest == model["sha256"] == model["sha256_verified"]
        model_hashes[model["model_id"]] = digest

    d2 = read_jsonl(ART / "results/d2_network_metrics_timed.jsonl")
    d2_counts = Counter(r["model_id"] for r in d2)
    assert len(d2) == 2000 and d2_counts == Counter({m: 500 for m in model_hashes})
    assert len({(r["position_id"], r["model_id"]) for r in d2}) == 2000
    assert {r["position_id"] for r in d2} == {r["position_id"] for r in puzzles}

    d3 = read_jsonl(ART / "results/d3_mcts_metrics.jsonl")
    assert len(d3) == 1000
    assert len({(r["position_id"], r["simulations_configured"]) for r in d3}) == 1000
    assert Counter(r["simulations_configured"] for r in d3) == Counter({400: 500, 1600: 500})
    assert {r["position_id"] for r in d3} == {r["position_id"] for r in puzzles}

    ablation = read_jsonl(ART / "results/d3_legal_prior_ablation.jsonl")
    assert len(ablation) == 300
    assert len({r["position_id"] for r in ablation}) == 300
    assert all(r.get("prior_mode") == "renormalized_legal" for r in ablation)
    block_ids = {r["position_id"] for r in puzzles if r["category"] == "mandatory_block"}
    raw400_ids = {r["position_id"] for r in d3 if r["simulations_configured"] == 400}
    assert sum(r["position_id"] in block_ids and r["position_id"] in raw400_ids for r in ablation) == 100

    d4 = read_jsonl(ART / "results/d4_g30k_c_losses.jsonl")
    assert len(d4) == 110 and len({r["game_id"] for r in d4}) == 110
    d4_replayed = 0
    for game in d4:
        board = make_board(9, 5, 0)
        for i, move in enumerate(game["full_pgn_moves"]):
            if not move.get("opening") and move.get("actor") is None:
                raise AssertionError(f"missing actor metadata: {game['game_id']} ply={i}")
            action = int(move["row"]) * 9 + int(move["col"])
            assert action in board.availables, (game["game_id"], i, action)
            expected = "B" if board.current_player == 1 else "W"
            assert move["player"] == expected, (game["game_id"], i, move["player"], expected)
            board.do_move(action)
            ended, _ = board.game_end()
            assert not ended or i == len(game["full_pgn_moves"]) - 1
        ended, winner = board.game_end()
        assert ended
        expected_winner = -1 if game.get("winner_color") is None else 1 if game["winner_color"] == "B" else 2
        assert winner == expected_winner
        d4_replayed += 1

    d5 = json.loads((ART / "results/d5_selfplay_audit.json").read_text(encoding="utf-8"))
    sidecar = d5["sidecar_checks"]
    assert d5["full_metadata_games"] == 30000
    assert d5["sampled_sidecar_games"] == 1000
    assert sidecar["all_sampled_valid"] is True
    detail_ids = [r["game_id"] for r in sidecar["detailed_rows"]]
    assert len(detail_ids) == len(set(detail_ids)) == 1000
    sample_manifest = json.loads((ART / "results/d5_sample_manifest.json").read_text(encoding="utf-8"))
    assert sample_manifest["sample_count"] == 1000
    assert {r["game_id"] for r in sample_manifest["files"]} == set(detail_ids)
    sampled_values = 0
    for entry in sample_manifest["files"]:
        game_path = ART / "samples/d5_selfplay_1000" / f"{entry['game_id']}.json"
        sidecar_path = ART / "samples/d5_selfplay_1000" / f"{entry['game_id']}.npz"
        assert sha256_file(game_path) == entry["json"]["sha256"]
        assert sha256_file(sidecar_path) == entry["sidecar"]["sha256"]
        game = json.loads(game_path.read_text(encoding="utf-8"))
        assert game["game_id"] == entry["game_id"]
        assert len(game["moves"]) == int(game["move_count"])
        board = make_board(9, 5, 0)
        target_values = []
        for i, move in enumerate(game["moves"]):
            expected_player = "B" if board.current_player == 1 else "W"
            assert move["player"] == expected_player
            action = int(move["row"]) * 9 + int(move["col"])
            assert action in board.availables
            target_values.append(0 if game.get("winner_color") is None else
                                 1 if move["player"] == game["winner_color"] else -1)
            board.do_move(action)
            ended, _ = board.game_end()
            assert not ended or i == len(game["moves"]) - 1
        ended, winner = board.game_end()
        expected_winner = -1 if game.get("winner_color") is None else 1 if game["winner_color"] == "B" else 2
        assert ended and winner == expected_winner
        with np.load(sidecar_path, allow_pickle=False) as data:
            states, policies, values = data["states"], data["policies"], data["values"]
        n = len(game["moves"])
        assert states.shape == (n, 4, 9, 9) and policies.shape == (n, 81) and values.shape == (n,)
        assert np.isfinite(states).all() and np.isfinite(policies).all() and np.isfinite(values).all()
        assert np.allclose(policies.sum(axis=1), 1.0, atol=0.02)
        assert np.array_equal(values.astype(np.int8), np.asarray(target_values, dtype=np.int8))
        assert np.array_equal(np.rint(states[:, 0:2].sum(axis=(1, 2, 3))).astype(np.int16),
                              np.arange(n, dtype=np.int16))
        sampled_values += n

    summary = json.loads((ART / "results/summary.json").read_text(encoding="utf-8"))
    assert summary["d1"]["selected_positions"] == 500
    assert summary["d4"]["g30k_c_losses_analyzed"] == 110
    assert summary["d6"]["code_defect_confirmed"] is False

    return {
        "status": "passed",
        "registration_sha256": saved_reg_hash,
        "puzzle_dataset_sha256": puzzle_hash,
        "models_sha256_verified": model_hashes,
        "puzzles": len(puzzles), "unique_d4_positions": 500,
        "proof_paths_checked": proof_paths_checked,
        "d2_rows": len(d2), "d3_rows": len(d3), "legal_prior_ablation_rows": len(ablation),
        "d4_c_loss_games_replayed": d4_replayed,
        "d5_full_games_in_inventory": d5["full_metadata_games"],
        "d5_sampled_games_validated": d5["sampled_sidecar_games"],
        "d5_sampled_games_archived_and_replayed": len(detail_ids),
        "d5_sampled_training_states_validated": sampled_values,
        "training_or_weight_changes": False,
    }


if __name__ == "__main__":
    result = validate()
    atomic_json(ART / "results/integrity_audit.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
