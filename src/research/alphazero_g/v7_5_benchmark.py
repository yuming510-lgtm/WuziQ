"""Reusable frozen C-node benchmark for later 9x9 AlphaZero models.

External models may supply a factory returning an object with a V5-compatible
policy_value_fn(board) method. The search, opening schedule and C engine remain
the frozen V7.5 implementations.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import platform
import re
from pathlib import Path

import numpy as np

from src.research.alphazero_g import v7_5_calibration as c

STANDARD = c.ARTIFACT / "config/benchmark_standard.json"
OPENING_SETS = {"development": "opening_schedule.json", "holdout": "reserve_blind_openings.json"}
MODES = {"N300": ("C-N300", 300), "N1500": ("C-N1500", 1500),
         "C50": ("C@50ms", None), "C200": ("C@200ms", None)}


def freeze_standard(root: Path) -> dict:
    """Create the immutable standard once, after the independent reserve exists."""
    root = Path(root).resolve()
    path = root / STANDARD
    if path.exists():
        raise FileExistsError(f"benchmark standard already frozen: {path}")
    sources = ["src/ai.py", "src/gomoku.py", "src/research/alphazero_g/v5_reference.py",
               "src/research/alphazero_g/v7_4_e3_network.py",
               "src/research/alphazero_g/v7_5_calibration.py",
               "src/research/alphazero_g/v7_5_benchmark.py",
               "third_party/AlphaZero_Gomoku/game.py", "third_party/AlphaZero_Gomoku/mcts_alphaZero.py",
               "third_party/AlphaZero_Gomoku/policy_value_net_pytorch.py"]
    openings = list(OPENING_SETS.values())
    config_dir = root / c.ARTIFACT / "config"
    doc = {"standard_id": "WuziQ-V7.5-C-fixed-node-v1",
           "C_base_commit": c.BASE_E3, "board_size": 9, "n_in_row": 5,
           "candidate_simulations": 400, "c_puct": 5.0, "root_noise": False, "temperature": 0.001,
           "C_max_depth": 69, "C_candidate_radius": 2,
           "node_definition": "recursive _minimax_value calls across iterative deepening; root move generation excluded",
           "node_budgets": {"low": 300, "high": 1500}, "safety_timeout_seconds": 30,
           "timeout_policy": "exclude and retain last completed search layer",
           "time_compatibility_seconds": [0.05, 0.2], "pairs_per_condition": 20,
           "seed_formula": "750501 + opening_index*10000 + (0 if model is black else 1)",
           "statistics": "score=(wins+draws/2)/games; paired opening bootstrap percentile CI",
           "holdout_policy": "independent reserve not used in V7.5; public after delivery, so seal fresh openings before future blind selection",
           "source_sha256": {p: c.sha_file(root / p) for p in sources},
           "opening_sha256": {p: c.sha_file(config_dir / p) for p in openings},
           "reference_python": platform.python_version(), "reference_numpy": np.__version__}
    c.atomic_json(path, doc)
    return doc


def verify_standard(root: Path) -> dict:
    standard = json.loads((root / STANDARD).read_text(encoding="utf-8"))
    for relative, expected in standard["source_sha256"].items():
        if c.sha_file(root / relative) != expected:
            raise ValueError(f"frozen benchmark source differs: {relative}")
    for name, expected in standard["opening_sha256"].items():
        if c.sha_file(root / c.ARTIFACT / "config" / name) != expected:
            raise ValueError(f"frozen opening file differs: {name}")
    return standard


def make_cases(model_id: str, modes: list[str], opening_count: int) -> list[dict]:
    cases = []
    for mode in modes:
        opponent, budget = MODES[mode]
        for index in range(opening_count):
            for color in ("B", "W"):
                seed = c.SEED + index * 10000 + (0 if color == "B" else 1)
                gid = f"{model_id}_{opponent.replace('@', '')}_opening_{index:02d}_{color}"
                if budget is not None:
                    gid = f"{model_id}_N{budget}_opening_{index:02d}_{color}"
                cases.append({"game_id": gid, "mode": mode, "opponent": opponent,
                              "budget": budget, "opening_index": index, "color": color, "seed": seed})
    return cases


def run(root: Path, *, model_path: Path, sha256: str, model_id: str,
        architecture: str, adapter: str | None, training_games: int,
        opening_set: str, modes: list[str], out: Path, max_new_games: int) -> dict:
    root = Path(root).resolve()
    model_path = Path(model_path).resolve()
    out = Path(out).resolve()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", model_id):
        raise ValueError("model id must contain only letters, digits, underscores or hyphens")
    if c.sha_file(model_path) != sha256:
        raise ValueError("model SHA-256 mismatch")
    if opening_set not in OPENING_SETS or any(mode not in MODES for mode in modes):
        raise ValueError("unknown opening set or mode")
    if max_new_games < 0 or len(set(modes)) != len(modes):
        raise ValueError("max-new-games must be nonnegative and modes must be unique")
    verify_standard(root)
    schedule_path = root / c.ARTIFACT / "config" / OPENING_SETS[opening_set]
    schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
    openings = schedule.get("opening_groups", schedule.get("openings"))
    if len(openings) < 20:
        raise ValueError("benchmark requires at least 20 openings")
    openings = openings[:20]
    adapter_sha = None
    if adapter:
        module_name, _ = adapter.split(":", 1)
        module_spec = importlib.util.find_spec(module_name)
        if module_spec is None or module_spec.origin is None or not Path(module_spec.origin).is_file():
            raise ValueError("adapter must have a hashable source file")
        adapter_sha = c.sha_file(module_spec.origin)
    registration = {"model_id": model_id, "model_sha256": sha256, "architecture": architecture,
                    "adapter": adapter, "training_games": training_games, "opening_set": opening_set,
                    "adapter_source_sha256": adapter_sha,
                    "opening_sha256": c.sha_file(schedule_path), "modes": modes,
                    "standard_sha256": c.sha_file(root / STANDARD)}
    out.mkdir(parents=True, exist_ok=True)
    reg_path = out / "registration.json"
    if reg_path.exists() and json.loads(reg_path.read_text(encoding="utf-8")) != registration:
        raise ValueError("output directory belongs to a different frozen benchmark registration")
    if not reg_path.exists():
        c.atomic_json(reg_path, registration)
    spec = {"model_id": model_id, "label": model_id, "path": str(model_path),
            "sha256": sha256, "architecture": architecture, "games": training_games}
    c._MODEL_CACHE.clear()
    if adapter:
        module_name, function_name = adapter.split(":", 1)
        factory = getattr(importlib.import_module(module_name), function_name)
        model = factory(model_path)
        if not callable(getattr(model, "policy_value_fn", None)):
            raise ValueError("adapter must return an object with policy_value_fn(board)")
        c._MODEL_CACHE[model_id] = model
    elif architecture not in {"N1_CNN", "N2_ResNet"}:
        raise ValueError("custom architecture requires an adapter")
    cases = make_cases(model_id, modes, len(openings))
    done = []
    for case in cases:
        path = out / "games" / f"{case['game_id']}.json"
        if path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
            if (record.get("game_id") != case["game_id"] or record.get("seed") != case["seed"] or
                    record.get("candidate_model_sha256") != sha256 or not record.get("valid_for_score") or
                    record.get("candidate_color") != case["color"] or
                    record.get("opening") != openings[case["opening_index"]]["moves"]):
                raise ValueError(f"existing game requires review: {path}")
            cfg = record.get("candidate_config", {})
            if cfg.get("simulations") != 400 or cfg.get("root_noise") is not False or cfg.get("c_puct") != 5.0:
                raise ValueError(f"candidate search configuration mismatch: {path}")
            for move in record.get("moves", []):
                if move.get("algorithm") == "Alpha-Beta":
                    if move.get("max_depth") != 69 or move.get("candidate_radius") != 2:
                        raise ValueError(f"C search configuration mismatch: {path}")
                    if case["budget"] is not None and (move.get("timed_out") or
                            move.get("configured_node_limit") != case["budget"] or
                            move.get("search_nodes", 0) > case["budget"]):
                        raise ValueError(f"invalid fixed-node move: {path}")
            c.replay_game(record)
            done.append(record)
    done_ids = {r["game_id"] for r in done}
    new = 0
    for case in cases:
        if case["game_id"] in done_ids or new >= max_new_games:
            continue
        index = case["opening_index"]
        record = c.play_match(root, spec, case["opponent"], openings[index], index,
                              case["color"], case["seed"], node_budget=case["budget"])
        if record["game_id"] != case["game_id"] or not record["valid_for_score"]:
            raise ValueError("safety timeout or generated game id mismatch; game excluded")
        c.replay_game(record)
        c.atomic_json(out / "games" / f"{case['game_id']}.json", record)
        done.append(record)
        done_ids.add(case["game_id"])
        new += 1
    summaries = []
    for mode in modes:
        opp = MODES[mode][0]
        rows = [r for r in done if r["opponent"] == opp]
        pairs = []
        for index in range(20):
            pair = [r for r in rows if r["opening_index"] == index]
            if len(pair) == 2 and {r["candidate_color"] for r in pair} == {"B", "W"}:
                pairs.append(sum(float(r["points"]) for r in pair) / 2)
        ci = c._bootstrap_ci(pairs, c.SEED) if len(pairs) >= 2 else None
        summaries.append({"mode": mode, "games": len(rows), "opening_pairs": len(pairs),
                          "wins": sum(r["points"] == 1 for r in rows),
                          "draws": sum(r["points"] == .5 for r in rows),
                          "losses": sum(r["points"] == 0 for r in rows),
                          "score_rate": float(np.mean([r["points"] for r in rows])) if rows else None,
                          "paired_ci95": ci})
    progress = {"completed_games": len(done_ids), "planned_games": len(cases),
                "new_games": new, "summaries": summaries}
    c.atomic_json(out / "progress.json", progress)
    return progress


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--model-id", required=True)
    p.add_argument("--architecture", required=True)
    p.add_argument("--adapter", help="optional module:factory; factory(path) returns policy_value_fn adapter")
    p.add_argument("--training-games", type=int, default=0)
    p.add_argument("--opening-set", choices=list(OPENING_SETS), default="development")
    p.add_argument("--modes", nargs="+", choices=list(MODES), default=["N300", "N1500", "C50", "C200"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-new-games", type=int, default=40)
    a = p.parse_args()
    print(json.dumps(run(c.ROOT, model_path=a.model, sha256=a.sha256, model_id=a.model_id,
                         architecture=a.architecture, adapter=a.adapter, training_games=a.training_games,
                         opening_set=a.opening_set, modes=a.modes, out=a.output,
                         max_new_games=a.max_new_games), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
