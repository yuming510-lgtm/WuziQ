#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
import sys
import numpy as np
import torch
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.research.alphazero_g.v7_4_experiment import V74PolicyValue
from src.research.alphazero_g.v5_training import _run_game


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.cwd())
    ap.add_argument("--g30-state", required=True, type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    reports = []
    for arm, architecture in (("N1", "cnn32_64_128"), ("N2", "resnet64x3"), ("G30", "cnn32_64_128")):
        seed = 590502
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        model = V74PolicyValue(architecture, seed=seed)
        if arm == "G30":
            state = torch.load(args.g30_state, map_location="cpu", weights_only=False)
            model.load_policy_param(state["model_state"]); model.optimizer.load_state_dict(state["optimizer_state"])
            random.setstate(state["python_rng_state"]); np.random.set_state(state["numpy_rng_state"])
            torch.set_rng_state(state["torch_rng_state"])
        started_cpu, started_wall = time.process_time(), time.perf_counter()
        record, states, probs, values = _run_game(size=9, n_in_row=5, simulations=400,
            model=model, game_id=f"preflight-{arm}", seed=seed)
        game_cpu, game_wall = time.process_time() - started_cpu, time.perf_counter() - started_wall
        batch_idx = np.random.default_rng(seed + 7).choice(len(states), size=512, replace=len(states) < 512)
        batch_states = states[batch_idx]
        batch_probs = probs[batch_idx]
        batch_values = values[batch_idx]
        train_started = time.process_time()
        train_metrics = []
        for _ in range(5): train_metrics.append(model.train_step(batch_states, batch_probs, batch_values, 0.002))
        update_cpu = time.process_time() - train_started
        reports.append({"arm": arm, "architecture": architecture,
            "game_id": record["game_id"], "termination": record["termination"],
            "moves": record["move_count"], "states": record["training_state_count"],
            "game_cpu_seconds": game_cpu, "game_wall_seconds": game_wall,
            "game_cpu_seconds_per_move": game_cpu / max(1, record["move_count"]),
            "five_update_epoch_cpu_seconds": update_cpu, "process_rss_mb": psutil.Process().memory_info().rss / 1024**2,
            "peak_rss_mb": resource_peak_mb()})
    print(json.dumps({"cpu_affinity_count": len(os.sched_getaffinity(0)),
                      "reports": reports}, indent=2))


def resource_peak_mb() -> float:
    import resource
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(value / (1024 if os.name != "darwin" else 1024 * 1024))


if __name__ == "__main__":
    main()
