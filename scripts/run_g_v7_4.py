#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.research.alphazero_g.v7_4_experiment import (
    BASE_SEED, inference_benchmark, load_initial_g30, opening_schedules, read_json_file, train_arm,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["preflight", "freeze-openings", "train"])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--experiment", choices=["E3", "E4"])
    parser.add_argument("--arm")
    parser.add_argument("--architecture", choices=["cnn32_64_128", "resnet64x3"])
    parser.add_argument("--mode", choices=["empty", "random_50"], default="empty")
    parser.add_argument("--initial-zip", type=Path)
    parser.add_argument("--initial-state", type=Path)
    parser.add_argument("--opening-schedule", type=Path)
    parser.add_argument("--target-games", type=int, default=5000)
    parser.add_argument("--milestones", default="1000,2000,3000,4000,5000")
    parser.add_argument("--seed", type=int, default=BASE_SEED)
    args = parser.parse_args()
    root = args.root.resolve()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.action == "preflight":
        print(json.dumps([inference_benchmark("cnn32_64_128"),
                          inference_benchmark("resnet64x3")], indent=2))
        return
    if args.action == "freeze-openings":
        train, evaluation = opening_schedules(root)
        print(json.dumps({"training": {k: v for k, v in train.items() if k != "opening_groups"},
                          "evaluation": {k: v for k, v in evaluation.items() if k != "opening_groups"}}, indent=2))
        return
    if not args.experiment or not args.arm or not args.architecture:
        parser.error("train requires --experiment, --arm, and --architecture")
    config_path = root / ("research/g_v7_4_e3/config/registration.json" if args.experiment == "E3"
                          else "research/g_v7_4_e4/config/registration.json")
    config = json.loads(config_path.read_text())
    base = config["shared_training_parameters"]
    training_config = {
        "buffer_size": int(config.get("shared_training_parameters", {}).get("replay_buffer_capacity", 10000)),
        "batch_size": int(base.get("batch_size", 512)),
        "epochs": int(base.get("epochs_per_game", 5)),
        "learning_rate": float(base.get("learning_rate", 0.002)),
        "kl_target": float(base.get("kl_target", 0.02)),
        "weight_decay": float(base.get("weight_decay", 0.0001)),
        "simulations": 400,
        "c_puct": 5.0,
        "augmentation": "D4 x8",
        "seed": args.seed,
        "architecture": args.architecture,
        "opening_mode": args.mode,
        "experiment": args.experiment,
    }
    initial_state = args.initial_state
    expected_sha = None
    if args.experiment == "E4" and not initial_state:
        if not args.initial_zip:
            parser.error("E4 requires --initial-state or --initial-zip")
        initial_state = root / "research/g_v7_4_e4/input/G30000_training_state.pt"
        expected_sha = load_initial_g30(args.initial_zip.resolve(), initial_state)
    opening = None
    if args.mode == "random_50":
        schedule_path = args.opening_schedule or root / "research/g_v7_4_e4/config/training_openings.json"
        opening = read_json_file(schedule_path)
    milestones = [int(x) for x in args.milestones.split(",") if x]
    result = train_arm(root, experiment=args.experiment, arm=args.arm,
        architecture=args.architecture, target_games=args.target_games, milestones=milestones,
        seed=args.seed, training_config=training_config, opening_schedule=opening,
        opening_mode=args.mode, initial_state_path=initial_state,
        expected_initial_sha256=expected_sha)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
