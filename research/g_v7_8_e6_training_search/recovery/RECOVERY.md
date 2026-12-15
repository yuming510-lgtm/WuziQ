# E6 recovery

Q1 and Q2 both start from the complete G30K state (30,000 games, 522,270 states, 29,999 updates, Adam, 10,000 augmented replay rows, LR multiplier, and Python/NumPy/PyTorch RNG). Their independently repackaged states differ only in the arm identifier and have SHA-256 values recorded in `config/registration.json` and the snapshot manifests. The two initial Drive packages were downloaded and restored in empty directories before training.

Run one arm at a time. Each call is capped just under two CPU hours and stops only after an atomic complete-game checkpoint. Snapshot and upload after each call or earlier 250-game boundary:

```bash
PYTHONPATH=.:third_party python -m src.research.alphazero_g.v7_8_e6_training_search run Q1 --max-cpu-seconds 6900
PYTHONPATH=.:third_party python -m src.research.alphazero_g.v7_8_e6_training_search snapshot Q1
```

Q2 remains budget-contingent. Do not start it until measured remaining budget covers the complete 1,000-game arm, its tactical and fixed-node evaluations, and E9. The full training state includes the optimizer, replay buffer, RNG, and all cumulative counters. A current recovery archive is checked with:

```bash
PYTHONPATH=.:third_party python -m src.research.alphazero_g.v7_8_e6_training_search verify Q1
```

Drive E6 recovery folder: `https://drive.google.com/drive/folders/1qc6VOyPAo0GqfKJtMMSl4eyECmmuy1ZX`.
