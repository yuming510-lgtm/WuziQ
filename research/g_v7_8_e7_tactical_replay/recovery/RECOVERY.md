# E7 recovery

The source state is the frozen V6.9 G30K full training state. Validate its SHA-256 against `config/registration.json` before use. S0 and S1 each resume from a byte-equivalent model/Adam/replay/RNG payload; only the sampler differs. After every complete self-play game, `training_state.pt` is atomically replaced. The checkpoint stores the game, environment-state and update counters, Adam, replay rows, LR multiplier, and Python/NumPy/PyTorch RNG. A new process resumes with:

```bash
PYTHONPATH=.:third_party python -m src.research.alphazero_g.v7_8_e7_tactical_replay run S0
PYTHONPATH=.:third_party python -m src.research.alphazero_g.v7_8_e7_tactical_replay run S1
```

The CLI must be invoked serially. `training_state_games_<N>.pt` files are full-state milestones, not weights-only snapshots. Raw game JSON/NPZ pairs are uniquely keyed by arm and cumulative game count; do not count an incomplete game. The G30K source checkpoint is read-only.
