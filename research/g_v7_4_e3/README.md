# V7.4 E3 — network architecture sensitivity

This branch freezes the E3 comparison before training. N1 is the original 32/64/128 CNN; N2 is a 64-channel, three-residual-block network. Both retain the four-plane board encoding and the same policy/value head widths and objectives. Both start from random initialization and use the registered serial 400-playout self-play pipeline for 5,000 games.

The only intended experimental variable is the shared trunk architecture. No teacher games, distillation, tactical rewards, opening changes, replay-capacity changes, or asynchronous self-play are used. The shared held-out 20-opening schedule and V7.1 opponent definitions are registered in `config/`.

Training states are checkpointed every 250 games or three CPU hours and at 1K milestones. A full state includes model weights, Adam state, replay buffer, RNG states, counters, and cumulative CPU time. Per-game records and state arrays are retained for audit.
