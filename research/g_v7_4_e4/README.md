# V7.4 E4 — opening diversity sensitivity

This branch freezes the E4 comparison before training. O1 uses only empty-board openings. O2 uses exactly 50% empty-board games and 50% fixed-seed, legal six-ply openings with three stones per color. The 2,500 random openings are D4-deduplicated and split across center, edge, and dispersed patterns. Terminal prefixes and any opening with an immediate winning move for either color are rejected.

Both arms independently resume the verified Codex G30000 full state (`e9a44473…c118d`), keep the original CNN and all V6.9 optimization settings, and add 5,000 serial self-play games. The preset opening stones are not training samples and supply no policy labels. The same held-out 20-opening evaluation pool is used for all models.

Training states are checkpointed every 250 games or three CPU hours and at G31K–G35K milestones. A full state includes model weights, Adam state, replay buffer, RNG states, counters, and cumulative CPU time.
