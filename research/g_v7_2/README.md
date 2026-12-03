# WuziQ V7.2 sensitivity experiment

This directory contains the isolated V7.2 registration, model manifest,
opening schedules, evaluation matches, summaries, charts, and Chinese report.
The frozen G30000 training state is restored from the read-only V6.9 Drive
archive and verified against the SHA-256 in `config/registration.json`.

R2 and R3 resume the complete G30000 `training_state.pt` independently. Their
only registered training change is the augmented replay-row capacity. Full
Adam/replay/RNG checkpoints and milestone states are stored in the independent
Drive folder linked from `REPORT.md`; they are intentionally not committed as
large Git blobs. Model-only `.pt` checkpoints and all official evaluation
records are committed here.

Run `python scripts/run_g_v7_2.py --help` for preparation, training, match,
audit, report, and recovery commands. Drive upload/download/hash/empty-folder
restore checks are recorded in `results/drive_backup_status.json`.
