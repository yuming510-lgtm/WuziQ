# WuziQ V7.3：串行与并行训练棋力对照

本分支从 V7.1 评测基线 `aa6ce6725beb98fb917ccf406db87a67599e69dd` 建立。本轮没有训练或修改模型权重。

## 文件

- [中文报告](REPORT.md)
- [综合成长曲线数据](results/composite_growth.json)
- [18 模型冠军榜](results/leaderboard_18.csv)
- [串行与 P6 直接对弈](results/direct_matches.csv)
- [完整恢复包](V7_3_FULL_RECOVERY.zip)：包含 12 个模型、1,200 份逐局 JSON 棋谱、审计与训练效率数据、全部图表、开局计划、模型清单、报告和运行源码。包内清单记录 1,266 个文件的 SHA-256，可按清单恢复和校验。
- [四张对手成长图与综合图](charts/)

运行入口：[`run_g_v7_3.py`](../../scripts/run_g_v7_3.py)；核心实现：[`v7_3_serial_vs_parallel.py`](../../src/research/alphazero_g/v7_3_serial_vs_parallel.py)。

## Drive 恢复

[打开 V7.3 恢复目录](https://drive.google.com/drive/folders/1-Dqn8xFXnvf6synfb2cFczVVhAGxy1y8)

Drive 最终全量快照：<https://drive.google.com/file/d/1AyOSdLnOcmjymaZcVvQ5M5Z6PJExhBBQ/view>  
SHA-256：`bfe5ca4186f41e23b02fed0f8e5117f7f9e7abfbfdfb1cd74dda379c3828c3d2`

本 GitHub 压缩包 SHA-256：`5d8cbd626d281d77bbf45b4c215df82a86bb7e587e7df9652267ec5c51e69f5d`。
