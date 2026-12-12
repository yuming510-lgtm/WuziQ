# V7.5 统一评测与 C 固定节点基准

本目录保存五个冻结 AlphaZero 检查点、开局与搜索配置、校准局面、逐局棋谱、统计图表和中文报告。本实验不训练、不改权重。

## 重现流程

在仓库根目录、分支 `research/alphazero-g-v7-5-evaluation-calibration` 执行：

```bash
python -m src.research.alphazero_g.v7_5_calibration init
python -m src.research.alphazero_g.v7_5_calibration preflight
python -m src.research.alphazero_g.v7_5_calibration register-positions
python -m src.research.alphazero_g.v7_5_calibration calibrate --max-new-positions 200
python -m src.research.alphazero_g.v7_5_calibration select-node-budgets
python -m src.research.alphazero_g.v7_5_calibration run --phase time --max-new-games 40
python -m src.research.alphazero_g.v7_5_calibration run --phase fixed --max-new-games 40
python -m src.research.alphazero_g.v7_5_calibration audit --phase time
python -m src.research.alphazero_g.v7_5_calibration audit --phase fixed
python -m src.research.alphazero_g.v7_5_calibration summarize --phase time
python -m src.research.alphazero_g.v7_5_calibration summarize --phase fixed
python -m src.research.alphazero_g.v7_5_analysis
python -m src.research.alphazero_g.v7_5_calibration report
```

每次 `run` 最多补足40局；重复执行前会校验已有局面、模型、参数、开局及唯一 ID，再跳过有效棋谱。固定节点预算由200个历史非终局局面按 `config/t3_protocol.json` 的冻结规则选出，T4开局表在首次建表后固定保存。

## 后续模型的统一评测

`config/benchmark_standard.json` 固定本轮 C 引擎、规则、网络搜索实现和开局表的 SHA-256；后续运行时会先重新核对。N300/N1500 是长期固定节点指标，C50/C200 是历史兼容指标。下例评测一个已冻结权重；路径及哈希应替换为待测模型的真实值：

```bash
python -m src.research.alphazero_g.v7_5_benchmark \
  --model research/g_v7_5_calibration/models/M2_original_CNN_G30000.pt \
  --sha256 fe8bfbac45ba1dcce090c48aedcbf7b1cac457ad3c21621192ad6f2dabc2cb2c \
  --model-id example --architecture N1_CNN --training-games 30000 \
  --opening-set development --modes N300 N1500 C50 C200 \
  --output /tmp/wuziq-benchmark-example --max-new-games 40
```

重复运行续测；默认开局为本轮开发开局。`--opening-set holdout` 使用另一份尚未参加本轮比赛的开局表，必须在模型冻结后使用。开放后不能再将同一组公开开局当成保密盲测。对新结构可指定 `--adapter module:factory`：工厂接收权重路径，返回提供 `policy_value_fn(board)` 的对象；工具会记录适配器源码哈希。适配器需严格沿用相同棋盘编码、合法落点及策略价值定义，不得改变搜索和规则。

## 恢复入口

从独立 Drive 目录下载最新有效快照并核对 `recovery/drive_backup_manifest.json` 中的 SHA-256。在空目录解压后，逐一核验包内 `research/g_v7_5_calibration/recovery_snapshot_manifest.json` 的文件哈希；然后在 V7.4 E3 基线 `839391773f1fd50ec317a2c6cf1749854262903c` 的干净检出中恢复包内源码与 `research/g_v7_5_calibration`。如果工作区已有更新的有效对局，先保留并回放核验它们，不要用旧快照覆盖。随后重复上述 `run`、`audit` 命令即可续跑。快照不替代完整仓库，因此需要先检出该基线或最终 V7.5 分支。

## 固定节点口径

每次递归进入 `_minimax_value` 计一个节点；根候选点生成不计入节点预算，并在搜索统计中单独记录候选数。不同迭代加深层之间的访问累计计入当步总预算。固定节点模式继续使用原 Alpha-Beta、排序、评价函数、候选半径2及最大深度69。达到节点预算后只返回最后完整完成的迭代层。30秒安全超时的固定节点样本标为无效，不进入成绩统计。

C50/C200兼容赛仍按墙钟时间截止并返回最后完整搜索层；固定节点赛和计时赛是两个独立指标，不宣称预算等价。

## 文件说明

- `config/`：模型身份、V7.1开局、逐局赛程及T3抽样协议。
- `models/`：M1–M5只读模型副本；SHA-256见 `config/model_manifest.json`。
- `results/games/`：每局完整 JSON 棋谱和逐步节点、深度、耗时记录。
- `results/calibration/`：200局面六模式校准结果与固定节点选择。
- `results/*_summaries.json`：胜平负、配对 bootstrap 95%区间、黑白成绩及搜索成本。
- `charts/` 与 `REPORT.md`：最终图表和完整中文结论。
- `recovery/drive_backup_manifest.json`：Google Drive 已验证快照索引。

初始的两来源校准试跑保存在 `results/calibration/pilot_two_source/`，仅用于流程验证；正式 T3 使用 V7.1、V7.2 E1、V7.4 三来源局面。
