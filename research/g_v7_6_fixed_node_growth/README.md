# WuziQ V7.6：固定节点历史棋力成长曲线

本轮只评测，不训练、不改权重。十二个原始串行 CNN 检查点沿用 V6.8/V7.1 中已提交的原文件，以 SHA-256、训练局数、网络结构及来源清单验收。G5K/G30K 的 160 局固定节点结果从 V7.5 逐局复用，其余 800 局按 V7.5 冻结协议新跑。

## 冻结条件

- 标准：`config/benchmark_standard.json`，必须逐字等于 V7.5 的冻结标准。
- 开局：`config/opening_schedule.json`，为 V7.5/V7.1 同一 20 组开局文件。
- 对手：N300 与 N1500，每次 `_minimax_value` 递归调用计一个搜索节点；根候选生成不计数。
- C 引擎：Alpha-Beta，`max_depth=69`、`candidate_radius=2`，迭代加深只返回完整层；安全超时局不计分。
- G 网络：9×9 连五、原始串行 N1_CNN、PUCT-400、`c_puct=5`、无根探索噪声。
- 每模型每条件 20 组换色，共 40 局。

## 复现

```bash
python -m src.research.alphazero_g.v7_6_growth init
python -m src.research.alphazero_g.v7_6_growth preflight
python -m src.research.alphazero_g.v7_6_growth import-reused
python -m src.research.alphazero_g.v7_6_growth run --model G10000 --mode N300 --max-new-games 40
python -m src.research.alphazero_g.v7_6_growth run --model G10000 --mode N1500 --max-new-games 40
```

按 `G8000, G10000, G12000, G16000, G20000, G25000, G35000, G40000, G45000, G50000` 逐模型运行 N300/N1500。每个 `run` 批次最多新建 40 局、每局原子落盘；重复执行会验证并跳过有效记录。G5000/G30000 不重跑。

```bash
python -m src.research.alphazero_g.v7_6_growth audit --require-complete
python -m src.research.alphazero_g.v7_6_growth analyze
python -m src.research.alphazero_g.v7_6_report
```

完整逐局数据在 `results/runner/G*_N*/games/`，并有复用来源 ledger、阶段进度、合法回放审计、W/D/L 和配对置信区间表。脚本 `src/research/alphazero_g/v7_6_growth.py` 生成五张曲线图与报告数据。

## 恢复

Drive 快照按每 40 局或 2 CPU 小时保存，包含配置、源代码、12 个冻结权重、图表/报告（最终快照）、已完成比赛、来源 ledger 和逐文件 SHA-256 清单。新快照上传后需回读、SHA-256 匹配、在空目录解压并通过恢复审计后，才可清理较早的滚动快照。所有模型还可由基线提交 `7f99647e6bb789c905a07aedece282ff92dff409` 的原路径恢复。

统计以 20 个开局组为 cluster，按开局同时重采样两种颜色；多模型/对手比较未做多重比较校正，结论只用于本次原始串行训练轨迹。
