# V7.7 E0 恢复说明

本实验没有训练，模型权重被冻结。要恢复诊断结果或继续生成报告，先检出 `research/alphazero-g-v7-7-e0-bottleneck-diagnosis` 分支，并验证 `snapshot_0500_manifest.json` 中列出的文件 SHA-256。

```bash
unzip V7.7_E0_final_recovery.zip -d /tmp/wuziq-v77e0-restore
cd /tmp/wuziq-v77e0-restore
PYTHONPATH=. python -m src.research.alphazero_g.v7_7_e0_validate
PYTHONPATH=. python -m src.research.alphazero_g.v7_7_e0_report
```

模型检查点保持在原始相对路径：`research/g_v6_8/models/G5000.pt`、`G12000.pt`、`research/g_v7_1/models/G30000.pt`、`G50000.pt`。逐局输入日志位于仓库历史研究数据目录；诊断用的完整派生数据、G30K 110 局完整棋谱、1,000 局 sidecar 抽样审计、注册信息、结果及图表均包含在归档内。归档还包含诊断脚本、报告脚本、完整性校验器、针对性测试、参考网络封装和本次审计涉及的上游文件。

`completed` 表示诊断步骤均已完成；`training=false` 和 `weight_changes=false` 是有意设置，本轮没有训练。

重建并验证最终归档：

```bash
PYTHONPATH=. python -m src.research.alphazero_g.v7_7_e0_validate
python research/g_v7_7_e0_bottleneck_diagnosis/recovery/build_final_snapshot.py
```

V7.7 Drive 目录 `WuziQ_V7.7_E0_Bottleneck_Diagnosis_Recovery` 下的滚动快照保留为历史恢复点；最终包另行上传，旧快照不会被本流程删除。
