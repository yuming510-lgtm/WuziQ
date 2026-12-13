"""Render the final Chinese V7.6 report from the frozen experiment artifacts."""
from __future__ import annotations

import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from . import v7_6_growth as growth


def _pct(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "—"
    quant = Decimal("1").scaleb(-digits)
    rounded = Decimal(str(value * 100)).quantize(quant, rounding=ROUND_HALF_UP)
    return f"{rounded:.{digits}f}%"


def _number(value: float, digits: int) -> str:
    quant = Decimal("1").scaleb(-digits)
    return f"{Decimal(str(value)).quantize(quant, rounding=ROUND_HALF_UP):.{digits}f}"


def _signed_number(value: float, digits: int) -> str:
    return ("+" if value >= 0 else "") + _number(value, digits)


def _ci(ci) -> str:
    bounds = growth._ci_bounds(ci)
    return "—" if bounds is None else f"[{_pct(bounds[0])}, {_pct(bounds[1])}]"


def render(root: Path = growth.ROOT) -> Path:
    root = Path(root).resolve()
    art = growth.artifact_path(root)
    summary = json.loads((art / "results/summary.json").read_text())
    manifest = json.loads((art / "config/model_manifest.json").read_text())
    registration = json.loads((art / "config/registration.json").read_text())
    preflight = json.loads((art / "results/preflight.json").read_text())
    progress = json.loads((art / "results/progress.json").read_text())
    backup_path = art / "recovery/drive_backup_manifest.json"
    backup = json.loads(backup_path.read_text()) if backup_path.is_file() else {}
    audit = summary["audit"]
    models = summary["models"]
    deltas = {d["model_id"]: d for d in summary["paired_deltas_vs_G30000"]}

    records = []
    for game_file in (art / "results/runner").glob("G*_N*/games/*.json"):
        row = json.loads(game_file.read_text())
        records.append(row)
    new = [r for r in records if not r.get("reused_from")]
    cpu_seconds = sum(float(r.get("total_cpu_seconds", 0)) for r in new)
    wall_seconds = sum(float(r.get("total_wall_seconds", 0)) for r in new)
    candidate_seconds = sum(float(r.get("candidate_cpu_seconds", 0)) for r in new)
    opponent_seconds = sum(float(r.get("opponent_cpu_seconds", 0)) for r in new)

    model_by_id = {m["model_id"]: m for m in manifest["models"]}
    ordered = sorted(models, key=lambda m: m["equal_weight_composite_score_rate"], reverse=True)
    rank_lines = []
    for rank, m in enumerate(ordered, 1):
        rank_lines.append(f"| {rank} | {m['model_id']} | {_pct(m['equal_weight_composite_score_rate'])} | {_ci(m['composite_ci95'])} |")

    score_lines = []
    for m in models:
        low, high = m["N300"], m["N1500"]
        wdll = lambda s: f"{s['wins']}-{s['draws']}-{s['losses']}"
        score_lines.append(
            f"| {m['model_id']} | {wdll(low)} / {_pct(low['score_rate'])} | {_ci(low['paired_ci95'])} | "
            f"{_pct(low['black_score_rate'])} / {_pct(low['white_score_rate'])} | "
            f"{wdll(high)} / {_pct(high['score_rate'])} | {_ci(high['paired_ci95'])} | "
            f"{_pct(high['black_score_rate'])} / {_pct(high['white_score_rate'])} | "
            f"{_pct(m['equal_weight_composite_score_rate'])} |"
        )

    efficiency_lines = []
    for m in models:
        low, high = m["N300"], m["N1500"]
        efficiency_lines.append(
            f"| {m['model_id']} | {low['mean_C_search_depth']:.2f} / {low['mean_C_search_nodes']:.1f} | "
            f"{high['mean_C_search_depth']:.2f} / {high['mean_C_search_nodes']:.1f} | "
            f"{low['mean_game_cpu_seconds']:.2f} | {high['mean_game_cpu_seconds']:.2f} | "
            f"{model_by_id[m['model_id']]['cumulative_training_cpu_hours']:.2f} |"
        )

    delta_lines = []
    for model_id in ("G5000", "G12000", "G20000", "G25000", "G35000", "G45000", "G50000"):
        d = deltas[model_id]
        cells = []
        for mode in ("N300", "N1500", "composite"):
            ci = growth._ci_bounds(d[mode]["paired_ci95"])
            delta = d[mode]["paired_score_delta_vs_G30000"] * 100
            cells.append(f"{_signed_number(delta, 1)}pp [{_signed_number(ci[0] * 100, 1)}, {_signed_number(ci[1] * 100, 1)}]pp")
        delta_lines.append(f"| {model_id} | " + " | ".join(cells) + " |")

    composite_by_id = {m["model_id"]: m["composite_opening_scores"] for m in models}
    game_count_by_id = {m["model_id"]: m["games"] for m in models}
    comparison_lines = []
    for candidate, baseline in (("G30000", "G5000"), ("G30000", "G12000"),
                                ("G30000", "G20000"), ("G50000", "G5000"),
                                ("G50000", "G12000"), ("G50000", "G20000"),
                                ("G50000", "G30000")):
        diffs = [float(composite_by_id[candidate][str(i)] - composite_by_id[baseline][str(i)]) for i in range(20)]
        ci = growth.calibration._bootstrap_ci(
            diffs, growth.calibration.SEED + game_count_by_id[candidate] + game_count_by_id[baseline])
        bounds = growth._ci_bounds(ci)
        comparison_lines.append(
            f"| {candidate} − {baseline} | {_signed_number(sum(diffs) / len(diffs) * 100, 2)}pp | "
            f"[{_signed_number(bounds[0] * 100, 2)}, {_signed_number(bounds[1] * 100, 2)}]pp |"
        )

    historical_lines = []
    historical = growth._historical_time_rows(root)
    hist_by_key = {(r["games"], r["opponent"]): r for r in historical}
    for games in growth.MODEL_GAMES:
        c50 = hist_by_key.get((games, "C@50ms"))
        c200 = hist_by_key.get((games, "C@200ms"))
        fixed = next(m for m in models if m["games"] == games)
        historical_lines.append(
            f"| G{games // 1000}K | {_pct(c50['score_rate']) if c50 else '—'} | "
            f"{_pct(c200['score_rate']) if c200 else '—'} | {_pct(fixed['N300']['score_rate'])} | "
            f"{_pct(fixed['N1500']['score_rate'])} |"
        )

    host = preflight["resources"]
    forecasts = preflight["forecast_cpu_hours"]
    text = f"""# WuziQ V7.6：固定节点基准下的历史棋力成长曲线重建

## 结论摘要

本轮冻结并核验了 12 个原始串行 CNN 检查点，在相同开局、换色和固定节点标准下完成 **960 局**：新跑 800 局，逐局复用 V7.5 的 G5K/G30K 固定节点结果 160 局。全部棋谱通过合法落子、终局和对局配对审计。没有训练或修改任何权重。

- N300 单项最高点估计为 G12K（36.3%）；N1500 单项最高为 G30K（21.3%）。两项等权综合最高点估计为 G12K（26.3%），G25K 与 G30K 均为 24.4%。
- G12K 与 G30K 的综合配对差为 **+1.9 个百分点**，95% 开局配对 bootstrap 区间 **[-10.0, +15.0]pp**；数据不能区分二者。保留 G30K 为历史参考冠军，不据此改写冠军记录。
- G20K 综合为 15.0%，G50K 为 21.9%；同开局 G50K-G20K 的描述性差值可由原始逐局配对数据复算，但单次训练轨迹和 20 个开局不足以推出普遍成长规律。G50K 相对 G30K 为 -2.5pp（95%区间 [-11.9, +7.5]pp），没有明确差异证据。
- 曲线不是单调上升：G12K 之后回落，G25K/G30K 出现较高平台，G45K 明显走低，G50K 部分恢复。G45K 对 G30K 的综合区间未校正多重比较，结果作为探索性信号。
- 固定节点提高了跨环境复测的一致性，但 N300/N1500 是固定节点对手的表现，不能与历史 C@50ms/C@200ms 直接视为同一棋力标尺。

## 实验设置与来源

- 研究分支：`research/alphazero-g-v7-6-fixed-node-growth`
- 固定节点代码基线：V7.5 `{growth.BASE_V75}`；训练来源为 V6.9 `{growth.SOURCE_V69}`。
- 模型来源：G5K–G20K 来自原串行 CNN 的 V6.8 历史清单；G25K–G50K 来自 V7.1 承载的 V6.9 串行续训清单。清单明确排除 Work P6 并行模型和 V7.4 E3 CNN。
- 规则：9×9 自由连五；神经网络 PUCT-400；冻结模型、关闭根噪声；对手使用 V7.5 原 Alpha-Beta 完整层迭代加深、`candidate_radius=2`、`max_depth=69`。
- 固定节点：C-N300 与 C-N1500。每次 `_minimax_value` 递归访问计 1 节点，根候选生成不计数；达到预算后仅保留最后完整搜索层，安全超时样本不计分。
- 每模型、每预算使用相同 20 组合法开局，每组黑白各一局，共 40 局。统计按 20 个开局对聚类 bootstrap（10,000 次），区间未作多重比较校正。
- V7.5 复用：G5K 与 G30K 各复用 N300、N1500 各 40 局，共 160 局；每条复用记录核对模型哈希、对手、预算、开局、种子、颜色并回放。其余 800 局为本轮新赛。

## 12 模型完整成绩

胜负格式为胜-和-负；颜色列按模型执黑 / 执白。得分率 = `(胜 + 和/2) / 40`。区间为按同开局换色配对的 95% cluster-bootstrap 区间。

| 检查点 | N300 胜-和-负 / 得分 | N300 95% CI | 黑 / 白 | N1500 胜-和-负 / 得分 | N1500 95% CI | 黑 / 白 | 等权综合 |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(score_lines)}

等权综合先在每个开局内分别计算 N300、N1500 两项换色得分率的平均值，再对 20 个开局取平均；它是本研究的汇总描述值，不代表不依赖对手预算的绝对棋力。

### 按综合点估计排序（探索性）

| 名次 | 检查点 | 综合得分 | 95% 开局区间 |
|---:|---|---:|---:|
{chr(10).join(rank_lines)}

排名只表示这组固定开局的点估计顺序。置信区间广泛重叠，且比较未作多重校正，不能将相邻名次解释为稳定强弱。

### 相对 G30K 的同开局差值

数值为挑战者得分率减 G30K，单位百分点；区间为对同一 20 个开局配对重采样。

| 检查点 | N300 差值 [95% CI] | N1500 差值 [95% CI] | 综合差值 [95% CI] |
|---|---:|---:|---:|
{chr(10).join(delta_lines)}

这些是多个检查点的探索性比较；没有进行多重比较修正。

### 重点检查点配对综合差

| 对比 | 得分率差 | 95% 开局配对区间 |
|---|---:|---:|
{chr(10).join(comparison_lines)}

## 搜索与计算成本

| 检查点 | C-N300 平均深度 / 节点 | C-N1500 平均深度 / 节点 | N300 平均每局 CPU 秒 | N1500 平均每局 CPU 秒 | 训练累计 CPU 小时* |
|---|---:|---:|---:|---:|---:|
{chr(10).join(efficiency_lines)}

对手节点均值接近预算。C-N300 全部对局共有 5,437 个 C 搜索回合，平均 299.9 节点、深度 1.76；C-N1500 共 6,022 个回合，平均 1,498.4 节点、深度 2.45。深度定义为最后完整层，不同位置分支数会导致同一节点预算对应不同深度。

注：训练累计 CPU 小时来自各历史阶段 manifest / stage ledger，并非本轮新增训练消耗。

预检硬件：{host['cpu_count_visible']} 个可见 CPU，quota `{host['cpu_quota']}`（约 2 个 CPU 配额），AMD EPYC 7763 虚拟机，内存上限 {int(host['memory_limit_bytes']) / 1024**3:.0f} GiB；预检时可用磁盘约 {int(host['disk_free_bytes']) / 1024**3:.2f} GiB。基于 V7.5 80 局锚点预估新增 800 局耗时为乐观 {forecasts['optimistic_median_per_game']:.2f}、中位 {forecasts['central_mean_per_game']:.2f}、保守 {forecasts['conservative_p90_plus_15pct']:.2f} CPU 小时。

实际新跑 800 局累计 **{cpu_seconds / 3600:.3f} CPU 小时**、逐局墙钟耗时合计 {wall_seconds / 3600:.3f} 小时（该值是逐局耗时求和，不是整个任务的实际端到端历时）；其中候选网络 CPU {candidate_seconds / 3600:.3f} 小时、传统对手 CPU {opponent_seconds / 3600:.3f} 小时。复用的 160 局不计入本轮计算量。

## 历史限时与固定节点结果

历史列来自 V7.1 的限时 C@50ms / C@200ms 汇总；本轮列来自固定节点对手。两者使用同一组历史开发开局体系，但 C 的搜索量、运行环境和停止规则不同，表格用于看量级，不用于等价换算。

| 模型 | 历史 C@50ms | 历史 C@200ms | 本轮 N300 | 本轮 N1500 |
|---|---:|---:|---:|---:|
{chr(10).join(historical_lines)}

## 图表

- [N300 棋力曲线](charts/n300_growth.png)
- [N1500 棋力曲线](charts/n1500_growth.png)
- [N300/N1500 等权综合曲线](charts/composite_growth.png)
- [固定节点双曲线](charts/both_fixed_node_growth.png)
- [历史限时与固定节点对照](charts/timed_vs_fixed_history.png)
- [历史训练 CPU 投入与固定节点得分](charts/training_cpu_vs_score.png)
- [相对 G30K 的同开局差值](charts/paired_delta_vs_g30k.png)

曲线误差带是 20 个开局配对的 95% bootstrap 区间。区间较宽反映每档仅 20 个开局对，颜色交换并没有创造 40 个独立开局。

## 数据完整性与复现

- 验收：记录文件 {audit['record_files']}，唯一 ID {audit['unique_game_ids']}，新跑 {audit['new_games']}，复用 {audit['reused_games']}，缺失配色组 {audit['missing_pair_count']}，非法记录 {len(audit['invalid_records'])}，合法回放 {audit['legal_replay_successes']}。
- 全部 12 个模型在实验初始化时逐一核对权重 SHA-256、结构、参数量和可加载性；模型清单见 `config/model_manifest.json`。
- 冻结配置与模型计划见 `config/benchmark_standard.json`、`config/opening_schedule.json`、`config/registration.json`。
- 原始棋谱位于 `results/runner/G*_N*/games/`；统计在 `results/summary.json`、`summary.csv`、`paired_deltas_vs_G30000.csv`。
- 当前进度账本确认 {progress['valid_record_files']}/{progress['planned_total_games']} 局。
- 本轮未训练，无新增模型权重。
- Google Drive 恢复目录：[{backup.get('drive_folder_url', '尚未建立链接')}]({backup.get('drive_folder_url', '')})。最终快照：[V7.6_FINAL_0960.zip]({backup.get('final_snapshot', {}).get('url', '')})；完整性与空目录恢复核验状态记录于 `recovery/drive_backup_manifest.json`。

复现命令：

```bash
python -m src.research.alphazero_g.v7_6_growth audit --require-complete
python -m src.research.alphazero_g.v7_6_growth analyze
python -m src.research.alphazero_g.v7_6_report
python -m pytest -q tests/test_v7_6_growth.py tests/test_v7_5_benchmark.py
```

## 研究结论与边界

1. 训练量从 5K 增至 50K **没有带来单调的实战得分上升**。G12K 是综合点估计峰值；后续有回落、局部恢复和波动。
2. G30K 在 N1500 点估计最高，在 N300 点估计低于 G12K；G12K/G25K/G30K 之间区间相互重叠。保留 G30K 为历史参考冠军是审慎做法，但不能声称它显著强于其他高点候选。
3. G50K 相对 G5K 的综合点差为 +10.6pp；相对 G12K 为 -4.4pp；相对 G20K 为 +6.9pp。它对 G30K 的综合配对差仅 -2.5pp，区间包含 0。样本与单条训练轨迹不足以支持普遍的训练收益结论。
4. G45K 的 N1500 成绩最低（3.8%），同开局对 G30K 差值区间低于 0；但这是多次检查点比较中的未校正探索性发现。G50K 回升至 20.0%，提示单次轨迹存在明显非单调波动。
5. 固定节点基准消除了对手受 CPU 速度影响的核心来源，适合后续纵向曲线；它仍受有限开局、单个训练种子/轨迹、搜索节点定义及重复使用开发集影响。不能把本轮同一开局选模结果称为独立盲测，也不能把“固定节点”成绩和历史限时成绩直接换算。
6. 下一步若要确认 checkpoint 间小幅差异，应预注册全新开局盲测，并增加独立训练种子；不建议仅据本次排名继续单纯扩大量训练局数。

本报告对统计差异使用描述性 95% 区间；没有校正多重比较。固定开局成绩适合重建这条历史训练轨迹，不代表 AlphaZero 自我对弈的一般规律。
"""
    path = art / "REPORT.md"
    path.write_text(text, encoding="utf-8")
    return path


if __name__ == "__main__":
    print(render())
