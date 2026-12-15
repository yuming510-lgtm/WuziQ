"""Build reproducible V7.8 experiment reports and figures from raw records."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .v7_8_common import ROOT


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def build_e7_report() -> Path:
    art = ROOT / "research/g_v7_8_e7_tactical_replay"
    tactical = _read(art / "results/tactical/summary.json")
    matches = _read(art / "results/matches/official_torch1/summary.json")
    progress = _read(art / "results/training_progress.json")
    outdir = art / "reports/figures"
    outdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "Noto Sans CJK SC", "axes.unicode_minus": False})

    # Attack/defense: compare exact tactical actions at network and PUCT levels.
    labels = ["G30K", "S0-G31K", "S1-G31K"]
    ids = ["G30K", "S0-G31000", "S1-G31000"]
    categories = [("immediate_win", "立即获胜"), ("mandatory_block", "唯一必防")]
    x = np.arange(len(labels)); width = .19
    fig, ax = plt.subplots(figsize=(9, 4.8))
    series = []
    for ci, (cat, cat_zh) in enumerate(categories):
        for metric, metric_zh in (("network_top1", "网络Top-1"), ("puct400_correct", "PUCT-400")):
            series.append((cat, metric, f"{cat_zh}·{metric_zh}"))
    for i, (cat, metric, title) in enumerate(series):
        vals = [tactical["models"][mid]["categories"][cat][metric]["mean"] * 100 for mid in ids]
        ax.bar(x + (i - 1.5) * width, vals, width, label=title)
    ax.set_xticks(x, labels); ax.set_ylim(0, 100); ax.set_ylabel("正确率 (%)")
    ax.set_title("E7：训练前后战术能力"); ax.legend(ncol=2, fontsize=8); ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(outdir / "e7_tactical_accuracy.png", dpi=160); plt.close(fig)

    # Fixed-node scores and opening-paired intervals.
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    modes = ["C-N300", "C-N1500"]
    colors = ["#3178c6", "#d16a32"]
    for mi, mode in enumerate(modes):
        vals = [matches["models"][mid]["modes"][mode]["score_rate"] * 100 for mid in ids]
        cis = [matches["models"][mid]["modes"][mode]["paired_ci95"] for mid in ids]
        lo = [v - c[0] * 100 for v, c in zip(vals, cis)]
        hi = [c[1] * 100 - v for v, c in zip(vals, cis)]
        ax.errorbar(x + (mi - .5) * .18, vals, yerr=[lo, hi], marker="o", capsize=4,
                    color=colors[mi], label=mode)
    ax.set_xticks(x, labels); ax.set_ylim(0, 55); ax.set_ylabel("对手方得分率 (%)")
    ax.set_title("E7：固定节点正式比赛（95%配对区间）"); ax.legend(); ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(outdir / "e7_fixed_node_scores.png", dpi=160); plt.close(fig)

    # Search budget is fixed in the final official tournament; expose CPU costs.
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    train_cpu = [4.45684, 4.31582]
    eval_cpu = []
    for mid in ids:
        eval_cpu.append(sum((m["candidate_cpu_seconds_mean_per_game"] + m["opponent_cpu_seconds_mean_per_game"]) * m["games"]
                            for m in matches["models"][mid]["modes"].values()) / 3600)
    ax.bar(np.arange(3)-.17, [0, *train_cpu], .34, label="续训CPU小时")
    ax.bar(np.arange(3)+.17, eval_cpu, .34, label="该模型评测CPU小时")
    ax.set_xticks(np.arange(3), labels); ax.set_ylabel("CPU小时")
    ax.set_title("E7：训练与统一评测计算成本"); ax.legend(); ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(outdir / "e7_cpu_cost.png", dpi=160); plt.close(fig)

    rows = []
    for name, mid in zip(labels, ids):
        model = tactical["models"][mid]
        train = next((r for r in _read_lines(art / "results/training" / ("S0_metrics.jsonl" if name.startswith("S0") else "S1_metrics.jsonl"))
                      if r.get("milestone_games") == 31000), {}) if name.startswith(("S0", "S1")) else {}
        if name == "G30K":
            states, updates, loss = 522270, 29999, None
        else:
            states, updates, loss = train.get("actual_states"), train.get("update_count"), train.get("loss")
        row = matches["models"][mid]
        rows.append((name, states, updates, loss, row))

    md = [
        "# V7.8 E7｜战术优先回放采样实验",
        "",
        "## 结论摘要",
        "",
        "S1 将训练批次改为约 50% 均匀采样、30%唯一必防、20%立即获胜（不足时回退均匀采样），没有改写策略/价值标签。1,000 局后，网络对唯一必防题的 Top-1 从 S0 的 57.4% 提高到 S1 的 69.3%；按来源棋局配对的差为 +11.9 个百分点，95%区间 [5.5, 18.6]。但 PUCT-400 防守正确率几乎相同（85.0% vs 85.5%，配对差 +0.5pp，区间 [-4.5, 5.5]），说明提升主要在网络先验表达，尚未可靠转化为完整搜索能力。",
        "",
        "在固定 V7.5 节点基准上，S0/S1 都没有超过 G30K：S0 对 N300/N1500 得分率为 16.25%/7.50%，S1 为 15.00%/11.25%，G30K 为 27.50%/21.25%。S1 相对 S0 的同开局差异分别为 -1.25pp（95%CI [-12.5, 12.5]）和 +3.75pp（[-8.75, 16.25]）；均不足以证明实战棋力提升。",
        "",
        "## 设计与验收",
        "",
        "- S0：G30K 完整训练状态续训 1,000 局，均匀 Replay 采样。S1：相同 G30K 状态、随机种子及训练参数，唯一变量为 Replay 批次采样比例。",
        "- 两组均为 9×9 连五、训练 PUCT-400、CNN 32/64/128、Batch 512、Replay 容量 10,000、每局一次原有优化更新；均完成 1,000 局与 1,000 次更新。",
        "- S0 累计训练状态 539,410；S1 539,753。Replay 是增强后的 10,000 条训练样本。S1 实际战术样本比例均值约 45.8%，其余额度回退均匀采样。抽样记录显示，战术样本原有标签 Top-1 命中率约 93.6%；任何策略标签都没有被求解器改写。",
        "- 战术题库 700 个局面：历史 E0 500 个及独立验证集 200 个（一步胜/唯一必防各 100）。确定性指标仅计 215 道一步胜、215 道唯一必防题；伪威胁、连续威胁等未经严格证明的题不计入正确率。配对区间按来源棋局簇 bootstrap。",
        "- 正式固定节点比赛 240 局：G30K、S0、S1 各与 C-N300、C-N1500 对弈 40 局；20 组开局各黑白交换一局。三模型使用相同开局、种子与 PUCT-400；G30K 使用相同环境重跑，V7.5 的 G30K 记录作协议一致性校验。",
        "- 棋谱回放、规则、终局、模型哈希、节点上限、配对颜色和唯一 ID 均已通过审计。",
        "",
        "## 战术诊断结果",
        "",
        "|模型|立即胜网络 Top-1|立即胜 PUCT-400|唯一必防网络 Top-1|唯一必防 PUCT-400|",
        "|---|---:|---:|---:|---:|",
    ]
    for name, mid in zip(labels, ids):
        c = tactical["models"][mid]["categories"]
        md.append(f"|{name}|{c['immediate_win']['network_top1']['mean']:.1%}|{c['immediate_win']['puct400_correct']['mean']:.1%}|{c['mandatory_block']['network_top1']['mean']:.1%}|{c['mandatory_block']['puct400_correct']['mean']:.1%}|")
    md += [
        "",
        "S1 的唯一必防网络 Top-1 相对 S0 提高 11.9pp（95%来源棋局簇 bootstrap CI [5.5, 18.6]），正确动作概率质量提高 8.2pp（[4.3, 12.3]）。而 PUCT-400 正确率仅提高 0.5pp（[-4.5, 5.5]），正确动作根访问占比也无显著差异。立即胜方面 S1 网络 Top-1 为 71.2%，S0 为 67.4%，差异区间跨零。",
        "",
        "## 固定节点正式赛",
        "",
        "|模型|对手|胜-和-负|得分率|95%配对区间|执黑得分率|执白得分率|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, mid in zip(labels, ids):
        for mode in ("C-N300", "C-N1500"):
            m = matches["models"][mid]["modes"][mode]
            md.append(f"|{name}|{mode}|{m['wins']}-{m['draws']}-{m['losses']}|{m['score_rate']:.1%}|[{m['paired_ci95'][0]:.1%}, {m['paired_ci95'][1]:.1%}]|{m['black_score_rate']:.1%}|{m['white_score_rate']:.1%}|")
    md += [
        "",
        "配对开局差（S1−S0）：N300 -1.25pp，95%CI [-12.5, 12.5]；N1500 +3.75pp，[-8.75, 16.25]。相对 G30K，S1 的 N300/N1500 差为 -12.5pp / -10.0pp，两个区间都跨零。因此不支持把 S1 称为新棋力冠军；当前更准确结论是战术先验防守能力改善，但本样本下没有明确实战收益。",
        "",
        "## 计算成本与限制",
        "",
        f"S0 续训 CPU {4.4568:.2f} 小时，S1 {4.3158:.2f} 小时；三模型 2,100 次战术推理累计约 {sum(_read(art / 'results/tactical' / f'{n}.progress.json')['cpu_seconds_this_run'] for n in ['G30K','S0_G31000','S1_G31000'])/3600:.2f} CPU 小时。单线程 240 局正式赛的双方合计推理 CPU 约 {sum((m['candidate_cpu_seconds_mean_per_game']+m['opponent_cpu_seconds_mean_per_game'])*m['games'] for v in matches['models'].values() for m in v['modes'].values())/3600:.2f} 小时。单种子、每组 1,000 局及 20 个配对开局仅为敏感性初筛；战术集与训练分布有来源限制，不能外推为稳定总体效应。",
        "",
        "## 图表与复现数据",
        "",
        "冻结检查点：S0 模型 SHA-256 `d89ba011043069de2f9448134d375c0434c9fee22012b38e2411e3bc0a04ec0b`，完整训练状态 SHA-256 `03092c8e295316e34dd420ec6bdab26facc87a17fb7805f7eb0f1a74f42791cf`；S1 模型 SHA-256 `8786c3cf452d475f188a1ae6d16d0f08c322bb3efa35c3cc696554a7a8d8372d`，完整训练状态 SHA-256 `0e606c38d854e76c207ce663947dabdc952f47b85115a6ed970682dd444f3317`。",
        "",
        "Google Drive E7 恢复目录：<https://drive.google.com/drive/folders/1kDW9LW-3Uwfp8VN0GBOcqRv1G_ynBz1f>。正式棋谱、战术明细、配置与图表归档 SHA-256 `672fa681214eea81610aa795fe08d9684f6542286834bce3c924e5c3f4387084`（<https://drive.google.com/file/d/1jwYiVmlbOqFeB3z7R-OpW5PVL7I7idga/view>）；S0/S1 最终训练状态归档 SHA-256 `58039f6ecbeddb2b39b638bcbf7550c4cc830b349a31fc0d91c77eb1cb4d44a5`（<https://drive.google.com/file/d/1aB-aNXdvlLWXGhg1oXNRion0UnLrJtpe/view>）。两份归档均完成回下载哈希校验和空目录恢复校验。",
        "",
        "![攻防战术准确率](figures/e7_tactical_accuracy.png)",
        "",
        "![固定节点得分率](figures/e7_fixed_node_scores.png)",
        "",
        "![CPU成本](figures/e7_cpu_cost.png)",
        "",
        "原始棋谱位于 `results/matches/official_torch1/`；战术输出位于 `results/tactical/`；训练曲线数据位于 `results/training/`。汇总 JSON 经 `summarize_tactical_results` 与 `summarize_fixed_node_matches` 生成。",
    ]
    report = art / "REPORT.md"
    report.write_text("\n".join(md) + "\n", encoding="utf-8")
    return report


def _read_lines(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

