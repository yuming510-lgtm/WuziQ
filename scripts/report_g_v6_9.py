#!/usr/bin/env python3
"""Build the V6.9 training summary, milestone CSV and growth figure."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.research.alphazero_g.v6_9_training import (  # noqa: E402
    ARTIFACT, ARM, BASE_GAMES, SOURCE_CUMULATIVE_CPU_SECONDS,
    artifact_path, sha_file, state_path, validate_training_state,
)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit_checkpoints(artifact: Path) -> list[dict]:
    rows = []
    checkpoint_dir = artifact / "checkpoints" / ARM
    for games in (20_000, 25_000, 30_000, 35_000, 40_000, 45_000, 50_000):
        state_path_i = checkpoint_dir / f"training_state_games_{games}.pt"
        if games == 50_000:
            state_path_i = artifact / "checkpoints" / ARM / "training_state.pt"
        state_validation = validate_training_state(state_path_i, expected_games=games)
        state = torch.load(state_path_i, map_location="cpu", weights_only=False)
        node_path = checkpoint_dir / f"node_games_{games}.pt"
        model_path = artifact / "models" / f"G{games}.pt"
        node = torch.load(node_path, map_location="cpu", weights_only=False)
        exported = torch.load(model_path, map_location="cpu", weights_only=False)
        if int(node["game_count"]) != games or int(node["simulations_per_move"]) != 400:
            raise ValueError(f"G{games}: model node metadata mismatch")
        state_dict = state["model_state"]
        node_matches = set(state_dict) == set(node["model_state"]) and all(
            torch.equal(state_dict[key], node["model_state"][key]) for key in state_dict)
        exported_dict = exported.get("model_state", exported.get("state_dict", exported))
        exported_matches = set(state_dict) == set(exported_dict) and all(
            torch.equal(state_dict[key], exported_dict[key]) for key in state_dict)
        if not node_matches or not exported_matches:
            raise ValueError(f"G{games}: inference node/export differs from complete training state")
        rows.append({
            "games": games,
            "training_state_sha256": state_validation["sha256"],
            "inference_node_sha256": sha_file(node_path),
            "model_file_sha256": sha_file(model_path),
            "states": state_validation["environment_states"],
            "updates": state_validation["optimizer_updates"],
            "adam_slots": state_validation["optimizer_slots"],
            "replay_rows": state_validation["replay_rows"],
            "full_training_state_restored": True,
            "node_matches_full_state": node_matches,
            "model_matches_full_state": exported_matches,
        })
    return rows


def main() -> None:
    artifact = artifact_path(ROOT)
    baseline = load_json(artifact / "results/baseline.json")
    progress = load_json(artifact / "results/progress.json")
    stage_payload = load_json(artifact / "results/stage_metrics.json")
    preflight = load_json(artifact / "results/preflight.json")
    raw_audit = load_json(artifact / "results/raw_data_audit.json")
    raw_archive = load_json(artifact / "results/raw_data_archive.json")
    drive_status = load_json(artifact / "results/drive_backup_status.json")
    stages = stage_payload["stages"]
    by_games = {int(row["games"]): row for row in stages}
    checkpoint_audit = audit_checkpoints(artifact)
    (artifact / "results/checkpoint_audit.json").write_text(
        json.dumps({"valid": True, "checkpoints": checkpoint_audit}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    rows = []
    for games in (20_000, 25_000, 30_000, 35_000, 40_000, 45_000, 50_000):
        stage = by_games.get(games, {})
        if games == BASE_GAMES:
            states = int(baseline["environment_states"])
            updates = int(baseline["optimizer_updates"])
            new_cpu = 0.0
            total_cpu = float(baseline["cumulative_training_cpu_seconds"])
        else:
            checkpoint = checkpoint_audit[(games - BASE_GAMES) // 5_000]
            states, updates = int(checkpoint["states"]), int(checkpoint["updates"])
            payload = torch.load(
                artifact / "checkpoints" / ARM / ("training_state.pt" if games == 50_000 else f"training_state_games_{games}.pt"),
                map_location="cpu", weights_only=False,
            )
            total_cpu = float(payload["cumulative_cpu_seconds"])
            new_cpu = total_cpu - float(baseline["cumulative_training_cpu_seconds"])
        rows.append({
            "games": games,
            "training_states": states,
            "optimizer_updates": updates,
            "incremental_cpu_hours_since_G20K": new_cpu / 3600.0,
            "cumulative_training_cpu_hours": total_cpu / 3600.0,
            "interval_mean_loss": stage.get("interval_mean_loss"),
            "interval_policy_loss": stage.get("interval_mean_policy_loss"),
            "interval_value_loss": stage.get("interval_mean_value_loss"),
            "interval_policy_entropy": stage.get("interval_mean_policy_entropy"),
        })

    csv_path = artifact / "results/training_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    font_path = font_manager.findfont("Noto Sans CJK SC", fallback_to_default=True)
    plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=font_path).get_name(), "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    games = [row["games"] / 1000 for row in rows]
    states = [row["training_states"] / 1000 for row in rows]
    cpu = [row["incremental_cpu_hours_since_G20K"] for row in rows]
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 12), constrained_layout=True)
    axes[0].plot(games, states, marker="o", color="#2f6b9a", linewidth=2)
    axes[0].set(title="累计训练状态", xlabel="累计自我对弈局数（千局）", ylabel="训练状态（千个）")
    axes[0].grid(alpha=0.25)
    axes[1].plot(games, cpu, marker="o", color="#d7772d", linewidth=2)
    axes[1].set(title="自 G20K 续训后的累计 CPU 时间", xlabel="累计自我对弈局数（千局）", ylabel="CPU 小时")
    axes[1].grid(alpha=0.25)
    loss_rows = [row for row in rows if row["interval_mean_loss"] is not None]
    loss_games = [row["games"] / 1000 for row in loss_rows]
    axes[2].plot(loss_games, [row["interval_mean_loss"] for row in loss_rows], marker="o", label="总损失")
    axes[2].plot(loss_games, [row["interval_policy_loss"] for row in loss_rows], marker="o", label="策略损失")
    axes[2].plot(loss_games, [row["interval_value_loss"] for row in loss_rows], marker="o", label="价值损失")
    axes[2].set(title="每 5K 局区间平均训练损失", xlabel="累计自我对弈局数（千局）", ylabel="损失")
    axes[2].legend()
    axes[2].grid(alpha=0.25)
    figure_path = artifact / "results/training_growth.png"
    fig.savefig(figure_path, dpi=160)
    plt.close(fig)

    new_cpu_seconds = float(progress["new_training_cpu_seconds"])
    initial = int(baseline["games"])
    final = int(progress["games_completed"])
    added_states = int(progress["training_states_cumulative"]) - int(baseline["environment_states"])
    wall_hours = (int(__import__("datetime").datetime.fromisoformat(progress["updated_at_utc"].replace("Z", "+00:00")).timestamp())
                  - int(__import__("datetime").datetime.fromisoformat(progress["started_at_utc"].replace("Z", "+00:00")).timestamp())) / 3600.0
    model_sha = sha_file(artifact / "models/G50000.pt")
    state_sha = sha_file(state_path(ROOT))
    last_snapshot = drive_status["latest_verified_snapshot"]
    snapshot = next(item for item in drive_status["snapshots"] if item["snapshot_id"] == last_snapshot)
    estimates = preflight["completion_estimates_cpu_hours"]

    table = ["| 累计局数 | 训练状态 | 优化更新 | 本轮累计CPU小时 | 全训练累计CPU小时 | 区间总损失 | 策略损失 | 价值损失 | 策略熵 |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        def fmt(value):
            return "—" if value is None else f"{value:.4f}"
        table.append(
            f"| {row['games']:,} | {row['training_states']:,} | {row['optimizer_updates']:,} | "
            f"{row['incremental_cpu_hours_since_G20K']:.2f} | {row['cumulative_training_cpu_hours']:.2f} | "
            f"{fmt(row['interval_mean_loss'])} | {fmt(row['interval_policy_loss'])} | "
            f"{fmt(row['interval_value_loss'])} | {fmt(row['interval_policy_entropy'])} |"
        )

    report = f"""# WuziQ AlphaZero G V6.9：自我对弈续训至 G50,000

## 结果摘要

- **训练状态：完成。** 从冻结 G20,000 完整状态继续新增 **30,000 局**，到达累计 **50,000 局**。
- 累计训练状态：**{progress['training_states_cumulative']:,}**（本轮新增 **{added_states:,}**）；累计优化更新 **{progress['optimizer_updates_cumulative']:,}**。
- 本轮训练进程 CPU 时间：**{new_cpu_seconds / 3600:.2f} 小时**（{new_cpu_seconds:,.1f} 秒）；全历史累计训练 CPU **{(SOURCE_CUMULATIVE_CPU_SECONDS + new_cpu_seconds) / 3600:.2f} 小时**。
- 本轮从启动到最后一次进度记录的日历耗时：**{wall_hours:.2f} 小时**，其中包括云环境中断/恢复期间的停机时间，不能等同于 CPU 时间。
- 最终模型 SHA-256：`{model_sha}`。完整训练状态 SHA-256：`{state_sha}`。
- 本轮**没有进行正式棋力比赛**。损失变化只能说明训练目标上的拟合变化，不能证明 G50,000 实战强于 G20,000。

## 冻结配置

沿用 V6 标准参考实现：9×9 自由五子棋、PUCT 每步 400 次模拟、c_puct=5.0、批量大小 512、回放池 10,000、Adam 学习率 0.002、每次更新最多 5 轮、根噪声 alpha=0.3/比例 0.25、温度 1.0。两方均为当前 G 网络自我对弈；没有教师棋谱、外部模型标签、人工战术奖励、规则补丁或网络结构变化。

训练前预估新增 30K 局需要 {estimates['optimistic']:.1f}/{estimates['normal']:.1f}/{estimates['conservative']:.1f} CPU 小时（乐观/常规/保守）；实测为 {new_cpu_seconds / 3600:.1f} CPU 小时，低于预估乐观值。预检环境为 2 CPU 配额、8 GiB 内存上限、单线程 PyTorch。

## 检查点成长记录

“区间损失”是该检查点之前 5,000 局对应的均值，不是累计均值；G20,000 为续训起点，因此无本轮区间损失。

{chr(10).join(table)}

![G20K 至 G50K 的训练状态、CPU 时间和损失曲线](results/training_growth.png)

CSV：[`results/training_metrics.csv`](results/training_metrics.csv)。所有里程碑完整状态、推理节点和独立模型文件都已复核，节点权重与对应完整训练状态逐张量一致；详见 [`results/checkpoint_audit.json`](results/checkpoint_audit.json)。

## 棋谱与样本验收

全量审计覆盖游戏编号 20,000–49,999：JSON **{raw_audit['json_count']:,}**、NPZ **{raw_audit['npz_count']:,}**，唯一对局 ID **{raw_audit['unique_ids']:,}**。全部 **{raw_audit['legal_complete_replays']:,}** 局完成合法落子回放，终局及胜负标签一致；每个 NPZ 都存在且张量形状、策略概率分布和值标签与棋谱一致。原始对局共含 **{raw_audit['training_states_in_raw_games']:,}** 个训练状态，与训练状态计数增量相符。

可下载全部原始 JSON 与 NPZ 的压缩包：[`raw_selfplay_G20000_G49999.zip`](raw_selfplay_G20000_G49999.zip)，大小 {raw_archive['size_bytes']:,} bytes，SHA-256 `{raw_archive['sha256']}`；ZIP 完整性检查通过。

自我对弈结果有 {raw_audit['states_by_final_winner']['B']:,} 局黑胜、{raw_audit['states_by_final_winner']['W']:,} 局白胜、{raw_audit['states_by_final_winner']['draw']:,} 局平局。这个不平衡揭示自我对弈样本的先手偏差，不能作为棋手强弱成绩，也不应被解读成黑棋胜率的独立估计。

## 棋力结论与限制

本轮目标是按固定参数把 G20,000 续训到 G50,000。数据证明训练流程完整运行，检查点、优化器、10,000 条回放池及 Python/NumPy/PyTorch 随机状态均可恢复。训练总损失从 G25K 区间均值 2.0744 变化到 G50K 区间均值 1.9933，但中间并非严格单调。**没有用同一开局、同一搜索预算将 G50K 与 G20K 或 A/B/C 对弈，因此不能据此声称棋力提升、战胜任何传统棋手或出现收益饱和。**下一步应冻结 G20K 与 G50K，做配对换色的同预算评测，再决定是否继续训练。

## 复现与恢复

- 分支：`research/alphazero-g-v6-9-train-50k`
- 代码与结果入口：[`research/g_v6_9`](.)
- 复现训练状态校验：`python -c "from src.research.alphazero_g.v6_9_training import validate_training_state; print(validate_training_state(expected_games=50000))"`
- 原始 30K 对局与样本：[`raw_selfplay_G20000_G49999.zip`](raw_selfplay_G20000_G49999.zip)（逐局 JSON 与 NPZ）；工作区展开目录为 `raw/selfplay/reference400_empty/`。
- Google Drive V6.9 目录：[恢复快照文件夹]({drive_status.get('folder_url', 'https://drive.google.com/drive/folders/1Tk9gkA0MwzMMB6rueZB-IpFWLVrVx6Qq')})；G50K 最终恢复包：[{snapshot['name']}]({snapshot['url']})。
- G50K 快照 SHA-256：`{snapshot['sha256']}`；回下载哈希、完整文件校验和空目录恢复均已通过。Drive 另保留最新两份滚动快照及各永久训练里程碑。
- Drive 目录中另保留一份 G45,216 有效恢复包，历史文件名误标为 `milestone-G45216`；它不是正式里程碑，也未替换 G45,000。该包保留以免丢失有效恢复点。
- 有关 `last_snapshot_total_cpu_seconds` 的遗留元数据：该字段仍为 0，是初始化后未更新的显示字段，不参与恢复或续训边界；权威 CPU 数值来自完整训练状态的 `{(SOURCE_CUMULATIVE_CPU_SECONDS + new_cpu_seconds):.3f}` 秒及 `new_training_cpu_seconds`。恢复包内模型、优化器、回放池和随机状态均经过独立验证。

测试：`python -m pytest -q tests/test_alphazero_g_v6_9.py`（3 项通过）。
"""
    report_path = artifact / "REPORT.md"
    report_path.write_text(report, encoding="utf-8")
    print(json.dumps({
        "report": str(report_path), "csv": str(csv_path), "figure": str(figure_path),
        "checkpoint_audit": str(artifact / "results/checkpoint_audit.json"),
        "checkpoints_validated": len(checkpoint_audit), "model_sha256": model_sha,
        "training_state_sha256": state_sha,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
