"""Reproducible V7.7 E0 aggregation, cluster bootstrap and charts."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import json
import math
import random
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .v7_7_e0_diagnosis import ART, ROOT, atomic_json, board_from_prefix, make_board

plt.rcParams["font.family"] = "Noto Sans CJK SC"
plt.rcParams["axes.unicode_minus"] = False


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def cluster_bootstrap(values: dict[str, float], clusters: dict[str, str], *, seed: int,
                      reps: int = 5000) -> list[float] | None:
    grouped: dict[str, list[float]] = defaultdict(list)
    for key, value in values.items():
        grouped[str(clusters[key])].append(float(value))
    names = sorted(grouped)
    if len(names) < 2:
        return None
    rng = np.random.default_rng(seed)
    samples = np.empty(reps, dtype=np.float64)
    for i in range(reps):
        picked = rng.choice(names, size=len(names), replace=True)
        vals = [v for name in picked for v in grouped[str(name)]]
        samples[i] = np.mean(vals)
    return [float(x) for x in np.quantile(samples, [0.025, 0.975])]


def paired_cluster_delta(a: dict[str, float], b: dict[str, float], clusters: dict[str, str],
                         *, seed: int, reps: int = 10000) -> dict:
    keys = sorted(set(a) & set(b))
    diffs = {k: float(a[k]) - float(b[k]) for k in keys}
    ci = cluster_bootstrap(diffs, clusters, seed=seed, reps=reps)
    return {"n_positions": len(keys), "n_source_games": len({clusters[k] for k in keys}),
            "delta_a_minus_b": float(np.mean(list(diffs.values()))) if diffs else None,
            "cluster_bootstrap_ci95": ci,
            "pairs_positive": sum(v > 0 for v in diffs.values()),
            "pairs_negative": sum(v < 0 for v in diffs.values()),
            "pairs_tied": sum(v == 0 for v in diffs.values())}


def _plot_policy(summary: dict) -> None:
    models = ["G5K", "G12K", "G30K", "G50K"]
    categories = ["immediate_win", "mandatory_block"]
    labels = ["一步取胜", "唯一必防"]
    x = np.arange(len(models))
    width = 0.34
    fig, ax = plt.subplots(figsize=(9, 5.2))
    colors = ["#3b82f6", "#ef4444"]
    for ci, (cat, label) in enumerate(zip(categories, labels)):
        vals = [summary["d2"][m]["by_category"][cat]["top1_rate"] for m in models]
        ax.bar(x + (ci - .5) * width, vals, width, label=label, color=colors[ci])
    ax.set_xticks(x, models)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Policy Top-1 命中率")
    ax.set_title("D2：冻结网络在可证明战术题上的直接落子")
    ax.grid(axis="y", alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ART / "charts/d2_policy_tactics.png", dpi=160)
    plt.close(fig)


def _plot_search(summary: dict) -> None:
    rows = [summary["d3"][str(n)] for n in (400, 1600)]
    fig, ax1 = plt.subplots(figsize=(8, 5.0))
    x = np.arange(2)
    vals = [r["accuracy"] for r in rows]
    lows = [max(0, v - r["accuracy_ci95_cluster"][0]) for v, r in zip(vals, rows)]
    highs = [max(0, r["accuracy_ci95_cluster"][1] - v) for v, r in zip(vals, rows)]
    ax1.errorbar(x, vals, yerr=[lows, highs], color="#1d4ed8", marker="o", capsize=5,
                 linewidth=2, label="完整解集 Top-1 命中（95%局源簇区间）")
    ax1.set_xticks(x, ["PUCT-400", "PUCT-1600"])
    ax1.set_ylim(0, 1)
    ax1.set_ylabel("可证明题正确率")
    ax1.set_title("D3：搜索预算、正确率与单步计算成本")
    ax1.grid(axis="y", alpha=.25)
    ax2 = ax1.twinx()
    ax2.plot(x, [r["cpu_seconds_mean"] for r in rows], color="#f97316", marker="s",
             linestyle="--", label="CPU 秒/局面")
    ax2.set_ylabel("CPU 秒/局面")
    l1, lab1 = ax1.get_legend_handles_labels()
    l2, lab2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lab1 + lab2, loc="lower right")
    fig.tight_layout()
    fig.savefig(ART / "charts/d3_search_budget.png", dpi=160)
    plt.close(fig)


def _plot_search_errors(summary: dict) -> None:
    labels = ["网络+搜索正确 A", "搜索修正 B", "搜索翻错 C", "两者错误 D"]
    keys = ["A", "B", "C", "D"]
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(2)
    bottom = np.zeros(2)
    colors = ["#22c55e", "#3b82f6", "#f59e0b", "#ef4444"]
    for k, label, color in zip(keys, labels, colors):
        vals = [summary["d3"][str(n)]["error_classes_complete_set"].get(k, 0) for n in (400, 1600)]
        ax.bar(x, vals, bottom=bottom, label=label, color=color)
        bottom += np.array(vals)
    ax.set_xticks(x, ["PUCT-400", "PUCT-1600"])
    ax.set_ylabel("局面数（完整一步/必防解集）")
    ax.set_title("D3：网络与搜索的错误分解")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(ART / "charts/d3_error_classes.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_d5(summary: dict) -> None:
    stages = ["20K-30K", "30K-40K", "40K-50K"]
    data = summary["d5"]["sidecar_checks"]["tactical_move_counts_by_training_stage"]
    win = [data[s]["immediate_win_misses"] / max(1, data[s]["immediate_win_opportunities"]) for s in stages]
    block = [data[s]["unique_block_misses"] / max(1, data[s]["unique_block_opportunities"]) for s in stages]
    x = np.arange(3)
    width = .34
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.bar(x - width / 2, win, width, label="一步取胜机会漏失", color="#f97316")
    ax.bar(x + width / 2, block, width, label="唯一必防漏失", color="#dc2626")
    ax.set_xticks(x, stages)
    ax.set_ylim(0, 1)
    ax.set_ylabel("错失比例（抽样对局中的局面）")
    ax.set_title("D5：自我对弈样本中可验证的一步攻防失误")
    ax.grid(axis="y", alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ART / "charts/d5_tactical_miss_by_stage.png", dpi=160)
    plt.close(fig)


def _plot_failure_cases(losses: list[dict]) -> None:
    cases = [x for x in losses if (x.get("earliest_verifiable_error") or {}).get("category") == "missed_unique_block"][:3]
    if not cases:
        return
    fig, axes = plt.subplots(1, len(cases), figsize=(5 * len(cases), 5))
    if len(cases) == 1:
        axes = [axes]
    for ax, case in zip(axes, cases):
        err = case["earliest_verifiable_error"]
        board = make_board(9, 5, 0)
        for move in case["full_pgn_moves"][:int(err["move_index"])]:
            board.do_move(int(move["row"]) * 9 + int(move["col"]))
        arr = np.zeros((9, 9), dtype=np.int8)
        for action, player in board.states.items():
            r, c = divmod(int(action), 9)
            arr[r, c] = 1 if player == 1 else -1
        ax.imshow(np.zeros((9, 9)), cmap="Greys", vmin=0, vmax=1)
        ax.set_xticks(range(9)); ax.set_yticks(range(9)); ax.grid(color="#9ca3af", linewidth=.6)
        ax.set_xticklabels(range(9)); ax.set_yticklabels(range(8, -1, -1))
        for r in range(9):
            for c in range(9):
                if arr[r, c] == 1:
                    ax.scatter(c, 8-r, s=110, c="#111827", edgecolors="white", linewidth=.6)
                elif arr[r, c] == -1:
                    ax.scatter(c, 8-r, s=110, c="white", edgecolors="#111827", linewidth=1.2)
        br, bc = divmod(int(err["opponent_winning_cell"]), 9)
        pr, pc = divmod(int(err["played_action"]), 9)
        ax.scatter(bc, 8-br, marker="*", s=260, c="#dc2626", label="必防点")
        ax.scatter(pc, 8-pr, marker="x", s=150, linewidth=3, c="#2563eb", label="实际落点")
        ax.set_title(f"{case['game_id']}\n{case['opponent']}，第{err['move_index']+1}手")
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("D4：可验证的唯一必防漏失（蓝叉为实际落点，红星为必防点）")
    fig.tight_layout()
    fig.savefig(ART / "charts/d4_failure_cases.png", dpi=160)
    plt.close(fig)


def build_summary() -> dict:
    ART.joinpath("charts").mkdir(parents=True, exist_ok=True)
    positions = {r["position_id"]: r for r in read_jsonl(ART / "results/tactical_positions.jsonl")}
    d2 = read_jsonl(ART / "results/d2_network_metrics_timed.jsonl")
    d2_map = {(r["position_id"], r["model_id"]): r for r in d2}
    full_ids = [pid for pid, row in positions.items()
                if row["tactical"].get("complete_solution_set") and row["tactical"].get("correct_actions")]
    clusters = {pid: positions[pid]["source_game_id"] for pid in full_ids}
    d2_summary = {}
    for model in ("G5K", "G12K", "G30K", "G50K"):
        rows = [d2_map[(pid, model)] for pid in full_ids]
        metrics = {}
        for name, key in (("top1", "top1_correct"), ("top3", "top3_correct"), ("top5", "top5_correct")):
            values = {pid: float(d2_map[(pid, model)][key]) for pid in full_ids}
            metrics[name + "_rate"] = float(np.mean(list(values.values())))
            metrics[name + "_cluster_ci95"] = cluster_bootstrap(values, clusters, seed=770800 + int(model[1:-1]) + len(name))
        bycat = {}
        for cat in ("immediate_win", "mandatory_block"):
            ids = [pid for pid in full_ids if positions[pid]["category"] == cat]
            bycat[cat] = {"n_positions": len(ids),
                          "top1_rate": float(np.mean([d2_map[(pid, model)]["top1_correct"] for pid in ids])) if ids else None,
                          "top3_rate": float(np.mean([d2_map[(pid, model)]["top3_correct"] for pid in ids])) if ids else None,
                          "top5_rate": float(np.mean([d2_map[(pid, model)]["top5_correct"] for pid in ids])) if ids else None,
                          "known_double_threat_hit_n": sum(1 for pid, row in positions.items()
                              if row["category"] == "proved_double_threat" and d2_map[(pid, model)]["top1_correct"]),
                          "known_double_threat_n": sum(1 for row in positions.values() if row["category"] == "proved_double_threat")}
        value_rows = [r for r in d2 if r["model_id"] == model and r["exact_value"] is not None]
        d2_summary[model] = {"n_complete_solution_positions": len(full_ids), **metrics, "by_category": bycat,
                             "value_n": len(value_rows),
                             "value_mae_exact_labels": float(np.mean([r["value_absolute_error"] for r in value_rows])),
                             "value_sign_accuracy_exact_labels": float(np.mean([r["value_sign_correct"] for r in value_rows])),
                             "mean_legal_policy_mass": float(np.mean([r["legal_policy_mass"] for r in d2 if r["model_id"] == model])),
                             "mean_illegal_policy_mass": float(np.mean([r["illegal_policy_mass"] for r in d2 if r["model_id"] == model])),
                             "mean_legal_conditional_entropy": float(np.mean([r["policy_entropy_legal_conditional"] for r in d2 if r["model_id"] == model])),
                             "inference_cpu_seconds_mean": float(np.mean([r["inference_cpu_seconds"] for r in d2 if r["model_id"] == model]))}
    d2_deltas = {}
    for a, b in (("G12K", "G5K"), ("G30K", "G12K"), ("G50K", "G30K")):
        av = {pid: float(d2_map[(pid, a)]["top1_correct"]) for pid in full_ids}
        bv = {pid: float(d2_map[(pid, b)]["top1_correct"]) for pid in full_ids}
        d2_deltas[f"{a}_minus_{b}"] = paired_cluster_delta(av, bv, clusters, seed=770900 + len(d2_deltas))

    raw = [r for r in read_jsonl(ART / "results/d3_mcts_metrics.jsonl") if r.get("prior_mode", "raw") == "raw"]
    d3_summary = {}
    d3_maps = {}
    for sims in (400, 1600):
        rows = [r for r in raw if int(r["simulations_configured"]) == sims]
        scored = [r for r in rows if positions[r["position_id"]]["tactical"].get("complete_solution_set")
                  and positions[r["position_id"]]["tactical"].get("correct_actions")]
        n = len(scored)
        success = sum(bool(r["selected_correct"]) for r in scored)
        vals = {r["position_id"]: float(r["selected_correct"]) for r in scored}
        cluster_for = {r["position_id"]: positions[r["position_id"]]["source_game_id"] for r in scored}
        ci = cluster_bootstrap(vals, cluster_for, seed=771000 + sims) if vals else None
        classes = dict(Counter(r["error_class"] for r in scored))
        double_rows = [r for r in rows if positions[r["position_id"]]["category"] == "proved_double_threat"]
        d3_summary[str(sims)] = {"n_positions_all": len(rows), "n_complete_solution_positions": n,
                                 "correct_count_complete": success, "accuracy": success / n if n else None,
                                 "accuracy_ci95_cluster": ci,
                                 "known_double_threat_proof_hit": sum(bool(r["selected_correct"]) for r in double_rows),
                                 "known_double_threat_n": len(double_rows),
                                 "error_classes_complete_set": classes,
                                 "cpu_seconds_mean": float(np.mean([r["cpu_seconds"] for r in rows])),
                                 "cpu_seconds_median": float(np.median([r["cpu_seconds"] for r in rows])),
                                 "wall_seconds_mean": float(np.mean([r["wall_seconds"] for r in rows])),
                                 "tree_depth_mean": float(np.mean([r["tree_depth"] for r in rows])),
                                 "tree_nodes_mean": float(np.mean([r["tree_nodes"] for r in rows])),
                                 "actual_root_child_visits_mean": float(np.mean([r["root_child_visits"] for r in rows])),
                                 "correct_root_visit_share_mean": float(np.mean([
                                     r["correct_root_visits"] / max(1, r["root_child_visits"]) for r in scored])),
                                 "correct_root_visit_share_when_search_wrong": float(np.mean([
                                     r["correct_root_visits"] / max(1, r["root_child_visits"]) for r in scored if not r["selected_correct"]])) if any(not r["selected_correct"] for r in scored) else None,
                                 "actual_root_child_visits_min_max": [min(r["root_child_visits"] for r in rows), max(r["root_child_visits"] for r in rows)]}
        d3_maps[sims] = vals
    paired_ids = sorted(set(d3_maps[400]) & set(d3_maps[1600]))
    pair_clusters = {pid: positions[pid]["source_game_id"] for pid in paired_ids}
    d3_paired = paired_cluster_delta(d3_maps[1600], d3_maps[400], pair_clusters, seed=771100)
    # Direct network vs search decomposition uses only complete solution sets.
    by_position_direct = {pid: bool(d2_map[(pid, "G30K")]["top1_correct"]) for pid in full_ids}
    search_classes = {}
    for sims in (400, 1600):
        lookup = {r["position_id"]: r for r in raw if int(r["simulations_configured"]) == sims}
        cls = Counter()
        for pid in full_ids:
            direct, searched = by_position_direct[pid], bool(lookup[pid]["selected_correct"])
            cls["A" if direct and searched else "B" if not direct and searched else "C" if direct else "D"] += 1
        search_classes[str(sims)] = dict(cls)

    ablation_rows = read_jsonl(ART / "results/d3_legal_prior_ablation.jsonl") if (ART / "results/d3_legal_prior_ablation.jsonl").exists() else []
    deep_ab = [r for r in ablation_rows if positions[r["position_id"]]["category"] == "mandatory_block"]
    raw400 = {r["position_id"]: r for r in raw if int(r["simulations_configured"]) == 400}
    ablation = {"sample_positions": len(ablation_rows), "deep_complete_positions": len(deep_ab)}
    if deep_ab:
        a_vals = {r["position_id"]: float(r["selected_correct"]) for r in deep_ab}
        b_vals = {r["position_id"]: float(raw400[r["position_id"]]["selected_correct"]) for r in deep_ab}
        cl = {r["position_id"]: positions[r["position_id"]]["source_game_id"] for r in deep_ab}
        ablation["deep_renormalized_minus_raw"] = paired_cluster_delta(a_vals, b_vals, cl, seed=771200)
        ablation["deep_renormalized_accuracy"] = float(np.mean(list(a_vals.values())))
        ablation["deep_raw_accuracy"] = float(np.mean(list(b_vals.values())))
    else:
        ablation["deep_renormalized_minus_raw"] = None

    d4 = read_jsonl(ART / "results/d4_g30k_c_losses.jsonl")
    d4_counts = dict(Counter(r["root_cause"] for r in d4))
    forced_seen = sum(r.get("forced_loss_first_observed") is not None for r in d4)
    d5 = json.loads((ART / "results/d5_selfplay_audit.json").read_text(encoding="utf-8"))
    d6 = json.loads((ART / "results/d6_core_implementation_audit.json").read_text(encoding="utf-8"))
    summary = {
        "experiment_id": "WuziQ V7.7 E0",
        "models": {r["model_id"]: r for r in json.loads((ART / "config/model_manifest.json").read_text(encoding="utf-8"))["models"]},
        "d1": json.loads((ART / "results/tactical_positions_summary.json").read_text(encoding="utf-8")),
        "d2": d2_summary, "d2_paired_cluster_deltas": d2_deltas,
        "d3": d3_summary, "d3_paired_1600_minus_400": d3_paired,
        "d3_direct_vs_search_error_classes": search_classes,
        "d3_legal_prior_ablation": ablation,
        "d4": {"g30k_c_losses_analyzed": len(d4), "losses_inventory": len(d4),
               "earliest_proven_error_counts": d4_counts, "forced_loss_states_observed_without_root_cause": forced_seen,
               "confirmed_missed_unique_blocks": sum(r["root_cause"] == "missed_unique_block" for r in d4)},
        "d5": d5, "d6": d6,
        "method_limits": ["Positions are selected from historical played games and are not an independent blind test.",
                           "The proof set is complete only for immediate wins and a single immediate block; deeper tactics remain unknown.",
                           "The double-threat solver proves listed winning actions but does not enumerate all possible deeper winning strategies.",
                           "The 30K self-play raw archive begins at game 20,000; earlier game-level logs are not present in this checkout.",
                           "Historical action-specific Dirichlet vectors and per-move RNG states were not saved."],
    }
    atomic_json(ART / "results/summary.json", summary)
    _plot_policy(summary)
    _plot_search(summary)
    _plot_search_errors(summary)
    _plot_d5(summary)
    _plot_failure_cases(d4)
    return summary


if __name__ == "__main__":
    result = build_summary()
    print(json.dumps({"summary": str(ART / "results/summary.json"),
                      "charts": sorted(p.name for p in (ART / "charts").glob("*.png")),
                      "d3": result["d3"]}, ensure_ascii=False, indent=2))
