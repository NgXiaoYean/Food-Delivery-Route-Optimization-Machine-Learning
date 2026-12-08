"""
Generate all publication-ready figures for the Final Report and Presentation Slides.
====================================================================================
Reads ONLY the saved CSV/JSON experiment artifacts in this repository (zero retraining)
and writes crisp 300-DPI PNG files to `result/report_figures/`:

  - fig_3_1_delivery_time_by_orders.png  (data/dataset_clean.csv)
  - fig_4_1_end_to_end_pipeline.png      (8-stage reproducible pipeline flowchart)
  - fig_5_1_multi_learning_curves.png    (copied from d3qn/result_multi/stageA_learning_curves.png)
  - fig_5_2_architecture_ladder.png      (d3qn/result_multi/ladder_default_summary.csv)
  - fig_5_3_single_five_model.png        (compare/part_a_summary.json)
  - fig_6_1_single_equal_tuning.png      (d3qn/result_single/final_test_summary.csv)
  - fig_6_2_ablation.png                 (d3qn/result_multi/ablation_summary.csv)
  - fig_6_3_ensemble_gain_2000.png       (d3qn/result_multi/2000trips_ensemble_*.csv)
  - fig_6_4_grid_scalability.png         (d3qn/result_multi/retrain_grid_summary.csv)

Run from the project root:
    python generate_report_figures.py
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "result" / "report_figures"
DPI = 300

# Consistent clean report styling
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.8,
    "ytick.labelsize": 9.8,
    "legend.fontsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

BLUE = "#2E6DB4"
ORANGE = "#DF7A24"
RED = "#C0392B"
GREEN = "#2E8B57"
GRAY = "#7D8590"
LIGHT_GRID = "#D9DFE6"


def _save(fig: plt.Figure, filename: str) -> Path:
    path = OUT_DIR / filename
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [saved] {path.relative_to(BASE_DIR)}")
    return path


def make_fig_3_1() -> None:
    """Figure 3.1: Mean delivery time by number of extra orders carried (40,482 records)."""
    df = pd.read_csv(BASE_DIR / "data" / "dataset_clean.csv")
    tt_col = next(c for c in df.columns if c.lower().replace(" ", "").startswith("time_taken"))
    df["multi_int"] = pd.to_numeric(df["multiple_deliveries"], errors="coerce").astype(int)
    grouped = df.groupby("multi_int")[tt_col].agg(["mean", "count"]).reindex([0, 1, 2, 3])

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    colors = [GRAY, GRAY, BLUE, BLUE]
    xs = np.arange(len(grouped))
    bars = ax.bar(xs, grouped["mean"], width=0.58, color=colors, zorder=3)

    for bar, mean_val in zip(bars, grouped["mean"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            mean_val + 1.0,
            f"{mean_val:.1f}",
            ha="center",
            va="bottom",
            fontsize=10.5,
        )

    labels = [f"{k} extra\n(n = {int(n):,})" for k, n in zip(grouped.index, grouped["count"])]
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean delivery time (min)")
    ax.set_ylim(0, 56)
    ax.grid(axis="y", linestyle="--", color=LIGHT_GRID, alpha=0.9, zorder=0)
    fig.tight_layout()
    _save(fig, "fig_3_1_delivery_time_by_orders.png")


def make_fig_4_1() -> None:
    """Figure 4.1: End-to-end 8-step reproducible pipeline flowchart."""
    fig, ax = plt.subplots(figsize=(10.5, 3.8))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 4.0)
    ax.axis("off")

    # Top row (1 -> 2 -> 3 -> 4), Bottom row (8 <- 7 <- 6 <- 5)
    boxes = [
        (0.2, 2.35, "1 Raw data\n45,584 records", "#E3E8F0"),
        (2.85, 2.35, "2 Cleaning\n40,482 records", "#D8E7FA"),
        (5.5, 2.35, "3 Environment\nsingle / multi-order", "#D8E7FA"),
        (8.15, 2.35, "4 Split\ntrain / val / test", "#D8E7FA"),
        (8.15, 0.35, "5 Train\nQ-learning, DQN,\nDouble, Dueling, D3QN", "#FCE4D6"),
        (5.5, 0.35, "6 Validate\nand tune", "#FFF2CC"),
        (2.85, 0.35, "7 Test\nsame seeded trips", "#D9F2E6"),
        (0.2, 0.35, "8 Analyse\nand present", "#D9F7F0"),
    ]
    w, h = 2.15, 1.25
    for x, y, text, color in boxes:
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            linewidth=1.1,
            edgecolor="#4B5563",
            facecolor=color,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10.0, color="#1F2937")

    arrow_kw = dict(arrowstyle="->", color="#374151", lw=1.3, mutation_scale=13)
    # 1->2, 2->3, 3->4
    for x0 in (0.2, 2.85, 5.5):
        ax.annotate("", xy=(x0 + 2.60, 2.35 + h / 2), xytext=(x0 + w + 0.05, 2.35 + h / 2), arrowprops=arrow_kw)
    # 4->5 (down)
    ax.annotate("", xy=(8.15 + w / 2, 0.35 + h + 0.05), xytext=(8.15 + w / 2, 2.35 - 0.05), arrowprops=arrow_kw)
    # 5->6, 6->7, 7->8 (left)
    for x0 in (8.15, 5.5, 2.85):
        ax.annotate("", xy=(x0 - 0.50, 0.35 + h / 2), xytext=(x0 - 0.05, 0.35 + h / 2), arrowprops=arrow_kw)

    fig.tight_layout()
    _save(fig, "fig_4_1_end_to_end_pipeline.png")


def make_fig_5_1() -> None:
    """Figure 5.1: Copy saved Stage A multi-order learning curves PNG."""
    src = BASE_DIR / "d3qn" / "result_multi" / "stageA_learning_curves.png"
    dst = OUT_DIR / "fig_5_1_multi_learning_curves.png"
    shutil.copy2(src, dst)
    print(f"  [copied] {dst.relative_to(BASE_DIR)} <- {src.relative_to(BASE_DIR)}")


def make_fig_5_2() -> None:
    """Figure 5.2: Architecture ladder (4 networks, 5 seeds, validation trips)."""
    ladder = pd.read_csv(BASE_DIR / "d3qn" / "result_multi" / "ladder_default_summary.csv").set_index("variant")
    stage_a = pd.read_csv(BASE_DIR / "d3qn" / "result_multi" / "stageA_architecture_val.csv")
    greedy_val = float(stage_a.loc[stage_a["agent"].str.contains("Greedy", case=False), "avg_reward"].iloc[0])

    order = ["DQN", "Double DQN", "Dueling DQN", "D3QN"]
    means = [float(ladder.loc[m, "avg_reward_mean"]) for m in order]
    sds = [float(ladder.loc[m, "avg_reward_std"]) for m in order]
    colors = [GRAY, GRAY, BLUE, BLUE]

    fig, ax = plt.subplots(figsize=(7.6, 4.1))
    xs = np.arange(len(order))
    for i, (m, sd, c) in enumerate(zip(means, sds, colors)):
        ax.errorbar(
            xs[i], m, yerr=sd, fmt="o", markersize=9, color=c,
            ecolor="#1F2937", elinewidth=1.4, capsize=5, capthick=1.3, zorder=4,
        )
        ax.text(xs[i], m + sd + 0.22, f"{m:.2f}", ha="center", va="bottom", fontsize=10.0)

    ax.axhline(greedy_val, linestyle="--", color=ORANGE, lw=1.6, zorder=2)
    ax.text(
        len(order) - 0.55, greedy_val + 0.25,
        f"Greedy {greedy_val:.2f} (500 trips, one seed set)",
        color=ORANGE, fontsize=9.5, ha="right", va="bottom",
    )

    ax.set_xticks(xs)
    ax.set_xticklabels(order)
    ax.set_ylabel("Validation reward (mean ± SD, 5 seeds)")
    ax.set_ylim(47, 58)
    ax.grid(axis="y", linestyle="--", color=LIGHT_GRID, alpha=0.9, zorder=0)
    fig.tight_layout()
    _save(fig, "fig_5_2_architecture_ladder.png")


def make_fig_5_3() -> None:
    """Figure 5.3: Single-order 5-model controlled comparison (test reward, 5 seeds)."""
    data = json.loads((BASE_DIR / "compare" / "part_a_summary.json").read_text(encoding="utf-8"))
    per_seed = pd.DataFrame(data["per_seed"])

    order = ["DQN", "Double DQN", "Dueling DQN", "D3QN"]
    stats = per_seed.groupby("model")["reward"].agg(["mean", "std"])
    means = [float(stats.loc[m, "mean"]) for m in order]
    sds = [float(stats.loc[m, "std"]) for m in order]
    colors = [GRAY, GRAY, BLUE, BLUE]

    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    xs = np.arange(len(order))
    for i, (m, sd, c) in enumerate(zip(means, sds, colors)):
        ax.errorbar(
            xs[i], m, yerr=sd, fmt="o", markersize=9, color=c,
            ecolor="#1F2937", elinewidth=1.4, capsize=5, capthick=1.3, zorder=4,
        )
        ax.text(xs[i], m + sd + 0.05, f"{m:.2f}", ha="center", va="bottom", fontsize=10.0)

    ax.set_xticks(xs)
    ax.set_xticklabels(order)
    ax.set_ylabel("Test reward (mean ± SD, 5 seeds)")
    ax.set_ylim(31.2, 33.8)
    ax.grid(axis="y", linestyle="--", color=LIGHT_GRID, alpha=0.9, zorder=0)
    fig.tight_layout()
    _save(fig, "fig_5_3_single_five_model.png")


def make_fig_6_1() -> None:
    """Figure 6.1: Single-order equal tuning of D3QN vs Dueling DQN (5 seeds, seen & unseen map)."""
    summary = pd.read_csv(BASE_DIR / "d3qn" / "result_single" / "final_test_summary.csv")
    refs = pd.read_csv(BASE_DIR / "result" / "seen_vs_unseen_map_results.csv")

    maps = [("seen_map_0", 0, "Training map (map 0)"), ("unseen_map_202", 202, "Unseen map (map 202)")]
    d3qn_m, d3qn_sd, duel_m, duel_sd = [], [], [], []
    greedy_vals, planner_vals = [], []

    for map_key, map_seed, _ in maps:
        r_d3qn = summary[(summary["map"] == map_key) & (summary["model"] == "D3QN")].iloc[0]
        r_duel = summary[(summary["map"] == map_key) & (summary["model"] == "Dueling DQN")].iloc[0]
        d3qn_m.append(float(r_d3qn["avg_reward_mean"]))
        d3qn_sd.append(float(r_d3qn["avg_reward_std"]))
        duel_m.append(float(r_duel["avg_reward_mean"]))
        duel_sd.append(float(r_duel["avg_reward_std"]))
        greedy_vals.append(float(refs[(refs["map_seed"] == map_seed) & (refs["agent"] == "Greedy")]["avg_reward"].iloc[0]))
        planner_vals.append(float(refs[(refs["map_seed"] == map_seed) & (refs["agent"] == "Planner")]["avg_reward"].iloc[0]))

    fig, ax = plt.subplots(figsize=(7.6, 4.1))
    xs = np.arange(len(maps))
    width = 0.32

    b1 = ax.bar(xs - width / 2, d3qn_m, width, yerr=d3qn_sd, capsize=5, color=BLUE, label="D3QN", zorder=3)
    b2 = ax.bar(xs + width / 2, duel_m, width, yerr=duel_sd, capsize=5, color=ORANGE, label="Dueling DQN", zorder=3)

    for bars, sds in ((b1, d3qn_sd), (b2, duel_sd)):
        for bar, sd in zip(bars, sds):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + sd + 0.06, f"{h:.2f}",
                ha="center", va="bottom", fontsize=9.5,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.85),
                zorder=6,
            )

    for i, (g, p) in enumerate(zip(greedy_vals, planner_vals)):
        ax.hlines(g, xs[i] - 0.42, xs[i] + 0.42, colors=GRAY, linestyles="--", lw=1.4, zorder=4)
        ax.hlines(p, xs[i] - 0.42, xs[i] + 0.42, colors=GREEN, linestyles="--", lw=1.4, zorder=4)
        if i == 1:
            ax.text(xs[i] + 0.45, g, "Greedy", color=GRAY, ha="left", va="center", fontsize=9.5)
            ax.text(xs[i] + 0.45, p, "Planner", color=GREEN, ha="left", va="center", fontsize=9.5)

    ax.set_xticks(xs)
    ax.set_xticklabels([label for _, _, label in maps])
    ax.set_ylabel("Test reward (mean ± SD, 5 seeds)")
    ax.set_xlim(-0.55, 1.65)
    ax.set_ylim(26.5, 33.0)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    ax.grid(axis="y", linestyle="--", color=LIGHT_GRID, alpha=0.9, zorder=0)
    fig.tight_layout()
    _save(fig, "fig_6_1_single_equal_tuning.png")


def make_fig_6_2() -> None:
    """Figure 6.2: Multi-order ablation (change in validation reward vs tuned model)."""
    df = pd.read_csv(BASE_DIR / "d3qn" / "result_multi" / "ablation_summary.csv")
    ref_val = float(df.loc[df["variant"].str.contains("Tuned", case=False), "val_reward"].iloc[0])
    df = df[~df["variant"].str.contains("Tuned", case=False)].copy()

    pretty = {
        "No hotspot flags": "No congestion flags",
        "gamma back to default (0.95)": "Gamma back to 0.95",
        "hidden back to default (128)": "Hidden size back to 128",
        "tau back to default (0.005)": "Tau back to 0.005",
        "No distance feature": "No distance input",
        "Euclidean instead of Manhattan distance": "Euclidean distance",
    }
    df["label"] = df["variant"].map(lambda v: pretty.get(v, v))
    df = df.sort_values("change_vs_tuned", ascending=True)  # most negative at top after invert_yaxis

    fig, ax = plt.subplots(figsize=(7.8, 4.0))
    colors = [RED if bool(flag) else GRAY for flag in df["clearly_different"]]
    ys = np.arange(len(df))
    ax.barh(ys, df["change_vs_tuned"], height=0.58, color=colors, zorder=3)
    ax.axvline(0.0, color="#1F2937", lw=1.1, zorder=4)

    for y, val in zip(ys, df["change_vs_tuned"]):
        offset = -0.05 if val < 0 else 0.04
        ha = "right" if val < 0 else "left"
        ax.text(val + offset, y, f"{val:+.2f}", va="center", ha=ha, fontsize=9.8)

    ax.set_yticks(ys)
    ax.set_yticklabels(df["label"])
    ax.invert_yaxis()
    ax.set_xlabel(f"Change in validation reward against the tuned model ({ref_val:.2f})")
    ax.set_xlim(-2.5, 0.55)
    ax.grid(axis="x", linestyle="--", color=LIGHT_GRID, alpha=0.9, zorder=0)
    fig.tight_layout()
    _save(fig, "fig_6_2_ablation.png")


def make_fig_6_3() -> None:
    """Figure 6.3: Multi-order 5-model D3QN ensemble gain over Greedy (2,000 test trips)."""
    diffs = pd.read_csv(BASE_DIR / "d3qn" / "result_multi" / "2000trips_ensemble_paired_differences.csv")
    summary = pd.read_csv(BASE_DIR / "d3qn" / "result_multi" / "2000trips_ensemble_summary.csv")

    scens = [
        ("normal test", "Normal"),
        ("new order mid-trip", "New order mid-trip"),
        ("unseen hotspot map", "Unseen hotspot map"),
    ]
    means, err_lo, err_hi, planner_gains = [], [], [], []
    for key, _ in scens:
        row = diffs[
            (diffs["scenario"] == key)
            & (diffs["comparison"] == "Ensemble minus Greedy")
            & (diffs["metric"] == "reward")
        ].iloc[0]
        m, lo, hi = float(row["mean_difference"]), float(row["ci95_low"]), float(row["ci95_high"])
        means.append(m)
        err_lo.append(m - lo)
        err_hi.append(hi - m)
        g = float(summary[(summary["scenario"] == key) & (summary["model"] == "Greedy")]["avg_reward"].iloc[0])
        p = float(summary[(summary["scenario"] == key) & (summary["model"] == "Planner")]["avg_reward"].iloc[0])
        planner_gains.append(p - g)

    fig, ax = plt.subplots(figsize=(7.8, 3.9))
    ys = np.arange(len(scens))
    ax.barh(
        ys, means, height=0.48, color=BLUE,
        xerr=[err_lo, err_hi], capsize=5, error_kw={"ecolor": "#111827", "lw": 1.4},
        label="D3QN ensemble (95% interval)", zorder=3,
    )
    for y, m, pg in zip(ys, means, planner_gains):
        ax.vlines(pg, y - 0.30, y + 0.30, colors=GREEN, lw=2.2, zorder=4)
        ax.text(0.18, y, f"+{m:.2f}", va="center", ha="left", color="white", fontweight="bold", fontsize=10.0, zorder=5)
    # Proxy legend handle for Planner vertical bar
    ax.plot([], [], color=GREEN, marker="|", linestyle="None", markersize=14, markeredgewidth=2.2, label="Planner")

    ax.set_yticks(ys)
    ax.set_yticklabels([label for _, label in scens])
    ax.invert_yaxis()
    ax.set_xlabel("Reward gain over Greedy (2,000 test trips each)")
    ax.set_xlim(0, 8.0)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, -0.34), ncol=2)
    ax.grid(axis="x", linestyle="--", color=LIGHT_GRID, alpha=0.9, zorder=0)
    fig.tight_layout()
    _save(fig, "fig_6_3_ensemble_gain_2000.png")


def make_fig_6_4() -> None:
    """Figure 6.4: Grid-size scalability study (gain over Greedy & % trips delivered)."""
    df = pd.read_csv(BASE_DIR / "d3qn" / "result_multi" / "retrain_grid_summary.csv")
    df["label"] = df["setting"].str.replace("x", "×", regex=False)

    ok = df[df["setting"] != "15x15"]
    fail = df[df["setting"] == "15x15"].iloc[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.0))

    # Left panel: Reward gain over Greedy (6x6..12x12; 15x15 failure annotated)
    xs1 = np.arange(len(ok))
    bars1 = ax1.bar(xs1, ok["gain_vs_greedy"], width=0.58, color=BLUE, zorder=3)
    for bar, val in zip(bars1, ok["gain_vs_greedy"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.08, f"+{val:.2f}", ha="center", va="bottom", fontsize=9.8)
    ax1.set_xticks(xs1)
    ax1.set_xticklabels(ok["label"])
    ax1.set_ylabel("Reward gain over Greedy")
    ax1.set_ylim(0, 4.5)
    ax1.set_title(f"15×15: {fail['gain_vs_greedy']:.0f} (failed)", color=RED, fontsize=10.5, pad=8)
    ax1.grid(axis="y", linestyle="--", color=LIGHT_GRID, alpha=0.9, zorder=0)

    # Right panel: Trips fully delivered (%) for all 5 sizes
    xs2 = np.arange(len(df))
    pcts = df["delivered_all"] * 100.0
    colors2 = [RED if s == "15x15" else BLUE for s in df["setting"]]
    bars2 = ax2.bar(xs2, pcts, width=0.58, color=colors2, zorder=3)
    for bar, pct in zip(bars2, pcts):
        txt = f"{pct:.0f}%" if pct >= 99.95 else f"{pct:.1f}%"
        ax2.text(bar.get_x() + bar.get_width() / 2, pct + 1.8, txt, ha="center", va="bottom", fontsize=9.5)
    ax2.set_xticks(xs2)
    ax2.set_xticklabels(df["label"])
    ax2.set_ylabel("Trips fully delivered (%)")
    ax2.set_ylim(0, 115)
    ax2.grid(axis="y", linestyle="--", color=LIGHT_GRID, alpha=0.9, zorder=0)

    fig.tight_layout()
    _save(fig, "fig_6_4_grid_scalability.png")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Generating report figures -> {OUT_DIR}")
    make_fig_3_1()
    make_fig_4_1()
    make_fig_5_1()
    make_fig_5_2()
    make_fig_5_3()
    make_fig_6_1()
    make_fig_6_2()
    make_fig_6_3()
    make_fig_6_4()
    print("Done! All 9 report figures generated.")


if __name__ == "__main__":
    main()
