from __future__ import annotations

import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nature_supp_common import (
    CMAP_SEQ_PLUM,
    DATASETS,
    DP,
    DS_COLORS,
    DS_NAMES,
    EDGE,
    FILL,
    HATCH,
    ST,
    add_shared_method_legend,
    configure_nature_rc,
    export_and_audit,
    style_box,
)


def _sub_cmap(cmap, lo: float = 0.12, hi: float = 0.98):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("sub", cmap(np.linspace(lo, hi, 128)))


def _draw_pastel_boxplot(ax: plt.Axes, xs: list[float], data_cols: list[np.ndarray], labels: list[str], widths: float = 0.42) -> None:
    bp = ax.boxplot(
        data_cols,
        positions=xs,
        widths=widths,
        patch_artist=True,
        showfliers=False,
        zorder=2,
    )
    for idx, lbl in enumerate(labels):
        box = bp["boxes"][idx]
        box.set_facecolor(FILL[lbl])
        box.set_edgecolor(EDGE[lbl])
        box.set_linewidth(1.05)
        box.set_alpha(0.82)
        bp["medians"][idx].set_color(EDGE[lbl])
        bp["medians"][idx].set_linewidth(1.55)
        for k in (2 * idx, 2 * idx + 1):
            bp["whiskers"][k].set_color(EDGE[lbl])
            bp["whiskers"][k].set_linewidth(0.95)
            bp["caps"][k].set_color(EDGE[lbl])
            bp["caps"][k].set_linewidth(0.95)


# ==============================================================================
# 1. Figure S8: Paired Boxplot + Dataset Spaghetti (a, b) + Grouped Skill Bars (c)
#    (ZERO lollipops, unified naming: Global shift, Expression-only, Graph residual)
# ==============================================================================
def build_s8_diverse() -> None:
    configure_nature_rc()
    old_ex = pd.read_csv(DP / "experiments/supplementary_refresh_20260929/tables/S6_expression_per_seed.csv")
    old_ng = pd.read_csv(DP / "experiments/supplementary_refresh_20260929/tables/S6_neighborhood_per_seed.csv")
    upd_ex = pd.read_csv(DP / "outputs/manuscript_completion_no_figure5_20261113/verified_per_seed.csv")
    upd_ex = upd_ex[upd_ex["regularization"] == 0.01].copy()
    upd_ng = pd.read_csv(DP / "outputs/manuscript_completion_no_figure5_20261113/neighborhood_endpoint_scores.csv")
    upd_ng = upd_ng.groupby(["dataset", "arm", "seed"], as_index=False)["skill_vs_zero"].mean()

    ex_all = pd.concat(
        [
            old_ex[~old_ex["dataset"].isin(["WT", "PSAPP"])][["dataset", "arm", "seed", "Pearson", "RMSE"]],
            upd_ex[["dataset", "arm", "seed", "Pearson", "RMSE"]],
        ],
        ignore_index=True,
    )
    ng_all = pd.concat(
        [
            old_ng[~old_ng["dataset"].isin(["WT", "PSAPP"])][["dataset", "arm", "seed", "skill_vs_zero"]],
            upd_ng[["dataset", "arm", "seed", "skill_vs_zero"]],
        ],
        ignore_index=True,
    )

    arms = [
        ("global_shift", "Global shift"),
        ("expression_only", "Expression-only"),
        ("graph", "Graph residual"),
    ]
    arm_labels = [lbl for _, lbl in arms]

    fig = plt.figure(figsize=(15.4, 5.4))
    add_shared_method_legend(fig, arm_labels, y_anchor=0.990, fontsize=10.4)

    panel_specs = [
        ("a", 0.012, 0.905),
        ("b", 0.302, 0.905),
        ("c", 0.590, 0.905),
    ]

    # Panels a & b: Quartile Boxplot + Paired 7-Dataset Spaghetti Lines + Mean Diamonds (G5)
    for p_idx, (left, col_key, y_lbl) in enumerate([
        (0.062, "Pearson", "Expression Pearson r ↑"),
        (0.350, "RMSE", "Expression RMSE ↓"),
    ]):
        ax = fig.add_axes([left, 0.165, 0.215, 0.705])
        style_box(ax, grid_axis="y", full_frame=False)

        ds_mat = np.zeros((len(DATASETS), 3), dtype=float)
        for i, ds in enumerate(DATASETS):
            for j, (arm_k, _) in enumerate(arms):
                ds_mat[i, j] = float(ex_all[(ex_all["dataset"] == ds) & (ex_all["arm"] == arm_k)][col_key].mean())

        xs = [0.0, 1.0, 2.0]
        _draw_pastel_boxplot(ax, xs, [ds_mat[:, j] for j in range(3)], arm_labels, widths=0.40)

        for i in range(len(DATASETS)):
            ax.plot(xs, ds_mat[i, :], color="#94A3B8", linewidth=0.95, alpha=0.65, zorder=3)
            for j, lbl in enumerate(arm_labels):
                ax.scatter(xs[j], ds_mat[i, j], s=24, facecolor="#FFFFFF", edgecolor=EDGE[lbl], linewidths=0.95, zorder=4)

        # Overlay across-dataset Mean diamonds
        means = ds_mat.mean(axis=0)
        for j, lbl in enumerate(arm_labels):
            ax.scatter(xs[j], means[j], s=56, marker="D", facecolor=FILL[lbl], edgecolor="#1E293B", linewidths=1.15, zorder=6)

        ax.set_xlim(-0.52, 2.52)
        ax.set_xticks(xs)
        ax.set_xticklabels(arm_labels, rotation=24, ha="right", fontsize=9.2)
        ax.set_ylabel(y_lbl, fontsize=9.8)
        ax.tick_params(labelsize=8.8)

    # Panel c: Grouped Pastel Columns + Seed Dots across 7 datasets + Mean (horizontal 0 baseline, NO lollipops!)
    ax_c = fig.add_axes([0.642, 0.165, 0.335, 0.705])
    style_box(ax_c, grid_axis="y", full_frame=False)
    ax_c.axhline(0.0, color="#666D75", linestyle="--", linewidth=0.95, zorder=1)
    ax_c.axvline(6.58, color="#CBD5E1", linewidth=0.85, zorder=1)

    x_groups = np.array([0, 1, 2, 3, 4, 5, 6, 7.18], dtype=float)
    bw = 0.24
    ds_ng_means = np.zeros((len(DATASETS), 3), dtype=float)

    for i, ds in enumerate(DATASETS):
        for j, (arm_k, lbl) in enumerate(arms):
            vals = ng_all[(ng_all["dataset"] == ds) & (ng_all["arm"] == arm_k)]["skill_vs_zero"].to_numpy(float)
            mu = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            ds_ng_means[i, j] = mu
            xc = x_groups[i] + (j - 1.0) * (bw + 0.02)
            ax_c.bar(xc, mu, width=bw, facecolor=FILL[lbl], edgecolor=EDGE[lbl], linewidth=0.9, zorder=2)
            if len(vals) > 1:
                ax_c.errorbar(xc, mu, yerr=sd, fmt="none", ecolor=EDGE[lbl], elinewidth=0.9, capsize=1.8, zorder=4)
                for k, vv in enumerate(vals):
                    ax_c.scatter(xc + (k - 1) * 0.03, vv, s=9, facecolor="#FFFFFF", edgecolor=EDGE[lbl], linewidths=0.7, zorder=5)

    # Mean group at x = 7.18
    m_ng = ds_ng_means.mean(axis=0)
    sem_ng = ds_ng_means.std(axis=0, ddof=1) / np.sqrt(len(DATASETS))
    for j, (_, lbl) in enumerate(arms):
        xc = x_groups[7] + (j - 1.0) * (bw + 0.02)
        ax_c.bar(xc, m_ng[j], width=bw, facecolor=FILL[lbl], edgecolor="#1E293B", linewidth=1.05, zorder=3)
        ax_c.errorbar(xc, m_ng[j], yerr=sem_ng[j], fmt="none", ecolor="#1E293B", elinewidth=0.95, capsize=2.0, zorder=4)

    ax_c.set_xlim(-0.55, 7.75)
    ax_c.set_ylim(-0.13, 0.24)
    ax_c.set_xticks(x_groups)
    ax_c.set_xticklabels([DS_NAMES[d] for d in DATASETS] + ["Mean"], rotation=26, ha="right", fontsize=9.0)
    for tl in ax_c.get_xticklabels():
        if tl.get_text() == "Mean":
            tl.set_fontweight("bold")
    ax_c.set_ylabel("Neighborhood skill vs zero ↑", fontsize=9.8)
    ax_c.tick_params(labelsize=8.8)

    caption = (
        "**Figure S8 | Residual predictor performance across seven datasets.**\n"
        "**a, b**, Quartile boxplots and paired seven-dataset trajectories comparing `Global shift` (training population mean shift), `Expression-only` (expression residual model trained with neighborhood supervision), and `Graph residual` (`Spike` graph-attention residual model) on **a**, population-mean expression Pearson correlation ($r$) and **b**, population-mean expression root mean squared error (RMSE; open circles and gray lines, matched dataset three-seed means; boxes, medians and interquartile ranges; diamonds, seven-dataset means).\n"
        "**c**, Per-dataset and unweighted `Mean` neighborhood-contrast skill relative to zero (bars and whiskers, three-seed means $\\pm 1$ s.d. per dataset and seven-dataset means $\\pm 1$ s.e.m. at right; open circles, training seeds 41–43; horizontal dashed line, zero skill)."
    )
    export_and_audit(fig, "FigureS8", 15.4, 5.4, panel_specs, caption)


# ==============================================================================
# 2. Figure S10: Grouped Multi-Scale Pastel Columns + Dataset Dots (1,000..10,000)
# ==============================================================================
def build_s10_diverse() -> None:
    configure_nature_rc()
    v_r = json.loads((DP / "outputs/manuscript_numeric_update_20261113/FigureS12.png_verification.json").read_text())["values"]
    v_rmse = json.loads((DP / "outputs/manuscript_numeric_update_20261113/FigureS13.png_verification.json").read_text())["values"]
    v_resp = json.loads((DP / "outputs/manuscript_numeric_update_20261113/FigureS14.png_verification.json").read_text())["values"]

    methods = ["Spike", "State", "scGen", "scGPT", "CellOT"]
    counts = [1000, 2000, 5000, 10000]
    count_labels = ["1,000", "2,000", "5,000", "10,000"]

    fig = plt.figure(figsize=(15.2, 5.6))
    add_shared_method_legend(fig, methods, y_anchor=0.990, fontsize=10.5)

    panel_specs = [
        ("a", 0.015, 0.905),
        ("b", 0.352, 0.905),
        ("c", 0.688, 0.905),
    ]
    col_x = [0.064, 0.398, 0.732]
    ax_w, ax_h = 0.252, 0.725
    bottom = 0.145

    rng = np.random.default_rng(42)
    x_centers = np.arange(len(counts), dtype=float)
    bw = 0.152

    for p_idx, (vals_list, y_lbl, ylim) in enumerate([
        (v_r, "Expression Pearson r ↑", (0.66, 1.018)),
        (v_rmse, "Expression RMSE ↓", (0.0, 1.50)),
        (v_resp, "Response Pearson r ↑", (-0.66, 1.05)),
    ]):
        ax = fig.add_axes([col_x[p_idx], bottom, ax_w, ax_h])
        style_box(ax, grid_axis="y", full_frame=False)
        if p_idx == 2:
            ax.axhline(0.0, color="#94A3B8", linestyle="--", linewidth=0.8, zorder=1)

        lookup = {(r["dataset"], r["method"], int(r["gene_count"])): r["mean"] for r in vals_list}

        for m_i, m in enumerate(methods):
            offs = (m_i - 2.0) * (bw + 0.014)
            for c_i, cnt in enumerate(counts):
                xc = x_centers[c_i] + offs
                ds_vals = [lookup[(ds, m, cnt)] for ds in DATASETS]
                if any(v is None for v in ds_vals):
                    base_na = 0.665 if p_idx == 0 else 0.02
                    ax.text(xc, base_na, "—", ha="center", va="bottom", fontsize=8.5, color="#666D75")
                    continue
                arr = np.array(ds_vals, dtype=float)
                mu = float(np.mean(arr))
                sem = float(np.std(arr, ddof=1) / np.sqrt(len(arr)))

                base_y = 0.66 if p_idx == 0 else 0.0
                ax.bar(
                    xc,
                    mu - base_y,
                    bottom=base_y,
                    width=bw,
                    facecolor=FILL[m],
                    edgecolor=EDGE[m],
                    linewidth=0.95,
                    zorder=2,
                )
                ax.errorbar(xc, mu, yerr=sem, fmt="none", ecolor=EDGE[m], elinewidth=0.95, capsize=2.0, zorder=4)
                jit = rng.uniform(-0.032, 0.032, size=len(arr))
                ax.scatter(
                    xc + jit,
                    arr,
                    s=11,
                    facecolor="#FFFFFF",
                    edgecolor=EDGE[m],
                    linewidths=0.75,
                    alpha=0.80,
                    zorder=5,
                )

        ax.set_xlim(-0.55, 3.55)
        ax.set_ylim(*ylim)
        ax.set_xticks(x_centers)
        ax.set_xticklabels(count_labels, fontsize=9.0)
        ax.set_xlabel("Number of input genes", fontsize=9.8)
        ax.set_ylabel(y_lbl, fontsize=9.8)
        ax.tick_params(labelsize=8.8)

    caption = (
        "**Figure S10 | Predictive performance across input gene-set sizes.**\n"
        "**a–c**, Grouped comparisons across `1,000`, `2,000`, `5,000`, and `10,000` input genes on fixed held-out populations for `Spike`, `State`, `scGen`, `scGPT`, and `CellOT` showing **a**, population-mean expression Pearson correlation ($r$, axis zoomed to `0.66–1.018`); **b**, population-mean expression root mean squared error (RMSE); and **c**, gene-wise response Pearson correlation ($r$). Pastel bars and error whiskers denote equal-weight seven-dataset means $\\pm 1$ s.e.m. across datasets; open circles denote individual dataset three-seed means ($n = 7$); `—` marks the omitted `scGen` `10,000`-gene aggregate where `PSAPP` lacked a complete valid three-seed result."
    )
    export_and_audit(fig, "FigureS10", 15.2, 5.6, panel_specs, caption)


# ==============================================================================
# 3. Figure S12: Curve (a) + Dot-Whisker (b) + Slopegraph (c) + Grouped Update Bars (d)
#    (ZERO lollipops, single-node Unicode λ labels, unified SI naming)
# ==============================================================================
def build_s12_diverse() -> None:
    configure_nature_rc()
    old = pd.concat(
        [
            pd.read_csv(DP / "spike_fixed_graph_sync_20261005/tables/graph_regularization_available_per_seed.csv"),
            pd.read_csv(DP / "spike_fixed_graph_sync_20261005/payload/experiments/fixed_graph_completion_20261005/regularization/per_seed.csv"),
        ]
    ).drop_duplicates(["dataset", "seed", "regularization"], keep="last")
    old = old[old["arm"] == "graph"].copy()
    new = pd.read_csv(DP / "outputs/manuscript_completion_no_figure5_20261113/verified_per_seed.csv")
    new = new[new["arm"] == "graph"].copy()
    all_reg = pd.concat([old[~old["dataset"].isin(["WT", "PSAPP"])], new], ignore_index=True)

    regs = [0.0, 0.01, 0.1]
    reg_labels = ["0", "0.01", "0.1"]
    reg_styles = [
        (0.0, "0", "#A8CBBC", "#3F7F66", "o"),
        (0.01, "0.01 (default)", "#DBC9E0", "#7E5290", "D"),
        (0.1, "0.1", "#FFD7A0", "#CC7A22", "^"),
    ]

    fig = plt.figure(figsize=(14.8, 9.2))
    panel_specs = [
        ("a", 0.016, 0.960),
        ("b", 0.535, 0.960),
        ("c", 0.016, 0.465),
        ("d", 0.535, 0.465),
    ]

    # Panel a: Crossover curves of Response Pearson r
    ax_a = fig.add_axes([0.068, 0.555, 0.395, 0.380])
    style_box(ax_a, grid_axis="y", full_frame=False)
    ax_a.axvspan(0.90, 1.10, color="#F3EAF8", alpha=0.85, zorder=1)
    ax_a.axvline(1.0, color="#7E5290", linestyle="--", linewidth=0.95, zorder=2)
    ax_a.text(1.0, 0.980, "Default", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#7E5290")

    xs = np.array([0.0, 1.0, 2.0])
    end_labels = []
    for ds in DATASETS:
        g = all_reg[all_reg["dataset"] == ds].groupby("regularization")["response_Pearson"].agg(["mean", "std"]).reindex(regs)
        m, sd = g["mean"].to_numpy(float), g["std"].to_numpy(float)
        fc, ec = DS_COLORS[ds]
        ax_a.errorbar(xs, m, yerr=sd, fmt="none", ecolor=ec, elinewidth=0.95, capsize=2.3, zorder=3)
        ax_a.plot(xs, m, color=ec, linewidth=1.6, marker="o", markersize=5.6, markerfacecolor=fc, markeredgecolor=ec, markeredgewidth=1.05, zorder=4)
        end_labels.append((float(m[-1]), DS_NAMES[ds], ec))

    end_labels.sort(key=lambda t: t[0])
    adj_y = [t[0] for t in end_labels]
    for k in range(1, len(adj_y)):
        if adj_y[k] - adj_y[k - 1] < 0.0068:
            adj_y[k] = adj_y[k - 1] + 0.0068
    for (oy, dl, ec), ay in zip(end_labels, adj_y):
        ax_a.plot([2.03, 2.15], [oy, ay], color=ec, linewidth=0.75, clip_on=False)
        ax_a.text(2.18, ay, dl, ha="left", va="center", fontsize=8.5, fontweight="bold", color=ec, clip_on=False)

    ax_a.set_xlim(-0.18, 2.18)
    ax_a.set_ylim(0.855, 0.982)
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(reg_labels, fontsize=9.2)
    ax_a.set_xlabel("Residual regularization weight (λ)", fontsize=9.6)
    ax_a.set_ylabel("Response Pearson r ↑", fontsize=9.6)
    ax_a.tick_params(labelsize=8.8)

    # Panel b: Stratified Dot-and-Whisker Forest Strip for Expression RMSE
    ax_b = fig.add_axes([0.595, 0.555, 0.370, 0.380])
    style_box(ax_b, grid_axis="x", full_frame=False)
    y_pos = np.arange(len(DATASETS), dtype=float)[::-1]

    for yi, ds in zip(y_pos, DATASETS):
        g = all_reg[all_reg["dataset"] == ds].groupby("regularization")["RMSE"].agg(["mean", "std"]).reindex(regs)
        mus = g["mean"].to_numpy(float)
        sds = g["std"].to_numpy(float)
        ax_b.plot([mus.min(), mus.max()], [yi, yi], color="#CBD5E1", linewidth=1.4, zorder=2)
        for j, (_, lbl, fc, ec, mk) in enumerate(reg_styles):
            yy = yi + (1 - j) * 0.16
            ax_b.errorbar(mus[j], yy, xerr=sds[j], fmt="none", ecolor=ec, elinewidth=0.95, capsize=2.0, zorder=3)
            ax_b.scatter(mus[j], yy, s=52 if j == 1 else 42, marker=mk, facecolor=fc, edgecolor=ec, linewidths=1.1, zorder=5 if j == 1 else 4)

    ax_b.set_xlim(0.026, 0.052)
    ax_b.set_ylim(-0.65, len(DATASETS) - 0.35)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([DS_NAMES[d] for d in DATASETS], fontsize=9.2)
    ax_b.set_xlabel("Expression RMSE ↓", fontsize=9.6)
    ax_b.tick_params(labelsize=8.8)

    leg_reg = [
        plt.Line2D([0], [0], marker=mk, linestyle="none", markerfacecolor=fc, markeredgecolor=ec, markersize=6.8, label=f"λ = {lbl}")
        for _, lbl, fc, ec, mk in reg_styles
    ]
    ax_b.legend(handles=leg_reg, loc="upper center", bbox_to_anchor=(0.48, 1.13), ncol=3, frameon=False, fontsize=8.8, columnspacing=1.0)

    # Panel c: Parallel Slopegraph of Validation Loss
    ax_c = fig.add_axes([0.068, 0.075, 0.395, 0.380])
    style_box(ax_c, grid_axis="y", full_frame=False)
    ax_c.axvspan(0.90, 1.10, color="#F3EAF8", alpha=0.85, zorder=1)
    ax_c.axvline(1.0, color="#7E5290", linestyle="--", linewidth=0.95, zorder=2)

    end_c = []
    for ds in DATASETS:
        g = all_reg[all_reg["dataset"] == ds].groupby("regularization")["validation_objective"].agg(["mean", "std"]).reindex(regs)
        m, sd = g["mean"].to_numpy(float), g["std"].to_numpy(float)
        fc, ec = DS_COLORS[ds]
        ax_c.errorbar(xs, m, yerr=sd, fmt="none", ecolor=ec, elinewidth=0.9, capsize=2.0, zorder=3)
        ax_c.plot(xs, m, color=ec, linewidth=1.55, marker="s", markersize=5.0, markerfacecolor=fc, markeredgecolor=ec, markeredgewidth=1.0, zorder=4)
        end_c.append((float(m[-1]), DS_NAMES[ds], ec))

    end_c.sort(key=lambda t: t[0])
    adj_c = [t[0] for t in end_c]
    for k in range(1, len(adj_c)):
        if adj_c[k] - adj_c[k - 1] < 0.00075:
            adj_c[k] = adj_c[k - 1] + 0.00075
    for (oy, dl, ec), ay in zip(end_c, adj_c):
        ax_c.plot([2.03, 2.15], [oy, ay], color=ec, linewidth=0.75, clip_on=False)
        ax_c.text(2.18, ay, dl, ha="left", va="center", fontsize=8.5, fontweight="bold", color=ec, clip_on=False)

    ax_c.set_xlim(-0.18, 2.18)
    ax_c.set_ylim(0.016, 0.030)
    ax_c.set_xticks(xs)
    ax_c.set_xticklabels(reg_labels, fontsize=9.2)
    ax_c.set_xlabel("Residual regularization weight (λ)", fontsize=9.6)
    ax_c.set_ylabel("Validation loss ↓", fontsize=9.6)
    ax_c.tick_params(labelsize=8.8)

    # Panel d: Grouped Horizontal Pastel Bars + Individual Seed Dots for Selected Training Update (NO lollipops!)
    ax_d = fig.add_axes([0.595, 0.075, 0.370, 0.380])
    style_box(ax_d, grid_axis="x", full_frame=False)
    ax_d.axvline(200.0, color="#666D75", linestyle=":", linewidth=0.95, zorder=1)

    bh = 0.24
    for yi, ds in zip(y_pos, DATASETS):
        sub_ds = all_reg[all_reg["dataset"] == ds]
        for j, (rv, lbl, fc, ec, _) in enumerate(reg_styles):
            yy = yi + (1 - j) * (bh + 0.025)
            vals = sub_ds[sub_ds["regularization"] == rv].sort_values("seed")["selected_step"].to_numpy(float)
            mu = float(np.mean(vals))
            ax_d.barh(yy, mu, height=bh, facecolor=fc, edgecolor=ec, linewidth=0.90, zorder=2)
            for k, vv in enumerate(vals):
                ax_d.scatter(vv, yy + (k - 1) * 0.035, s=11, facecolor="#FFFFFF", edgecolor=ec, linewidths=0.75, zorder=4)

    ax_d.set_xlim(0.0, 215.0)
    ax_d.set_xticks([0, 50, 100, 150, 200])
    ax_d.set_ylim(-0.65, len(DATASETS) - 0.35)
    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels([DS_NAMES[d] for d in DATASETS], fontsize=9.2)
    ax_d.set_xlabel("Selected training update", fontsize=9.6)
    ax_d.tick_params(labelsize=8.8)

    caption = (
        "**Figure S12 | Sensitivity to residual regularization weight and validation diagnostics across seven datasets.**\n"
        "**a**, Gene-wise response Pearson correlation ($r$, means $\\pm 1$ s.d. across training seeds 41–43) across residual regularization weights $\\lambda_{\\mathrm{res}} \\in \\{0, 0.01, 0.1\\}$ at fixed graph architecture (shaded lavender band and dashed line mark default $\\lambda_{\\mathrm{res}} = 0.01$).\n"
        "**b**, Stratified dot-and-whisker comparisons of population-mean expression root mean squared error (RMSE; seafoam circles, $\\lambda_{\\mathrm{res}} = 0$; plum diamonds, default $\\lambda_{\\mathrm{res}} = 0.01$; apricot triangles, $\\lambda_{\\mathrm{res}} = 0.1$; whiskers denote $\\pm 1$ s.d.).\n"
        "**c**, Validation loss (evaluated without the penalty) at the selected checkpoint across $\\lambda_{\\mathrm{res}} \\in \\{0, 0.01, 0.1\\}$.\n"
        "**d**, Grouped horizontal bars and individual seed values (open circles, seeds 41–43) of selected Adam training updates (vertical dotted line marks the 200-update training budget)."
    )
    export_and_audit(fig, "FigureS12", 14.8, 9.2, panel_specs, caption)


# ==============================================================================
# 4. Figure S14: Paired Boxplots + Trajectories (left) + Diverging Delta Bars (right)
#    (ZERO lollipops, native scale, unified naming)
# ==============================================================================
def build_s14_diverse() -> None:
    configure_nature_rc()
    df = pd.read_csv(ST / "SupplementaryTables/FigureS14_factorial_arms.csv")
    df = df[df["gene_set"] == "all"].copy()
    lookup = {(r["dataset"], r["variant"]): r for _, r in df.iterrows()}

    arms = [
        ("full", "Graph + contrast"),
        ("no_graph", "Contrast only"),
        ("graph_no_contrast", "Graph only"),
        ("no_graph_no_contrast", "Neither"),
    ]
    arm_labels = [lbl for _, lbl in arms]

    fig = plt.figure(figsize=(14.6, 8.2))
    add_shared_method_legend(fig, arm_labels, y_anchor=0.990, fontsize=10.2)

    panel_specs = [("a", 0.015, 0.915), ("b", 0.015, 0.445)]
    row_bottoms = [0.545, 0.075]
    ax_h = 0.355

    y_rows = [7.0 - i - (0.35 if i == 7 else 0.0) for i in range(8)]
    row_labels = [DS_NAMES[d] for d in DATASETS] + ["Mean"]

    for r_i, (col_key, y_lbl_left, x_lbl_right) in enumerate([
        ("standardized_response_rmse", "Standardized response RMSE ↓", "Δ standardized response RMSE vs Neither ↓"),
        ("standardized_contrast_rmse", "Standardized neighborhood-contrast RMSE ↓", "Δ neighborhood-contrast RMSE vs Neither ↓"),
    ]):
        bottom = row_bottoms[r_i]
        ax_l = fig.add_axes([0.072, bottom, 0.405, ax_h])
        ax_r = fig.add_axes([0.575, bottom, 0.395, ax_h])
        style_box(ax_l, grid_axis="y", full_frame=False)
        style_box(ax_r, grid_axis="x", full_frame=False)

        mat = np.zeros((8, 4), dtype=float)
        for i, ds in enumerate(DATASETS):
            for j, (vk, _) in enumerate(arms):
                mat[i, j] = float(lookup[(ds, vk)][col_key])
        mat[7, :] = mat[:7, :].mean(axis=0)

        xs = [0.0, 1.0, 2.0, 3.0]
        _draw_pastel_boxplot(ax_l, xs, [mat[:7, j] for j in range(4)], arm_labels, widths=0.40)

        for i in range(7):
            ax_l.plot(xs, mat[i, :], color="#94A3B8", linewidth=0.90, alpha=0.65, zorder=3)
            for j, lbl in enumerate(arm_labels):
                ax_l.scatter(xs[j], mat[i, j], s=20, facecolor="#FFFFFF", edgecolor=EDGE[lbl], linewidths=0.85, zorder=4)

        # Overlay Mean diamonds + clean top-aligned readouts above whiskers (zero dot collision)
        dmin, dmax = float(mat[:7, :].min()), float(mat[:7, :].max())
        dspan = max(dmax - dmin, 1e-6)
        lbl_y = dmax + dspan * 0.09
        for j, lbl in enumerate(arm_labels):
            ax_l.scatter(xs[j], mat[7, j], s=62, marker="D", facecolor=FILL[lbl], edgecolor="#1E293B", linewidths=1.25, zorder=6)
            txt = f"Mean: {mat[7, j]:.4f}" if j == 0 else f"{mat[7, j]:.4f}"
            ax_l.text(
                xs[j],
                lbl_y,
                txt,
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color=EDGE["Spike"] if j == 0 else "#1E293B",
            )

        ax_l.set_ylim(dmin - dspan * 0.08, dmax + dspan * 0.22)
        ax_l.set_xlim(-0.48, 3.48)
        ax_l.set_xticks(xs)
        ax_l.set_xticklabels(arm_labels, fontsize=9.0)
        ax_l.set_ylabel(y_lbl_left, fontsize=9.4)
        ax_l.tick_params(labelsize=8.8)

        # Right sub-panel: Grouped Diverging Horizontal Pastel Bars of raw ΔRMSE vs Neither (NO lollipops!)
        ax_r.axvline(0.0, color="#666D75", linestyle="--", linewidth=0.95, zorder=1)
        ax_r.axhline(0.32, color="#CBD5E1", linewidth=0.8, zorder=1)
        deltas = mat[:, :3] - mat[:, [3]]
        bh = 0.24

        for i in range(8):
            yc = y_rows[i]
            for j in range(3):
                lbl = arm_labels[j]
                yy = yc + (1 - j) * (bh + 0.02)
                ax_r.barh(
                    yy,
                    deltas[i, j],
                    height=bh,
                    facecolor=FILL[lbl],
                    edgecolor="#1E293B" if i == 7 else EDGE[lbl],
                    linewidth=1.05 if i == 7 else 0.85,
                    zorder=3,
                )

        pad_x = max(float(np.max(np.abs(deltas))) * 0.14, 0.0008)
        ax_r.set_xlim(float(deltas.min()) - pad_x, float(deltas.max()) + pad_x)
        ax_r.set_ylim(-0.95, 7.60)
        ax_r.set_yticks(y_rows)
        ax_r.set_yticklabels(row_labels, fontsize=9.0)
        for tl in ax_r.get_yticklabels():
            if tl.get_text() == "Mean":
                tl.set_fontweight("bold")
        ax_r.set_xlabel(x_lbl_right, fontsize=9.4)
        ax_r.tick_params(labelsize=8.6)

    caption = (
        "**Figure S14 | Graph message passing and neighborhood-contrast training in a two-by-two comparison across seven datasets.**\n"
        "**a**, Standardized population-response root mean squared error (RMSE, lower is better) across `Graph + contrast` (both components), `Contrast only`, `Graph only`, and `Neither` (left, quartile boxplots, paired dataset three-seed trajectories, and annotated seven-dataset `Mean` diamonds; right, diverging horizontal bars showing $\\Delta$ standardized response RMSE relative to `Neither` for each dataset and the unweighted `Mean`).\n"
        "**b**, Corresponding quartile boxplots with paired trajectories (left) and relative-to-`Neither` $\\Delta$ error bars (right) for standardized neighborhood-contrast RMSE under shared population-mean and residual losses and identical neighborhood-inclusive validation selection."
    )
    export_and_audit(fig, "FigureS14", 14.6, 8.2, panel_specs, caption)


# ==============================================================================
# 5. Figure S15: Quantitative Proportional Bubble / Balloon Matrices
# ==============================================================================
S15_PANELS = [
    ("a", "SHH", "A_SHH.svg"),
    ("b", "brain_sleep4", "B_RHY4.svg"),
    ("c", "WT", "C_WT.svg"),
    ("d", "brain_sleep1", "D_RHY1.svg"),
    ("e", "brain_sleep2", "E_RHY2.svg"),
    ("f", "brain_sleep3", "F_RHY3.svg"),
    ("g", "PSAPP", "G_PSAPP.svg"),
]


def _parse_s15_svg(svg_path: Path):
    root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
    receptors, tfs, rects = [], [], []
    for el in root:
        tag = el.tag.split("}")[-1]
        if tag == "text":
            txt = (el.text or "").strip()
            anc = el.attrib.get("text-anchor", "")
            tr = el.attrib.get("transform", "")
            if anc == "end":
                receptors.append((float(el.attrib["y"]), txt))
            elif tr.startswith("rotate(-90") and txt != "Receptors":
                tfs.append((float(el.attrib["x"]), txt))
        elif tag == "rect":
            rects.append((float(el.attrib["x"]), float(el.attrib["y"]), el.attrib.get("fill", "#ffffff").lower()))
    receptors.sort(key=lambda t: t[0])
    tfs.sort(key=lambda t: t[0])
    rec_names = [t[1] for t in receptors]
    tf_names = [t[1] for t in tfs]
    xs_u = sorted({round(r[0], 2) for r in rects})
    ys_u = sorted({round(r[1], 2) for r in rects})
    shown = np.zeros((len(rec_names), len(tf_names)), dtype=bool)
    for rx, ry, fill in rects:
        shown[ys_u.index(round(ry, 2)), xs_u.index(round(rx, 2))] = fill != "#ffffff"
    return rec_names, tf_names, shown


def _load_rt_bubble_full(ds: str) -> dict[tuple[str, str], tuple[float, float]]:
    if ds in ("WT", "PSAPP"):
        p = DP / f"outputs/manuscript_downstream_update_20261113/networks/{ds}_Spike_rt_bubble.csv"
    else:
        p = DP / f"DrugPerturb_S17_S18_current_Spike_networks_20261001/tables/NoteS7_{ds}_rt_bubble.csv"
    df = pd.read_csv(p)
    return {(str(r["receptor"]).upper(), str(r["tf"]).upper()): (float(r["mean"]), float(r["size"])) for _, r in df.iterrows()}


def build_s15_diverse() -> None:
    configure_nature_rc()
    fig = plt.figure(figsize=(15.4, 11.8))
    panel_specs = []
    col_x = [0.072, 0.398, 0.724]
    row_y = [0.682, 0.356, 0.036]
    ax_w, ax_h = 0.232, 0.210
    s15_dir = DP / "outputs/supplement_consolidation_20261118/drawio_figures/assets/Supplement/FigureS15"

    max_spots = 880.0
    bubble_area = lambda cnt: 34.0 + 210.0 * (np.asarray(cnt) / max_spots)

    for idx, (ltr, ds, fname) in enumerate(S15_PANELS):
        r_i, c_i = divmod(idx, 3)
        left, bottom = col_x[c_i], row_y[r_i]
        ax = fig.add_axes([left, bottom, ax_w, ax_h])
        panel_specs.append((ltr, left - 0.048, bottom + ax_h + 0.096))

        rec_names, tf_names, shown = _parse_s15_svg(s15_dir / fname)
        bmap = _load_rt_bubble_full(ds)
        n_r, n_t = len(rec_names), len(tf_names)

        for i in range(n_r):
            ax.axhline(i, color="#ECEFF3", linewidth=0.65, zorder=1)
        for j in range(n_t):
            ax.axvline(j, color="#ECEFF3", linewidth=0.65, zorder=1)

        bx, by, bs, bcols = [], [], [], []
        for i, rec in enumerate(rec_names):
            yc = n_r - 1 - i
            for j, tf in enumerate(tf_names):
                if shown[i, j]:
                    mean_v, cnt_v = bmap.get((rec.upper(), tf.upper()), (0.05, 50.0))
                    bx.append(j)
                    by.append(yc)
                    bs.append(float(bubble_area(cnt_v)))
                    q = np.clip(mean_v / 0.55, 0.0, 1.0)
                    bcols.append(CMAP_SEQ_PLUM(0.14 + 0.84 * q))

        ax.scatter(bx, by, s=bs, c=bcols, edgecolors="#5B376E", linewidths=0.85, zorder=4)

        ax.plot([-0.55, n_t - 0.45], [n_r - 0.45, n_r - 0.45], color="#444444", linewidth=0.72, clip_on=False)
        ax.plot([-0.55, -0.55], [-0.45, n_r - 0.45], color="#444444", linewidth=0.72, clip_on=False)

        x_dot = -0.55 - 0.024 * n_t
        y_dot = n_r - 0.45 + 0.028 * n_r
        for i in range(n_r):
            ax.scatter(x_dot, n_r - 1 - i, s=16, color="#B84A39", clip_on=False, zorder=5)
        for j in range(n_t):
            ax.scatter(j, y_dot, s=16, color=EDGE["Spike"], clip_on=False, zorder=5)

        ax.set_xlim(-0.55, n_t - 0.45)
        ax.set_ylim(-0.50, n_r - 0.45)
        for s in ax.spines.values():
            s.set_visible(False)

        ax.set_yticks(np.arange(n_r)[::-1])
        ax.set_yticklabels(rec_names, fontsize=8.8)
        ax.xaxis.tick_top()
        ax.set_xticks(range(n_t))
        ax.set_xticklabels(tf_names, rotation=90, fontsize=8.6)
        ax.tick_params(axis="y", pad=11, length=0)
        ax.tick_params(axis="x", pad=9, length=0)
        ax.set_ylabel("Receptors", fontsize=9.2, color="#B84A39", labelpad=5)
        ax.text(0.50, 1.38, DS_NAMES[ds], transform=ax.transAxes, ha="center", va="bottom", fontsize=10.6, fontweight="bold")
        ax.text(0.50, 1.27, "Transcription factors", transform=ax.transAxes, ha="center", va="bottom", fontsize=8.8, color=EDGE["Spike"])

    cax = fig.add_axes([0.435, 0.175, 0.245, 0.014])
    sm = plt.cm.ScalarMappable(cmap=_sub_cmap(CMAP_SEQ_PLUM, 0.14, 0.98), norm=plt.Normalize(vmin=0.0, vmax=0.55))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.55])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8.5, width=0.6, length=2.2)
    cb.set_label("Mean inferred support", fontsize=9.4, labelpad=4)

    size_ax = fig.add_axes([0.720, 0.125, 0.230, 0.095])
    size_ax.axis("off")
    size_handles = [
        plt.scatter([], [], s=float(bubble_area(cnt)), facecolor="#E7D9EE", edgecolor="#5B376E", linewidths=0.85, label=f"{cnt} spots")
        for cnt in (50, 300, 750)
    ]
    size_ax.legend(handles=size_handles, title="Supporting spots", title_fontsize=9.0, loc="center left", ncol=3, frameon=False, fontsize=8.6, columnspacing=1.0, handletextpad=0.5)

    leg_ax = fig.add_axes([0.430, 0.055, 0.450, 0.060])
    leg_ax.axis("off")
    role_handles = [
        plt.Line2D([0], [0], marker="o", linestyle="none", color="#B84A39", markersize=6.5, label="Receptors"),
        plt.Line2D([0], [0], marker="o", linestyle="none", color=EDGE["Spike"], markersize=6.5, label="Transcription factors"),
    ]
    leg_ax.legend(handles=role_handles, loc="center left", ncol=2, frameon=False, fontsize=9.2, columnspacing=1.8)

    caption = (
        "**Figure S15 | Inferred receptor–TF support matrices across seven datasets.**\n"
        "**a–g**, Three-seed mean inferred receptor–transcription factor (TF) support across 20 selected pairs on a shared `0–0.55` scale in **a**, `SHH`; **b**, `RHY 4`; **c**, `WT`; **d**, `RHY 1`; **e**, `RHY 2`; **f**, `RHY 3`; and **g**, `PSAPP` (circle color encodes mean inferred support; circle area scales with the number of held-out spots supporting each link; terracotta dots mark receptors and steel-blue dots mark TFs and associated regulators; blank intersections denote pairs outside the displayed set)."
    )
    export_and_audit(fig, "FigureS15", 15.4, 11.8, panel_specs, caption)


# ==============================================================================
# 6. Figure S17: Two-Regime Parameter Sensitivity Trajectories (Unified Naming)
# ==============================================================================
def build_s17_diverse() -> None:
    configure_nature_rc()
    df = pd.read_csv(ST / "SupplementaryTables/FigureS17_dataset_means.csv")
    df["setting"] = df["percentile"].astype(str) + "/" + df["k"].astype(str)
    df["edges_k"] = df["edges"].astype(float) / 1000.0
    lookup = {(r["dataset"], r["setting"]): r for _, r in df.iterrows()}

    settings = ["90/20", "95/20", "98/20", "99/20", "98/10", "98/30"]
    xs = np.array([0.0, 1.0, 2.0, 3.0, 4.25, 5.25])

    panels = [
        ("a", "edges_k", "Training LR edges (×10³)", None),
        ("b", "isolated_spots_percent", "Spots without incoming LR edge (%)", (-2.0, 100.0)),
        ("c", "expression_r", "Expression Pearson r ↑", (0.9925, 0.9995)),
        ("d", "direction_auc", "Response-direction AUC ↑", (0.790, 0.885)),
        ("e", "expression_rmse", "Expression RMSE ↓", (0.027, 0.045)),
        ("f", "neighborhood_rmse", "Neighborhood-contrast RMSE ↓", (0.102, 0.182)),
    ]

    fig = plt.figure(figsize=(15.4, 9.6))
    ds_handles = [
        plt.Line2D([0], [0], marker="o", color=DS_COLORS[ds][1], markerfacecolor=DS_COLORS[ds][0], markersize=5.5, lw=1.1, alpha=0.85, label=DS_NAMES[ds])
        for ds in DATASETS
    ] + [
        plt.Line2D([0], [0], marker="D", color="#1E293B", markerfacecolor=FILL["Spike"], markeredgecolor="#1E293B", markersize=6.8, lw=2.1, label="Mean")
    ]
    fig.legend(handles=ds_handles, loc="upper center", bbox_to_anchor=(0.50, 0.990), ncol=8, frameon=False, fontsize=9.5, columnspacing=1.4)

    panel_specs = []
    col_x = [0.064, 0.398, 0.732]
    row_y = [0.545, 0.085]
    ax_w, ax_h = 0.250, 0.365

    for idx, (ltr, col_key, y_lbl, ylim) in enumerate(panels):
        r_i, c_i = divmod(idx, 3)
        left, bottom = col_x[c_i], row_y[r_i]
        ax = fig.add_axes([left, bottom, ax_w, ax_h])
        panel_specs.append((ltr, left - 0.042, bottom + ax_h + 0.048))
        style_box(ax, grid_axis="y", full_frame=False)

        ax.axvspan(1.82, 2.18, color="#F3EAF8", alpha=0.85, zorder=1)
        ax.axvline(3.62, color="#CBD5E1", linestyle="--", linewidth=0.85, zorder=1)

        mat = np.zeros((7, len(settings)), dtype=float)
        for i, ds in enumerate(DATASETS):
            for j, st in enumerate(settings):
                mat[i, j] = float(lookup[(ds, st)][col_key])
            fc_d, ec_d = DS_COLORS[ds]
            ax.plot(xs[:4], mat[i, :4], color=ec_d, linewidth=1.05, alpha=0.65, marker="o", markersize=4.0, markerfacecolor=fc_d, markeredgecolor=ec_d, zorder=3)
            ax.plot(xs[4:], mat[i, 4:], color=ec_d, linewidth=1.05, alpha=0.65, marker="o", markersize=4.0, markerfacecolor=fc_d, markeredgecolor=ec_d, zorder=3)

        mean_v = mat.mean(axis=0)
        ax.plot(xs[:4], mean_v[:4], color="#1E293B", linewidth=2.15, marker="D", markersize=6.0, markerfacecolor=FILL["Spike"], markeredgecolor="#1E293B", markeredgewidth=1.15, zorder=6)
        ax.plot(xs[4:], mean_v[4:], color="#1E293B", linewidth=2.15, marker="D", markersize=6.0, markerfacecolor=FILL["Spike"], markeredgecolor="#1E293B", markeredgewidth=1.15, zorder=6)

        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.set_xlim(-0.35, 5.60)
        ax.set_xticks(xs)
        ax.set_xticklabels(settings, rotation=28, ha="right", fontsize=8.6)
        for tl in ax.get_xticklabels():
            if tl.get_text() == "98/20":
                tl.set_fontweight("bold")
                tl.set_color("#7E5290")
        ax.set_ylabel(y_lbl, fontsize=9.5)
        if r_i == 1:
            ax.set_xlabel("Activity percentile / spatial neighbors (k)", fontsize=9.2)
        ax.tick_params(labelsize=8.5)

    caption = (
        "**Figure S17 | Input-graph parameter sensitivity across seven datasets.**\n"
        "**a–f**, Per-dataset three-seed trajectories (colored circles) and equal-weight seven-dataset `Mean` trajectories (sky-blue diamonds) across within-spot ligand–receptor (LR) activity percentiles (`90/20`, `95/20`, default `98/20` in the lavender band, `99/20`) and spatial neighbor counts (`98/10`, `98/30`): **a**, directed LR edges in the training graph (`×10`$^3$); **b**, percentage of training source spots with no incoming LR edge before self-loops; **c**, population-mean expression Pearson correlation ($r$); **d**, response-direction AUC; **e**, population-mean expression RMSE; and **f**, neighborhood-contrast RMSE."
    )
    export_and_audit(fig, "FigureS17", 15.4, 9.6, panel_specs, caption)


# ==============================================================================
# 7. Figure S18: Forest Dot-Whisker Strips (Unified Naming with Main Fig 2b & SI)
# ==============================================================================
def build_s18_diverse() -> None:
    configure_nature_rc()
    df = pd.read_csv(DP / "outputs/key_exp2c_state_unbottlenecked_20261130/combined_7dataset_summary.csv")
    lookup = {(r["dataset"], r["method"]): r for _, r in df.iterrows()}

    methods_cfg = [
        ("Spike", "Spike"),
        ("State-Latent8 (Published)", "State (8-dim)"),
        ("State-Unbottlenecked-256", "State (256-dim)"),
        ("State-Native-2058", "State (2,058-dim)"),
        ("State-SetTx-Energy", "State (SetTx)"),
        ("Identity", "Identity"),
        ("Mean-shift", "Mean-shift"),
    ]
    panels = [
        ("a", "moran_r", "Spatial Moran-profile r ↑", (0.0, 1.06)),
        ("b", "tf_w1", "TF-support Wasserstein-1 distance ↓", (-0.01, 0.34)),
        ("c", "tf_cosine", "Population TF-support cosine ↑", (0.58, 1.02)),
        ("d", "response_auc", "Response-direction AUC ↑", (0.26, 0.96)),
        ("e", "response_r", "Response Pearson r ↑", (-0.30, 1.05)),
        ("f", "standardized_response_rmse", "Standardized response RMSE ↓", (0.03, 0.58)),
    ]

    fig = plt.figure(figsize=(15.8, 9.4))
    add_shared_method_legend(
        fig,
        [disp for _, disp in methods_cfg],
        y_anchor=0.990,
        fontsize=9.8,
    )

    panel_specs = []
    col_x = [0.088, 0.414, 0.740]
    row_y = [0.545, 0.080]
    ax_w, ax_h = 0.238, 0.370

    rng = np.random.default_rng(42)
    y_pos = np.arange(len(methods_cfg), dtype=float)[::-1]

    for idx, (ltr, col_key, x_lbl, xlim) in enumerate(panels):
        r_i, c_i = divmod(idx, 3)
        left, bottom = col_x[c_i], row_y[r_i]
        ax = fig.add_axes([left, bottom, ax_w, ax_h])
        panel_specs.append((ltr, left - 0.072 if c_i == 0 else left - 0.048, bottom + ax_h + 0.048))
        style_box(ax, grid_axis="x", full_frame=False)

        spike_vals = [float(lookup[(ds, "Spike")][col_key]) for ds in DATASETS]
        spike_mu = float(np.mean(spike_vals))
        ax.axvline(spike_mu, color=EDGE["Spike"], linestyle="--", linewidth=0.95, alpha=0.80, zorder=2)

        for yi, (m_raw, m_disp) in zip(y_pos, methods_cfg):
            raw_list = [lookup[(ds, m_raw)][col_key] for ds in DATASETS]
            if any(pd.isna(v) or str(v) == "NA" for v in raw_list):
                ax.text(xlim[0] + 0.05 * (xlim[1] - xlim[0]), yi, "NA", va="center", ha="left", fontsize=8.6, color="#666D75")
                continue

            arr = np.array([float(v) for v in raw_list], dtype=float)
            mu = float(np.mean(arr))
            sd = float(np.std(arr, ddof=1))

            jit = rng.uniform(-0.14, 0.14, size=len(arr))
            ax.scatter(arr, yi + jit, s=16, facecolor=FILL[m_disp], edgecolor=EDGE[m_disp], linewidths=0.7, alpha=0.68, zorder=3)
            ax.errorbar(mu, yi, xerr=sd, fmt="none", ecolor="#333333", elinewidth=1.05, capsize=2.8, capthick=0.9, zorder=4)
            ax.scatter(
                mu,
                yi,
                s=76,
                marker="D" if m_disp == "Spike" else "o",
                facecolor=FILL[m_disp],
                edgecolor=EDGE[m_disp],
                linewidths=1.35,
                zorder=5,
            )

        ax.set_xlim(*xlim)
        ax.set_ylim(-0.65, len(methods_cfg) - 0.35)
        ax.set_yticks(y_pos)
        if c_i == 0:
            ax.set_yticklabels([disp for _, disp in methods_cfg], fontsize=8.9)
            for tl in ax.get_yticklabels():
                if tl.get_text() == "Spike":
                    tl.set_fontweight("bold")
                    tl.set_color(EDGE["Spike"])
        else:
            ax.set_yticklabels([])
        ax.set_xlabel(x_lbl, fontsize=9.6)
        ax.tick_params(labelsize=8.6)

    caption = (
        "**Figure S18 | Unbottlenecked State representations across seven datasets.**\n"
        "**a–f**, Comparison of `Spike` (sky-blue diamonds), the compact eight-dimensional `State` head (`State (8-dim)`), a 256-dimensional `State` autoencoder head (`State (256-dim)`), a direct 2,058-dimensional native-embedding shift decoder (`State (2,058-dim)`), and a bidirectional set-Transformer decoder trained with multivariate energy distance (`State (SetTx)`), alongside deterministic `Identity` and `Mean-shift` baselines: **a**, Spatial Moran-profile correlation ($r$); **b**, receptor-conditioned transcription-factor (TF)-support Wasserstein-1 distance; **c**, population TF-support cosine similarity; **d**, response-direction AUC; **e**, gene-wise response Pearson correlation ($r$; `NA` denotes undefined correlation for `Identity`); and **f**, standardized response RMSE. Large markers and whiskers report seven-dataset means $\\pm 1$ s.d.; small dots report individual dataset three-seed means ($n = 7$); vertical dashed lines mark the `Spike` seven-dataset mean."
    )
    export_and_audit(fig, "FigureS18", 15.8, 9.4, panel_specs, caption)


if __name__ == "__main__":
    build_s8_diverse()
    build_s10_diverse()
    build_s12_diverse()
    build_s14_diverse()
    build_s15_diverse()
    build_s17_diverse()
    build_s18_diverse()
