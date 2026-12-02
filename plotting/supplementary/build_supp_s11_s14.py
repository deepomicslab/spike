from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nature_supp_common import (
    CMAP_PASTEL_BLUE,
    CMAP_PASTEL_PLUM,
    CMAP_PASTEL_TEAL,
    DATASETS,
    DP,
    DS_COLORS,
    DS_NAMES,
    EDGE,
    FILL,
    ST,
    add_shared_method_legend,
    configure_nature_rc,
    export_and_audit,
    style_box,
)


def _sub_cmap(cmap, lo: float = 0.12, hi: float = 0.96):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("sub", cmap(np.linspace(lo, hi, 128)))


def _load_s11_data():
    df11 = pd.read_csv(DP / "outputs/manuscript_completion_no_figure5_20261113/S8_lr_per_seed.csv")
    out = {}
    for ds in DATASETS:
        g = (
            df11[df11["dataset"] == ds]
            .groupby("pair", sort=False)
            .agg(tx=("target_r", "first"), py=("prediction_r", "mean"), sd=("prediction_r", "std"))
            .reset_index()
        )
        mae = float(np.mean(np.abs(g["py"] - g["tx"])))
        z_mae = float(np.mean(np.abs(g["tx"])))
        r_val = float(pearsonr(g["tx"], g["py"])[0])
        out[ds] = (g, r_val, mae, z_mae)
    return out


def build_s11() -> None:
    configure_nature_rc()
    s11_data = _load_s11_data()

    fig = plt.figure(figsize=(14.6, 7.6))
    panel_specs = []
    col_x = [0.062, 0.302, 0.542, 0.782]
    row_y = [0.555, 0.105]
    ax_w, ax_h = 0.185, 0.345

    for idx, ds in enumerate(DATASETS):
        r_i, c_i = divmod(idx, 4)
        left, bottom = col_x[c_i], row_y[r_i]
        ax = fig.add_axes([left, bottom, ax_w, ax_h])
        ltr = chr(ord("a") + idx)
        panel_specs.append((ltr, left - 0.036, bottom + ax_h + 0.058))

        style_box(ax, grid_axis=None, full_frame=False)
        ax.axhline(0.0, color="#E2E8F0", linewidth=0.75, zorder=1)
        ax.axvline(0.0, color="#E2E8F0", linewidth=0.75, zorder=1)
        ax.plot([-0.6, 0.6], [-0.6, 0.6], color="#666D75", linestyle="--", linewidth=0.95, zorder=2)

        g, r_val, _, _ = s11_data[ds]
        ax.errorbar(
            g["tx"],
            g["py"],
            yerr=g["sd"],
            fmt="none",
            ecolor=EDGE["Spike"],
            elinewidth=1.0,
            capsize=2.2,
            capthick=0.85,
            alpha=0.80,
            zorder=3,
        )
        ax.scatter(
            g["tx"],
            g["py"],
            s=46,
            facecolor=FILL["Spike"],
            edgecolor=EDGE["Spike"],
            linewidths=1.1,
            zorder=4,
        )

        ax.set_xlim(-0.6, 0.6)
        ax.set_ylim(-0.6, 0.6)
        ax.set_xticks([-0.6, -0.3, 0.0, 0.3, 0.6])
        ax.set_yticks([-0.6, -0.3, 0.0, 0.3, 0.6])
        ax.tick_params(labelsize=8.6)
        if c_i == 0:
            ax.set_ylabel("Predicted Pearson r", fontsize=9.5)
        if r_i == 1 or idx == 3:
            ax.set_xlabel("Observed-target Pearson r", fontsize=9.3)
        ax.set_title(f"{DS_NAMES[ds]}  (r = {r_val:.2f})", fontsize=10.0, fontweight="bold", pad=6)

    # Panel h: Cleveland paired dumbbell plot of Mean Absolute Error (Spike vs Zero)
    left_h, bottom_h = col_x[3], row_y[1]
    ax_err = fig.add_axes([left_h + 0.012, bottom_h, ax_w - 0.005, ax_h])
    panel_specs.append(("h", left_h - 0.036, bottom_h + ax_h + 0.058))
    style_box(ax_err, grid_axis="x", full_frame=False)

    y_pos = np.arange(len(DATASETS), dtype=float)[::-1]
    for yi, ds in zip(y_pos, DATASETS):
        _, _, mae, z_mae = s11_data[ds]
        ax_err.plot([mae, z_mae], [yi, yi], color="#94A3B8", linewidth=1.6, zorder=2)
        ax_err.scatter(z_mae, yi, s=48, facecolor=FILL["Zero"], edgecolor=EDGE["Zero"], linewidths=1.05, zorder=4)
        ax_err.scatter(mae, yi, s=52, facecolor=FILL["Spike"], edgecolor=EDGE["Spike"], linewidths=1.15, zorder=5)
        ax_err.text(max(mae - 0.012, 0.002), yi, f"{mae:.3f}", ha="right", va="center", fontsize=7.8, color=EDGE["Spike"], fontweight="bold")
        ax_err.text(z_mae + 0.010, yi, f"{z_mae:.3f}", ha="left", va="center", fontsize=7.8, color="#475569")

    ax_err.set_xlim(-0.06, 0.39)
    ax_err.set_xticks([0.0, 0.1, 0.2, 0.3])
    ax_err.set_ylim(-0.65, len(DATASETS) - 0.35)
    ax_err.set_yticks(y_pos)
    ax_err.set_yticklabels([DS_NAMES[d] for d in DATASETS], fontsize=8.5)
    ax_err.set_xlabel("Mean absolute error ↓", fontsize=9.3)
    ax_err.tick_params(labelsize=8.5)

    leg_h = [
        plt.Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=FILL["Spike"], markeredgecolor=EDGE["Spike"], markersize=6.8, label="Spike"),
        plt.Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=FILL["Zero"], markeredgecolor=EDGE["Zero"], markersize=6.8, label="Zero"),
    ]
    ax_err.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.50, 1.15), ncol=2, frameon=False, fontsize=8.8, columnspacing=1.0)

    caption = (
        "**Figure S11 | Agreement between observed-target and Spike-predicted ligand–receptor spatial correlations.**\n"
        "**a–g**, Parity comparisons of observed-target versus three-seed mean `Spike`-predicted spatial ligand–receptor (LR) Pearson correlations ($r$) across ten selected LR pairs per dataset in **a**, `RHY 1`; **b**, `RHY 2`; **c**, `RHY 3`; **d**, `RHY 4`; **e**, `WT`; **f**, `SHH`; and **g**, `PSAPP` (sky-blue circles and vertical whiskers, three-seed means $\\pm 1$ s.d.; dashed diagonal, equality; panel header reports Pearson $r$ across the ten LR pairs).\n"
        "**h**, Paired mean absolute error (MAE) between `Spike` (sky-blue circles) and a zero-correlation baseline (`Zero`, silver-gray circles) across datasets `RHY 1` through `PSAPP`."
    )
    export_and_audit(fig, "FigureS11", 14.6, 7.6, panel_specs, caption)


def build_s12() -> None:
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

    fig = plt.figure(figsize=(14.6, 9.4))
    panel_specs = [
        ("a", 0.016, 0.960),
        ("b", 0.545, 0.960),
        ("c", 0.016, 0.455),
        ("d", 0.545, 0.455),
    ]

    # Panel a: Crossover curves of Response Pearson r across lambda_res = 0, 0.01, 0.1
    ax_a = fig.add_axes([0.070, 0.545, 0.395, 0.390])
    style_box(ax_a, grid_axis="y", full_frame=False)
    ax_a.axvspan(0.90, 1.10, color="#F3EAF8", alpha=0.85, zorder=1)
    ax_a.axvline(1.0, color="#7E5290", linestyle="--", linewidth=0.95, zorder=2)
    ax_a.text(1.0, 0.980, "Default", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#7E5290")

    xs = np.array([0.0, 1.0, 2.0])
    end_labels = []
    for ds in DATASETS:
        g = all_reg[all_reg["dataset"] == ds].groupby("regularization")["response_Pearson"].agg(["mean", "std"]).reindex(regs)
        m = g["mean"].to_numpy(float)
        sd = g["std"].to_numpy(float)
        fc, ec = DS_COLORS[ds]
        ax_a.errorbar(xs, m, yerr=sd, fmt="none", ecolor=ec, elinewidth=0.95, capsize=2.4, capthick=0.85, zorder=3)
        ax_a.plot(xs, m, color=ec, linewidth=1.65, marker="o", markersize=5.8, markerfacecolor=fc, markeredgecolor=ec, markeredgewidth=1.05, zorder=4)
        end_labels.append((float(m[-1]), DS_NAMES[ds], ec))

    # De-collide right-hand dataset labels cleanly
    end_labels.sort(key=lambda t: t[0])
    adj_y = [t[0] for t in end_labels]
    min_gap = 0.0068
    for k in range(1, len(adj_y)):
        if adj_y[k] - adj_y[k - 1] < min_gap:
            adj_y[k] = adj_y[k - 1] + min_gap
    for (orig_y, d_lbl, ec), ay in zip(end_labels, adj_y):
        ax_a.plot([2.03, 2.16], [orig_y, ay], color=ec, linewidth=0.75, clip_on=False)
        ax_a.text(2.19, ay, d_lbl, ha="left", va="center", fontsize=8.6, fontweight="bold", color=ec, clip_on=False)

    ax_a.set_xlim(-0.18, 2.18)
    ax_a.set_ylim(0.855, 0.982)
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(reg_labels, fontsize=9.4)
    ax_a.set_xlabel("Residual regularization weight ($\\lambda_{\\mathrm{res}}$)", fontsize=9.8)
    ax_a.set_ylabel("Response Pearson r ↑", fontsize=9.8)
    ax_a.tick_params(labelsize=9.0)

    # Panels b, c, d: Borderless soft-pastel matrices
    mat_specs = [
        ("b", 0.605, 0.548, "RMSE", "Expression RMSE ↓", ".3f", CMAP_PASTEL_PLUM),
        ("c", 0.080, 0.058, "validation_objective", "Validation loss ↓", ".3f", CMAP_PASTEL_BLUE),
        ("d", 0.605, 0.058, "selected_step", "Selected training update", ".0f", CMAP_PASTEL_TEAL),
    ]
    for _, left, bottom, col_key, title, fmt, cmap in mat_specs:
        ax = fig.add_axes([left, bottom + 0.068, 0.340, 0.325])
        mat = np.zeros((len(DATASETS), 3), dtype=float)
        for i, ds in enumerate(DATASETS):
            means = all_reg[all_reg["dataset"] == ds].groupby("regularization")[col_key].mean().reindex(regs)
            mat[i, :] = means.to_numpy(float)

        vmin, vmax = float(mat.min()), float(mat.max())
        span = max(vmax - vmin, 1e-9)
        for i in range(len(DATASETS)):
            yc = len(DATASETS) - 1 - i
            for j in range(3):
                val = mat[i, j]
                q = (val - vmin) / span
                fc = cmap(0.12 + 0.85 * q)
                ax.add_patch(
                    mpatches.Rectangle((j - 0.47, yc - 0.46), 0.94, 0.92, facecolor=fc, edgecolor="#FFFFFF", linewidth=0.95)
                )
                txt = f"{int(round(val))}" if fmt == ".0f" else format(val, fmt)
                ax.text(
                    j,
                    yc,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=9.2,
                    fontweight="bold" if j == 1 else "normal",
                    color="#111111",
                )

        ax.set_xlim(-0.50, 2.50)
        ax.set_ylim(-0.52, len(DATASETS) - 0.48)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_yticks(np.arange(len(DATASETS))[::-1])
        ax.set_yticklabels([DS_NAMES[d] for d in DATASETS], fontsize=9.4)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(reg_labels, fontsize=9.5)
        for tl in ax.get_xticklabels():
            if tl.get_text() == "0.01":
                tl.set_fontweight("bold")
                tl.set_color("#7E5290")
        ax.set_xlabel("$\\lambda_{\\mathrm{res}}$", fontsize=9.6, labelpad=2)
        ax.tick_params(length=2.2, width=0.6)
        ax.set_title(title, fontsize=10.4, fontweight="bold", pad=7)

        cax = fig.add_axes([left + 0.045, bottom, 0.250, 0.012])
        sm = plt.cm.ScalarMappable(cmap=_sub_cmap(cmap), norm=plt.Normalize(vmin=vmin, vmax=vmax))
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=7.8, width=0.55, length=2.0)

    caption = (
        "**Figure S12 | Sensitivity to residual regularization weight and validation checkpoint diagnostics across seven datasets.**\n"
        "**a**, Gene-wise response Pearson correlation ($r$, means $\\pm 1$ s.d. across training seeds 41–43) across residual regularization weights $\\lambda_{\\mathrm{res}} \\in \\{0, 0.01, 0.1\\}$ at fixed graph architecture (shaded lavender band and dashed line mark the default $\\lambda_{\\mathrm{res}} = 0.01$).\n"
        "**b**, Three-seed mean population-mean expression root mean squared error (RMSE).\n"
        "**c**, Unpenalized validation loss at the selected checkpoint.\n"
        "**d**, Mean selected Adam training update across seeds 41–43 (bold middle column highlights default $\\lambda_{\\mathrm{res}} = 0.01$)."
    )
    export_and_audit(fig, "FigureS12", 14.6, 9.4, panel_specs, caption)


def build_s13() -> None:
    configure_nature_rc()
    v_r = json.loads((DP / "outputs/manuscript_numeric_update_20261113/FigureS12.png_verification.json").read_text())["values"]
    v_rmse = json.loads((DP / "outputs/manuscript_numeric_update_20261113/FigureS13.png_verification.json").read_text())["values"]
    v_resp = json.loads((DP / "outputs/manuscript_numeric_update_20261113/FigureS14.png_verification.json").read_text())["values"]

    methods = ["Spike", "State", "scGen", "scGPT", "CellOT"]
    counts = [1000, 2000, 5000, 10000]
    x_idx = np.arange(len(counts), dtype=float)

    fig = plt.figure(figsize=(16.6, 9.8))
    add_shared_method_legend(fig, methods, y_anchor=0.990, fontsize=10.8)

    rows_cfg = [
        ("a", v_r, "Expression Pearson r ↑", 0.675),
        ("b", v_rmse, "Expression RMSE ↓", 0.365),
        ("c", v_resp, "Response Pearson r ↑", 0.055),
    ]
    panel_specs = []
    left0 = 0.056
    col_step = 0.134
    ax_w, ax_h = 0.106, 0.235

    for r_i, (ltr, vals_list, y_lbl, bottom) in enumerate(rows_cfg):
        panel_specs.append((ltr, 0.010, bottom + ax_h + 0.046))
        lookup = {(r["dataset"], r["method"], int(r["gene_count"])): (r["mean"], r["seed_sd"]) for r in vals_list}

        for c_i, ds in enumerate(DATASETS):
            left = left0 + c_i * col_step
            ax = fig.add_axes([left, bottom, ax_w, ax_h])
            style_box(ax, grid_axis="both", full_frame=False)

            # Plot comparators first, Spike on top
            for m in ["CellOT", "scGPT", "scGen", "State", "Spike"]:
                xs_valid, mus, sds = [], [], []
                for xi, cnt in zip(x_idx, counts):
                    mu, sd = lookup[(ds, m, cnt)]
                    if mu is not None:
                        xs_valid.append(xi)
                        mus.append(float(mu))
                        sds.append(float(sd or 0.0))
                if not xs_valid:
                    continue
                xs_arr = np.array(xs_valid)
                mu_arr = np.array(mus)
                sd_arr = np.array(sds)
                ax.fill_between(
                    xs_arr,
                    mu_arr - sd_arr,
                    mu_arr + sd_arr,
                    color=FILL[m],
                    alpha=0.28 if m != "Spike" else 0.38,
                    linewidth=0.0,
                    zorder=2 if m != "Spike" else 4,
                )
                ax.plot(
                    xs_arr,
                    mu_arr,
                    color=EDGE[m],
                    linewidth=1.85 if m == "Spike" else 1.25,
                    marker="D" if m == "Spike" else "o",
                    markersize=4.5 if m == "Spike" else 3.8,
                    markerfacecolor=FILL[m],
                    markeredgecolor=EDGE[m],
                    markeredgewidth=0.95,
                    zorder=6 if m == "Spike" else 3,
                )

            ax.set_xlim(-0.22, 3.22)
            ax.set_xticks(x_idx)
            ax.set_xticklabels(["1,000", "2,000", "5,000", "10,000"], rotation=26, ha="right", fontsize=7.6)
            ax.tick_params(labelsize=7.8, length=2.3, width=0.6)
            if r_i == 0:
                ax.set_title(DS_NAMES[ds], fontsize=10.0, fontweight="bold", pad=6)
            if c_i == 0:
                ax.set_ylabel(y_lbl, fontsize=9.4)
            if r_i == 2:
                ax.set_xlabel("Number of input genes", fontsize=8.3)

    caption = (
        "**Figure S13 | Per-dataset prediction trajectories across input gene-set sizes.**\n"
        "**a–c**, Scaling curves across `1,000` (`1k`), `2,000` (`2k`), `5,000` (`5k`), and `10,000` (`10k`) input genes on identical held-out populations across `RHY 1–4`, `WT`, `SHH`, and `PSAPP` for `Spike` (sky-blue diamonds), `State` (sage-green circles), `scGen` (lavender circles), `scGPT` (apricot circles), and `CellOT` (buttercup circles) showing **a**, population-mean expression Pearson correlation ($r$); **b**, population-mean expression root mean squared error (RMSE); and **c**, gene-wise response Pearson correlation ($r$). Solid lines and shaded ribbons denote means $\\pm 1$ s.d. across training seeds 41–43; missing `scGen` `PSAPP` `10k` runs are not imputed."
    )
    export_and_audit(fig, "FigureS13", 16.6, 9.8, panel_specs, caption)


def build_s14() -> None:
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
    panels = [
        ("a", "standardized_response_rmse", "Standardized response RMSE ↓", CMAP_PASTEL_BLUE, 0.545),
        ("b", "standardized_contrast_rmse", "Standardized neighborhood RMSE ↓", CMAP_PASTEL_PLUM, 0.065),
    ]

    fig = plt.figure(figsize=(10.8, 8.6))
    panel_specs = []
    left, ax_w, ax_h = 0.145, 0.720, 0.375

    for ltr, col_key, title, cmap, bottom in panels:
        ax = fig.add_axes([left, bottom, ax_w, ax_h])
        panel_specs.append((ltr, 0.025, bottom + ax_h + 0.058))

        mat = np.zeros((8, 4), dtype=float)
        for i, ds in enumerate(DATASETS):
            for j, (v_key, _) in enumerate(arms):
                mat[i, j] = float(lookup[(ds, v_key)][col_key])
        mat[7, :] = mat[:7, :].mean(axis=0)

        vmin, vmax = float(mat.min()), float(mat.max())
        span = max(vmax - vmin, 1e-9)

        for i in range(8):
            yc = 7 - i - (0.24 if i == 7 else 0.0)
            for j in range(4):
                val = mat[i, j]
                q = (val - vmin) / span
                fc = cmap(0.12 + 0.85 * q)
                ax.add_patch(
                    mpatches.Rectangle((j - 0.48, yc - 0.46), 0.96, 0.92, facecolor=fc, edgecolor="#FFFFFF", linewidth=1.0)
                )
                ax.text(
                    j,
                    yc,
                    f"{val:.4f}",
                    ha="center",
                    va="center",
                    fontsize=9.4,
                    fontweight="bold" if (i == 7 or j == 0) else "normal",
                    color="#111111",
                )

        ax.plot([-0.48, 3.48], [0.38, 0.38], color="#94A3B8", linewidth=0.80, clip_on=False)
        ax.set_xlim(-0.50, 3.50)
        ax.set_ylim(-0.74, 7.50)
        for s in ax.spines.values():
            s.set_visible(False)

        ax.set_yticks([7 - i - (0.24 if i == 7 else 0.0) for i in range(8)])
        ax.set_yticklabels([DS_NAMES[d] for d in DATASETS] + ["Mean"], fontsize=9.6)
        for tl in ax.get_yticklabels():
            if tl.get_text() == "Mean":
                tl.set_fontweight("bold")
        ax.xaxis.tick_top()
        ax.set_xticks(range(4))
        ax.set_xticklabels([lbl for _, lbl in arms], fontsize=9.6)
        for tl in ax.get_xticklabels():
            if tl.get_text() == "Graph + contrast":
                tl.set_fontweight("bold")
                tl.set_color(EDGE["Spike"])
        ax.tick_params(length=0, pad=5)
        ax.set_title(title, fontsize=10.6, fontweight="bold", pad=22)

        cax = fig.add_axes([left + ax_w + 0.015, bottom + 0.04, 0.012, ax_h - 0.08])
        sm = plt.cm.ScalarMappable(cmap=_sub_cmap(cmap), norm=plt.Normalize(vmin=vmin, vmax=vmax))
        cb = fig.colorbar(sm, cax=cax)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=8.2, width=0.6, length=2.2)

    caption = (
        "**Figure S14 | Two-by-two factorial dissection of graph message passing and neighborhood-contrast training.**\n"
        "**a**, Standardized population-response root mean squared error (RMSE, lower is better) across seven datasets for models trained with both components (`Graph + contrast`), neighborhood-contrast supervision alone (`Contrast only`), graph message passing alone (`Graph only`), or neither component (`Neither`), all under shared population-mean and residual losses and identical neighborhood-inclusive validation checkpoint selection.\n"
        "**b**, Standardized neighborhood-contrast RMSE across the same four factorial arms (dataset rows report three-seed means across seeds 41–43 over eligible outcome genes; bottom bold `Mean` row gives the unweighted seven-dataset average)."
    )
    export_and_audit(fig, "FigureS14", 10.8, 8.6, panel_specs, caption)


if __name__ == "__main__":
    build_s11()
    build_s12()
    build_s13()
    build_s14()
