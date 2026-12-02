#!/usr/bin/env python3
"""Build Figure 2 v3 hybrid preview:
- Panels a, b: Original Figure 2 layout & geometries (horizontal bars + SD + dots in a;
               3 horizontal dot-and-whisker strips in b)
- Panels c, d, e: v2 redesigned geometries (ROI + corner zoom-inset Ttr maps in c;
                  shaded-ribbon KDEs + median triangles in d;
                  7-dataset TF-support W1 trajectories + 7-dataset mean strip in e)
Without modifying any official files."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines

from style_common import (
    CMAP_DIV,
    DATASET_LABELS,
    DATASET_ORDER,
    DRUG_OUT,
    DRUG_ROOT,
    METHOD_EDGE,
    METHOD_FILL,
    add_spatial_zoom_inset,
    configure_nature_rc,
    export_and_audit_figure,
    style_box,
)


def main() -> None:
    configure_nature_rc()

    df_bench = pd.read_csv(DRUG_OUT / "manuscript_downstream_update_20261113/benchmark_current_all_metrics.csv")
    df_bench["method_disp"] = df_bench["method"].replace({"spike": "Spike", "state": "State"})

    df_auc = pd.read_csv(DRUG_OUT / "response_direction_audit_20261126/per_unit.csv")
    df_auc = df_auc[df_auc["design"] == "Fig2_same_section"].copy()

    df_b2 = pd.read_csv(DRUG_OUT / "figure2b_spatial_tf_baselines_20261127/plotted_values.csv")

    import sys as _sys
    _sys.path.insert(0, str(DRUG_ROOT))
    _sys.path.insert(0, str(DRUG_OUT / "wt_psapp_figure_update_20261110"))
    from figures.current import prediction_path
    from prepare_values import array as load_pred_array

    df_scgen_upd = pd.read_csv(DRUG_OUT / "manuscript_downstream_update_20261113/spatial_brain_sleep3_updated.csv")
    coords_42 = df_scgen_upd[["spot_id", "x", "y"]].copy()
    spot_ids_42 = coords_42["spot_id"].tolist()

    df_sp_prev = pd.read_csv(DRUG_OUT / "ttr_sgk1_preview_20261124/spatial_spots.csv")
    src_42 = df_sp_prev[
        (df_sp_prev["dataset"] == "brain_sleep3")
        & (df_sp_prev["gene"] == "Ttr")
        & (df_sp_prev["method"] == "Observed source")
    ].set_index("spot_id")

    sp3_frames = []
    f_src = coords_42.copy()
    f_src["method"] = "Source"
    f_src["expression"] = src_42.loc[spot_ids_42, "expression"].to_numpy(dtype=float)
    sp3_frames.append(f_src)

    f_scg = coords_42.copy()
    f_scg["method"] = "scGen"
    f_scg["expression"] = df_scgen_upd["expression"].to_numpy(dtype=float)
    sp3_frames.append(f_scg)

    for raw_m, disp_m in [("spike", "Spike"), ("state", "State"), ("scGPT", "scGPT"), ("CellOT", "CellOT")]:
        seed_vecs = []
        for sd in (41, 42, 43):
            p_obj = load_pred_array(prediction_path(raw_m, "brain_sleep3", sd, 5000))
            genes_arr = [str(g) for g in p_obj["genes"]]
            obs_arr = [str(o) for o in p_obj["obs_names"]]
            g_idx = genes_arr.index("Ttr")
            s_ser = pd.Series(p_obj["X"][:, g_idx], index=obs_arr)
            seed_vecs.append(s_ser.loc[spot_ids_42].to_numpy(dtype=float))
        f_m = coords_42.copy()
        f_m["method"] = disp_m
        f_m["expression"] = np.mean(seed_vecs, axis=0)
        sp3_frames.append(f_m)

    df_sp3 = pd.concat(sp3_frames, ignore_index=True)
    vmax_sp3 = float(df_sp3["expression"].quantile(0.99))

    df_dist = pd.read_csv(DRUG_OUT / "ttr_sgk1_preview_20261124/distribution_spots.csv")

    fig_w, fig_h = 17.0, 13.0
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=350)

    # =========================================================================
    # ROW 1 (y = 0.708 .. 0.955): ORIGINAL Panels a & b
    # =========================================================================
    r1_bot, r1_h = 0.710, 0.242

    # --- Original Panel a: Two Horizontal Pastel Bar + SD + 7-Dataset Dot Subplots ---
    ax_a1 = fig.add_axes([0.052, r1_bot, 0.148, r1_h])
    ax_a2 = fig.add_axes([0.248, r1_bot, 0.148, r1_h])

    m_a_r = ["Spike", "State", "scGen", "scGPT", "CellOT"]
    m_a_rmse = ["Spike", "State", "scGen", "CellOT", "scGPT"]

    for ax_sub, m_order, col, x_lbl, xlims, xticks in [
        (ax_a1, m_a_r, "expression_r", "Pearson r of feature means →", (0.50, 1.03), [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]),
        (ax_a2, m_a_rmse, "expression_rmse", "RMSE of feature means ←", (0.0, 0.56), [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]),
    ]:
        style_box(ax_sub, grid_axis=None, full_frame=False)
        means_all = [float(df_bench[df_bench["method_disp"] == m][col].mean()) for m in m_a_r]
        for ref_v in (min(means_all), max(means_all)):
            ax_sub.axvline(ref_v, color="#7A828A", linestyle="--", linewidth=0.95, zorder=2)

        ys = np.arange(len(m_order))
        for yi, m in enumerate(m_order):
            vals = df_bench[df_bench["method_disp"] == m][col].to_numpy(dtype=float)
            mu = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1))
            ax_sub.barh(yi, mu, height=0.60, facecolor=METHOD_FILL[m], edgecolor="none", zorder=1)
            ax_sub.errorbar(mu, yi, xerr=sd, fmt="none", ecolor="#111111", elinewidth=1.05, capsize=2.8, zorder=5)
            jit = np.linspace(-0.08, 0.08, len(vals))
            ax_sub.scatter(vals, np.full_like(vals, yi) + jit, s=16, facecolor="#7A828A", edgecolor="none", alpha=0.82, zorder=4)

        ax_sub.set_yticks(ys)
        ax_sub.set_yticklabels(m_order, fontsize=9.8)
        ax_sub.invert_yaxis()
        ax_sub.set_xlim(*xlims)
        ax_sub.set_xticks(xticks)
        ax_sub.tick_params(axis="x", labelsize=9.0)
        ax_sub.set_xlabel(x_lbl, fontsize=9.8, labelpad=4)

    # --- Original Panel b: Three Open-Axis Horizontal Dot-and-Whisker Strips ---
    m_b = ["Spike", "State", "scGen", "scGPT", "CellOT", "Identity", "Mean-shift"]
    ax_b1 = fig.add_axes([0.468, r1_bot, 0.128, r1_h])
    ax_b2 = fig.add_axes([0.662, r1_bot, 0.128, r1_h])
    ax_b3 = fig.add_axes([0.854, r1_bot, 0.128, r1_h])

    b_specs = [
        (ax_b1, "auc", "Response-direction AUC", None, (0.0, 1.05), [0.0, 0.5, 1.0]),
        (ax_b2, "moran_r", "Spatial Moran r", "Score →", (0.0, 1.05), [0.0, 0.5, 1.0]),
        (ax_b3, "tf_cosine", "Population TF cosine", None, (0.55, 1.03), [0.6, 0.7, 0.8, 0.9, 1.0]),
    ]
    ys_b = np.arange(len(m_b))
    for ax_sub, m_key, top_title, x_lbl_b, xlims, xticks in b_specs:
        style_box(ax_sub, grid_axis="y", full_frame=False)
        for yi, m in enumerate(m_b):
            if m_key == "auc":
                vals = df_auc[df_auc["method"] == m]["auroc"].to_numpy(dtype=float)
            else:
                vals = df_b2[(df_b2["metric"] == m_key) & (df_b2["method"] == m)]["value"].to_numpy(dtype=float)
            if yi == 0:
                ax_sub.axvline(float(np.mean(vals)), color="#7A828A", linestyle="--", linewidth=0.95, zorder=2)
            mu = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            if sd > 1e-6:
                ax_sub.errorbar(mu, yi, xerr=sd, fmt="none", ecolor="#222222", elinewidth=0.95, capsize=2.5, zorder=4)
            jit = np.linspace(-0.16, 0.16, len(vals))
            ax_sub.scatter(vals, np.full_like(vals, yi) + jit, s=15, facecolor=METHOD_FILL[m], edgecolor="#555555", linewidth=0.45, alpha=0.80, zorder=3)
            ax_sub.scatter([mu], [yi], s=68, facecolor=METHOD_FILL[m], edgecolor="#111111", linewidth=1.15, zorder=6)

        ax_sub.set_yticks(ys_b)
        ax_sub.set_yticklabels(m_b, fontsize=9.2)
        ax_sub.invert_yaxis()
        ax_sub.set_xlim(*xlims)
        ax_sub.set_xticks(xticks)
        ax_sub.tick_params(axis="x", labelsize=8.8)
        ax_sub.set_title(top_title, fontsize=10.4, pad=6, color="#111111")
        if x_lbl_b:
            ax_sub.set_xlabel(x_lbl_b, fontsize=9.5, labelpad=3)

    # =========================================================================
    # ROW 2 (y = 0.398 .. 0.606): v2 Panel c — 6-Method Spatial Ttr Maps + Right Vertical Colorbar
    # =========================================================================
    r2_bot, r2_h = 0.396, 0.208
    m_c = ["Source", "Spike", "State", "scGPT", "scGen", "CellOT"]
    c_w = 0.137
    c_gap = 0.0145
    c_left0 = 0.028

    roi_c = (2920.0, 3920.0, 960.0, 1920.0)
    x_min_c, x_max_c = float(coords_42["x"].min()), float(coords_42["x"].max())
    y_min_c, y_max_c = float(coords_42["y"].min()), float(coords_42["y"].max())

    im_c = None
    for idx_c, m in enumerate(m_c):
        ax_c = fig.add_axes([c_left0 + idx_c * (c_w + c_gap), r2_bot, c_w, r2_h])
        style_box(ax_c, grid_axis=None, full_frame=True)
        ax_c.set_facecolor("#FAFBFD")
        sub_c = df_sp3[df_sp3["method"] == m]
        im_c = ax_c.scatter(
            sub_c["x"], sub_c["y"],
            c=sub_c["expression"],
            s=7.0, cmap=CMAP_DIV, vmin=0.0, vmax=vmax_sp3,
            edgecolors="none", zorder=3,
        )
        ax_c.set_xlim(x_min_c - 140, x_max_c + 760)
        ax_c.set_ylim(y_max_c + 680, y_min_c - 140)
        ax_c.set_xticks([])
        ax_c.set_yticks([])
        ax_c.set_title(
            m,
            fontsize=10.6,
            fontweight="bold" if m == "Spike" else "normal",
            color=METHOD_EDGE["Spike"] if m == "Spike" else "#181818",
            pad=4,
        )
        add_spatial_zoom_inset(
            fig,
            ax_c,
            sub_c["x"].to_numpy(),
            sub_c["y"].to_numpy(),
            sub_c["expression"].to_numpy(),
            roi_bounds=roi_c,
            inset_frac=(0.60, 0.03, 0.37, 0.39),
            cmap=CMAP_DIV,
            vmin=0.0,
            vmax=vmax_sp3,
            s_zoom=15.0,
            invert_y=True,
        )

    ax_cb_c = fig.add_axes([0.934, r2_bot + 0.020, 0.0085, r2_h - 0.040])
    cb_c = fig.colorbar(im_c, cax=ax_cb_c, orientation="vertical")
    cb_c.set_ticks([0.0, 2.0, 4.0, 6.0])
    cb_c.outline.set_visible(False)
    cb_c.ax.tick_params(labelsize=8.8, length=2.0, pad=1.8)
    cb_c.set_label("Ttr expression (log1p CPM10k)", fontsize=9.4, labelpad=3)

    # =========================================================================
    # ROW 3 (y = 0.068 .. 0.290): v2 Panels d & e
    # =========================================================================
    r3_bot, r3_h = 0.068, 0.222

    # --- v2 Panel d: Shaded Ribbon KDE Profiles + Top Median Triangles ---
    ax_d1 = fig.add_axes([0.056, r3_bot, 0.205, r3_h])
    ax_d2 = fig.add_axes([0.288, r3_bot, 0.205, r3_h], sharey=ax_d1)

    kde_specs = [
        ("Observed source", "Control", "#666D75", None, "--", 1.55, 4),
        ("Observed target", "Treated", "#1D3557", "#1D3557", "-", 2.15, 7),
        ("Spike", "Spike", METHOD_EDGE["Spike"], METHOD_FILL["Spike"], "-", 2.20, 8),
        ("State", "State", METHOD_EDGE["State"], None, "-", 1.30, 3),
        ("scGPT", "scGPT", METHOD_EDGE["scGPT"], None, "-", 1.30, 3),
        ("scGen", "scGen", METHOD_EDGE["scGen"], None, "-", 1.30, 3),
        ("CellOT", "CellOT", METHOD_EDGE["CellOT"], None, "-", 1.30, 3),
    ]

    for g_idx, (ax_sub, gene_name, xmax_g) in enumerate([(ax_d1, "Sgk1", 5.6), (ax_d2, "Ttr", 11.0)]):
        style_box(ax_sub, grid_axis="both", full_frame=False)
        xs = np.linspace(0.0, xmax_g, 320)
        sub_g = df_dist[df_dist["gene"] == gene_name]
        for raw_m, disp_m, lcol, fcol, ls, lw, zo in kde_specs:
            pos_vals = sub_g[sub_g["method"] == raw_m]["expression"].to_numpy(dtype=float)
            pos_vals = pos_vals[pos_vals > 0]
            if len(pos_vals) < 3 or np.std(pos_vals) < 1e-5:
                continue
            kde = gaussian_kde(pos_vals, bw_method="scott")
            ys_k = kde(xs)
            ys_k = ys_k / max(float(ys_k.max()), 1e-12)
            if fcol is not None:
                alpha_f = 0.09 if disp_m == "Treated" else 0.34
                ax_sub.fill_between(xs, 0.0, ys_k, color=fcol, alpha=alpha_f, zorder=zo - 1)
            ax_sub.plot(xs, ys_k, color=lcol, linestyle=ls, linewidth=lw, label=disp_m, zorder=zo)
            if disp_m in ("Control", "Treated", "Spike"):
                med_v = float(np.median(pos_vals))
                ax_sub.scatter(
                    [med_v], [1.055],
                    marker="v", s=34,
                    facecolor=METHOD_FILL["Spike"] if disp_m == "Spike" else lcol,
                    edgecolor="#111111" if disp_m == "Spike" else lcol,
                    linewidth=0.8, zorder=9,
                )

        ax_sub.set_xlim(0.0, xmax_g)
        ax_sub.set_ylim(0.0, 1.11)
        ax_sub.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
        ax_sub.tick_params(labelsize=9.4)
        ax_sub.set_title(gene_name, fontsize=11.0, fontstyle="italic", fontweight="bold", pad=5)
        ax_sub.set_xlabel("Expression (log1p CPM10k)", fontsize=10.0, labelpad=4)
        if g_idx == 0:
            ax_sub.set_ylabel("Peak-scaled density", fontsize=10.4)
        else:
            plt.setp(ax_sub.get_yticklabels(), visible=False)

    d_leg_handles = [
        mlines.Line2D([], [], color="#666D75", linestyle="--", linewidth=1.6, label="Control"),
        mlines.Line2D([], [], color="#1D3557", linestyle="-", linewidth=2.1, label="Treated"),
        mlines.Line2D([], [], color=METHOD_EDGE["Spike"], linestyle="-", linewidth=2.1, label="Spike"),
        mlines.Line2D([], [], color=METHOD_EDGE["State"], linestyle="-", linewidth=1.35, label="State"),
        mlines.Line2D([], [], color=METHOD_EDGE["scGPT"], linestyle="-", linewidth=1.35, label="scGPT"),
        mlines.Line2D([], [], color=METHOD_EDGE["scGen"], linestyle="-", linewidth=1.35, label="scGen"),
        mlines.Line2D([], [], color=METHOD_EDGE["CellOT"], linestyle="-", linewidth=1.35, label="CellOT"),
    ]
    ax_d2.legend(handles=d_leg_handles, loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="none", framealpha=0.85, fontsize=8.2, handlelength=1.5, labelspacing=0.25)

    # --- v2 Panel e: 7-Dataset Trajectory Curves + Slim Mean Summary Strip ---
    ax_e1 = fig.add_axes([0.568, r3_bot, 0.268, r3_h])
    ax_e2 = fig.add_axes([0.858, r3_bot, 0.122, r3_h], sharey=ax_e1)

    m_e = ["Spike", "scGen", "CellOT", "scGPT", "State"]
    mk_e = {"Spike": "o", "scGen": "^", "CellOT": "D", "scGPT": "s", "State": "v"}
    ls_e = {"Spike": "-", "scGen": "-", "CellOT": "--", "scGPT": "-", "State": "-."}

    style_box(ax_e1, grid_axis="both", full_frame=False)
    xs_ds = np.arange(len(DATASET_ORDER))
    ax_e1.axhspan(0.0, 0.025, color=METHOD_FILL["Spike"], alpha=0.22, zorder=1)

    e_handles = []
    for m in m_e:
        sub_m = df_bench[df_bench["method_disp"] == m].set_index("dataset")
        ys_w1 = np.array([float(sub_m.loc[ds, "w1"]) for ds in DATASET_ORDER], dtype=float)
        (ln_e,) = ax_e1.plot(
            xs_ds, ys_w1,
            color=METHOD_EDGE[m],
            linestyle=ls_e[m],
            linewidth=2.3 if m == "Spike" else 1.45,
            marker=mk_e[m],
            markersize=6.4 if m == "Spike" else 5.0,
            markerfacecolor=METHOD_FILL[m],
            markeredgecolor=METHOD_EDGE[m],
            markeredgewidth=0.95,
            label=m,
            zorder=7 if m == "Spike" else 4,
        )
        e_handles.append(ln_e)

    ax_e1.set_xticks(xs_ds)
    ax_e1.set_xticklabels([DATASET_LABELS[d] for d in DATASET_ORDER], fontsize=9.2, rotation=26, ha="right")
    ax_e1.set_xlim(-0.35, len(DATASET_ORDER) - 0.65)
    ax_e1.set_ylim(-0.01, 0.355)
    ax_e1.set_yticks([0.0, 0.1, 0.2, 0.3])
    ax_e1.set_ylabel("Mean TF-support W1 ↓", fontsize=10.6)
    ax_e1.tick_params(axis="y", labelsize=9.5)
    ax_e1.legend(
        handles=e_handles,
        loc="lower center",
        bbox_to_anchor=(0.74, 1.02),
        ncol=5,
        frameon=False,
        fontsize=8.6,
        handlelength=1.4,
        columnspacing=0.9,
    )

    style_box(ax_e2, grid_axis="y", full_frame=False)
    for i, m in enumerate(m_e):
        vals = df_bench[df_bench["method_disp"] == m]["w1"].to_numpy(dtype=float)
        mu = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1))
        ax_e2.bar(i, mu, width=0.70, facecolor=METHOD_FILL[m], edgecolor=METHOD_EDGE[m], linewidth=0.95, zorder=3)
        ax_e2.errorbar(i, mu, yerr=sd, fmt="none", ecolor="#222222", elinewidth=0.85, capsize=2.0, zorder=5)
        ax_e2.scatter(np.full_like(vals, i), vals, s=11, color="#222222", alpha=0.65, zorder=4)
    ax_e2.set_xlim(-0.65, len(m_e) - 0.35)
    ax_e2.set_xticks([])
    plt.setp(ax_e2.get_yticklabels(), visible=False)
    ax_e2.set_title("7-dataset mean", fontsize=9.6, pad=4, color="#181818")

    label_specs = [
        ("a", 0.008, 0.978),
        ("b", 0.415, 0.978),
        ("c", 0.008, 0.632),
        ("d", 0.008, 0.316),
        ("e", 0.518, 0.316),
    ]

    caption_md = """# Figure 2 | Multi-dataset perturbation benchmark and spatial structure preservation across seven Visium cohorts

**a**, Pearson correlation (`r`, left, higher is better) and root-mean-square error (`RMSE`, right, lower is better) of predicted per-gene population means across seven unpaired spatial perturbation datasets (`n = 7` datasets: `RHY 1–4`, `WT`, `SHH`, and `PSAPP`; `5,000` genes; `split_seed = 42`; 3-seed average per dataset for `Spike`, `State`, `scGen`, `scGPT`, and `CellOT`; horizontal bars and error bars denote `mean ± 1 s.d.`, gray points show individual datasets, and vertical dashed lines mark the lowest and highest method means). **b**, Perturbation response-direction `AUC` (left), per-gene spatial `Moran r` (middle), and population transcription-factor (`TF`) profile cosine similarity (right) across all seven methods including `Identity` (`x`) and `Mean-shift` (`x + Δμ`); large circles and whiskers show `mean ± 1 s.d.` across the seven datasets, with vertical dashed lines marking the `Spike` mean. **c**, Held-out spatial expression (`log1p CPM10k`) of the choroid-plexus marker *Ttr* in `RHY 3` (`n = 505` source test spots) comparing `Source`, `Spike`, `State`, `scGPT`, `scGen`, and `CellOT`; each panel includes a black region-of-interest (`ROI`) frame and a magnified bottom-right inset highlighting niche boundary preservation. **d**, Peak-scaled positive-expression kernel density curves for *Sgk1* (left) and *Ttr* (right) in `RHY 1`, comparing `Control` (dashed gray), `Treated` (dark navy), `Spike` (shaded pastel blue), and baseline methods; inverted triangles along the top mark group medians. **e**, Distributional 1-Wasserstein (`W1`) distance of inferred `TF`-support profiles (`lower is better`) across the seven datasets (`left`, multi-dataset trajectory profiles with `Spike` near-zero band) and corresponding 7-dataset `mean ± 1 s.d.` summary columns (`right`: `Spike` `0.011`, `scGen` `0.036`, `CellOT` `0.098`, `scGPT` `0.197`, `State` `0.222`).
"""

    audit_path = export_and_audit_figure(
        fig=fig,
        fig_w=fig_w,
        fig_h=fig_h,
        stem_name="Figure2_benchmark",
        diagram_id="Figure2_benchmark_v3",
        diagram_title="Figure 2 Benchmark v3",
        label_specs=label_specs,
        caption_markdown=caption_md,
    )
    print(f"Figure 2 v3 complete -> {audit_path}")


if __name__ == "__main__":
    main()
