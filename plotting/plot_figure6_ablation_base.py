#!/usr/bin/env python3
r"""Build Figure 5 v3 hybrid preview:
- Panels a, b, c, d: Original Figure 5 Row-1 geometries & colors (horizontal boxplot in a;
                     horizontal paired bars Full vs Input-skip in b;
                     horizontal paired bars + dots Uniform vs Distance in c;
                     horizontal neighborhood RMSE reduction bars + Mean bar in d)
- Panels e, f, g, h: v2 redesigned geometries (ROI + corner zoom-inset Map1b quartet in e;
                     ROI + corner zoom-inset HVG\SVG vs SVG\HVG quartet in f;
                     unified paired 7-dataset dumbbell + trajectory plot in g;
                     paired within-dataset slope-line columns in h)
- Panel i: Original Figure 5 Panel i geometry & colors (Before & After matching bars + loose dots + // break)
Without modifying any official files."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines

from style_common import (
    CMAP_DIV,
    DATASET_LABELS,
    DATASET_ORDER,
    DRUG_OUT,
    METHOD_EDGE,
    METHOD_FILL,
    SCRATCH_DIR,
    SIGNED_POS_EDGE,
    SIGNED_POS_FILL,
    SPIKE_ROOT,
    add_spatial_zoom_inset,
    configure_nature_rc,
    export_and_audit_figure,
    style_box,
)


def add_top_bracket(
    fig: plt.Figure,
    x0: float,
    x1: float,
    y_bot: float,
    y_top: float,
    label: str,
    color: str,
    fs: float = 9.8,
) -> None:
    fig.add_artist(
        mlines.Line2D(
            [x0, x0, x1, x1],
            [y_bot, y_top, y_top, y_bot],
            transform=fig.transFigure,
            color=color,
            linewidth=1.05,
            solid_capstyle="butt",
        )
    )
    fig.text((x0 + x1) / 2.0, y_top + 0.004, label, ha="center", va="bottom", fontsize=fs, fontweight="bold", color=color)


def main() -> None:
    configure_nature_rc()

    f5_story = DRUG_OUT / "figure5_visual_story_20261111/data"
    supp_tabs = SPIKE_ROOT / "SupplementaryTables"
    scratch_root = SCRATCH_DIR.parent

    df_a = pd.read_csv(f5_story / "panel_a.csv")
    df_b = pd.read_csv(f5_story / "panel_b.csv")
    df_c = pd.read_csv(f5_story / "panel_c.csv")
    df_g_ctrl = pd.read_csv(f5_story / "panel_g.csv")

    df_s14 = pd.read_csv(supp_tabs / "FigureS14_factorial_arms.csv")
    s14_piv = df_s14.pivot(index="dataset", columns="variant", values="standardized_contrast_rmse")
    d_vals = [
        100.0 * (float(s14_piv.loc[ds, "no_graph"]) - float(s14_piv.loc[ds, "full"])) / float(s14_piv.loc[ds, "no_graph"])
        for ds in DATASET_ORDER
    ]
    d_mean = float(np.mean(d_vals))

    df_map1b = pd.read_csv(DRUG_OUT / "figure5_d_graph_free_20261116/panel_d.csv")
    df_sp_z = pd.read_csv(DRUG_OUT / "figure5_d_gene_sets_preview_20261118/spatial_values.csv")
    prior_v14 = json.loads((DRUG_OUT / "figure5_d_gene_sets_preview_20261118/verification.json").read_text(encoding="utf-8"))
    z_vmax = float(prior_v14["expression_color_limits"][1])

    df_bar_g = pd.read_csv(DRUG_OUT / "figure5_d_gene_sets_preview_20261118/bar_values_v14.csv")
    verified_45 = json.loads((scratch_root / "verified_fig4_fig5_arrays.json").read_text(encoding="utf-8"))

    fig_w, fig_h = 17.4, 15.0
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=350)

    # =========================================================================
    # ROW 1 (y = 0.772 .. 0.948): ORIGINAL Panels a, b, c, d
    # =========================================================================
    r1_bot, r1_h = 0.774, 0.172

    # --- Original Panel a: Open L-Spine Horizontal Boxplot + Diamond Mean + Dots ---
    ax_a = fig.add_axes([0.072, r1_bot, 0.128, r1_h])
    style_box(ax_a, grid_axis="x", full_frame=False)
    a_models = [
        ("Source copy", "Identity\nbaseline", "#D5D8DC", "#959BA1"),
        ("Shift only", "Mean-shift\nbaseline", "#88BEB7", "#338C89"),
        ("Full", "Full model", "#AFCBE3", "#7DA9CE"),
    ]
    for yi, (raw_m, disp_m, fc, ec) in enumerate(a_models):
        vals = df_a[df_a["model"] == raw_m]["standardized_response_rmse"].to_numpy(dtype=float)
        ax_a.boxplot(
            [vals],
            positions=[yi],
            orientation="horizontal",
            widths=0.38,
            patch_artist=True,
            showfliers=False,
            zorder=3,
            boxprops=dict(facecolor=fc, edgecolor=ec, linewidth=0.95),
            medianprops=dict(color="#444444", linewidth=1.2),
            whiskerprops=dict(color="#777777", linewidth=0.85),
            capprops=dict(color="#777777", linewidth=0.85),
        )
        jit = np.linspace(-0.10, 0.10, len(vals))
        ax_a.scatter(vals, np.full_like(vals, yi) + jit, s=14, facecolor=ec, edgecolor="none", alpha=0.85, zorder=4)
        ax_a.scatter([float(np.mean(vals))], [yi], marker="D", s=46, facecolor=ec, edgecolor="#333333", linewidth=0.8, zorder=6)

    ax_a.set_yticks([0, 1, 2])
    ax_a.set_yticklabels([m[1] for m in a_models], fontsize=8.8)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0.0, 0.235)
    ax_a.set_xticks([0.0, 0.1, 0.2])
    ax_a.tick_params(axis="x", labelsize=8.6)
    ax_a.set_xlabel("Standardized\nresponse RMSE ↓", fontsize=9.2, labelpad=3)

    # --- Upgraded Panel b: 2D Calibration Plane + 7 Paired Dataset Lines (Full vs Input-skip) ---
    ax_b = fig.add_axes([0.282, r1_bot, 0.186, r1_h])
    style_box(ax_b, grid_axis="both", full_frame=False)
    w1_piv = df_b.pivot(index="dataset", columns="model", values="standardized_centered_w1")
    vr_piv = df_c.pivot(index="dataset", columns="model", values="variance_ratio")

    ax_b.axvline(0.0, color="#94A3B8", linestyle=":", linewidth=0.80, zorder=1)
    ax_b.axhline(1.0, color="#94A3B8", linestyle="--", linewidth=0.80, zorder=1)
    ax_b.scatter([0.0], [1.0], marker="*", s=105, facecolor="#FFDB63", edgecolor="#9A6700", linewidth=0.85, zorder=7)
    ax_b.text(0.025, 1.015, "Ideal (0, 1)", fontsize=7.8, fontweight="bold", color="#7C5800", va="bottom")

    for ds in DATASET_ORDER:
        x0_b, y0_b = float(w1_piv.loc[ds, "No input skip"]), float(vr_piv.loc[ds, "No input skip"])
        x1_b, y1_b = float(w1_piv.loc[ds, "Full"]), float(vr_piv.loc[ds, "Full"])
        ax_b.plot([x0_b, x1_b], [y0_b, y1_b], color="#CBD5E1", linewidth=0.85, linestyle="-", zorder=2)

    for raw_m, disp_m, fc, ec, mk in [
        ("No input skip", "Input-skip", "#DBC9E0", "#7E5290", "s"),
        ("Full", "Full", METHOD_FILL["Full"], METHOD_EDGE["Full"], "o"),
    ]:
        xs_b = w1_piv[raw_m].to_numpy(dtype=float)
        ys_b = vr_piv[raw_m].to_numpy(dtype=float)
        xm, ym = float(np.mean(xs_b)), float(np.mean(ys_b))
        xsd, ysd = float(np.std(xs_b, ddof=1)), float(np.std(ys_b, ddof=1))
        ax_b.scatter(xs_b, ys_b, s=16, marker=mk, facecolor=fc, edgecolor=ec, linewidth=0.55, alpha=0.72, zorder=4)
        ax_b.errorbar(xm, ym, xerr=xsd, yerr=ysd, fmt="none", ecolor=ec, elinewidth=1.05, capsize=2.4, zorder=5)
        ax_b.scatter([xm], [ym], s=80 if disp_m == "Full" else 64, marker=mk, facecolor=fc, edgecolor=ec, linewidth=1.25, label=disp_m, zorder=6)

    ax_b.set_xlim(-0.04, 0.56)
    ax_b.set_ylim(-0.06, 1.14)
    ax_b.set_xticks([0.0, 0.2, 0.4])
    ax_b.set_yticks([0.0, 0.5, 1.0])
    ax_b.set_xlabel("Centered W1 ↓ (toward 0)", fontsize=9.0, labelpad=3)
    ax_b.set_ylabel("Variance ratio ↑ (toward 1)", fontsize=9.0, labelpad=2)
    ax_b.tick_params(labelsize=8.4)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=2, frameon=False, fontsize=8.6, handletextpad=0.25, columnspacing=1.2)

    # --- Upgraded Panel c: Vertical Paired Slim Columns + SEM + Dataset Circles (Uniform vs Distance) ---
    ax_c = fig.add_axes([0.556, r1_bot, 0.165, r1_h])
    style_box(ax_c, grid_axis="y", full_frame=False)
    ax_c.axhline(0.0, color="#64748B", linestyle="--", linewidth=0.85, zorder=1)

    c_arms = [
        ("uniform_multi", "Uniform", METHOD_FILL["Uniform"], METHOD_EDGE["Uniform"], -0.17),
        ("distance_multi", "Distance", METHOD_FILL["Distance"], METHOD_EDGE["Distance"], +0.17),
    ]
    for xi, raw_met in enumerate(["Response RMSE", "Spatial LR RMSE"]):
        for raw_v, disp_v, fc, ec, x_off in c_arms:
            vals = df_g_ctrl[(df_g_ctrl["variant"] == raw_v) & (df_g_ctrl["metric"] == raw_met)]["learned_error_reduction_percent"].to_numpy(dtype=float)
            mu = float(np.mean(vals))
            sem = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
            xx = xi + x_off
            ax_c.bar(xx, mu, width=0.30, facecolor=fc, edgecolor=ec, linewidth=0.95, label=disp_v if xi == 0 else None, zorder=3)
            ax_c.errorbar(xx, mu, yerr=sem, fmt="none", ecolor="#222222", elinewidth=0.90, capsize=2.2, zorder=5)
            jit = np.linspace(-0.06, 0.06, len(vals))
            ax_c.scatter(np.full_like(vals, xx) + jit, vals, s=13, facecolor="#FFFFFF", edgecolor="#222222", linewidth=0.65, alpha=0.85, zorder=4)

    ax_c.set_xticks([0, 1])
    ax_c.set_xticklabels(["Pop. response", "Spatial LR"], fontsize=8.8)
    ax_c.set_xlim(-0.52, 1.52)
    ax_c.set_ylim(-1.6, 9.2)
    ax_c.set_yticks([0, 3, 6, 9])
    ax_c.tick_params(axis="y", labelsize=8.6)
    ax_c.set_ylabel("Error reduction (%) ↑", fontsize=9.2)
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=2, frameon=False, fontsize=8.6, handlelength=1.2, columnspacing=1.2)

    # --- Original Panel d: Open L-Spine Horizontal Bars (Neighbor Aggregation + Mean Bar) ---
    ax_d = fig.add_axes([0.812, r1_bot, 0.168, r1_h])
    style_box(ax_d, grid_axis="x", full_frame=False)
    ax_d.axvline(0.0, color="#5A5A5A", linestyle="-", linewidth=0.80, zorder=2)
    ax_d.axhline(6.55, color="#BBC2C3", linestyle="-", linewidth=0.75, zorder=1)

    d_rows = [DATASET_LABELS[ds] for ds in DATASET_ORDER] + ["Mean"]
    ys_d = [0, 1, 2, 3, 4, 5, 6, 7.20]
    for yi_pos, val in zip(ys_d[:7], d_vals):
        fc = "#CC946B" if val < 0 else "#70A2A3"
        ax_d.barh(yi_pos, val, height=0.46, facecolor=fc, edgecolor="none", zorder=3)
    ax_d.barh(ys_d[-1], d_mean, height=0.50, facecolor="#285B62", edgecolor="none", zorder=4)

    ax_d.set_yticks(ys_d)
    ax_d.set_yticklabels(d_rows, fontsize=8.4)
    ax_d.invert_yaxis()
    ax_d.set_xlim(-0.22, 1.72)
    ax_d.set_xticks([0, 0.5, 1, 1.5])
    ax_d.set_xticklabels(["0", "0.5", "1", "1.5"], fontsize=8.6)
    ax_d.set_ylabel("Dataset", fontsize=8.8, labelpad=3)
    ax_d.set_xlabel("Neighborhood RMSE reduction (%) →", fontsize=8.8, labelpad=3)

    # =========================================================================
    # ROWS 2 & 3: v2 Panels e, f, g (with unified right vertical colorbars on e & f)
    # =========================================================================
    sp_xs = [0.024, 0.168, 0.312, 0.456]
    sp_w, sp_h = 0.132, 0.156

    shh_sub0 = df_map1b[df_map1b["variant"] == "full"]
    x_min_s, x_max_s = float(shh_sub0["image_x"].min()), float(shh_sub0["image_x"].max())
    y_min_s, y_max_s = float(shh_sub0["image_y"].min()), float(shh_sub0["image_y"].max())
    roi_e = (520.0, 960.0, 440.0, 880.0)
    roi_f = (1180.0, 1660.0, 960.0, 1440.0)

    # --- v2 Panel e: Framed 4-Model Map1b Spatial Quartet + Right Vertical Colorbar ---
    e_top_bot = 0.554
    vmax_map1b = float(df_map1b["expression"].max())
    im_e = None
    for sx, (raw_v, disp_v) in zip(
        sp_xs,
        [
            ("full", "Full"),
            ("direct_prediction", "Direct prediction"),
            ("graph_free", "Graph-free"),
            ("no_edge_features", "No edge features"),
        ],
    ):
        ax_e = fig.add_axes([sx, e_top_bot, sp_w, sp_h])
        style_box(ax_e, grid_axis=None, full_frame=True)
        ax_e.set_facecolor("#FAFBFD")
        sub_m = df_map1b[df_map1b["variant"] == raw_v]
        im_e = ax_e.scatter(
            sub_m["image_x"], sub_m["image_y"],
            c=sub_m["expression"], s=5.6, cmap=CMAP_DIV, vmin=0.0, vmax=vmax_map1b,
            linewidths=0, zorder=3,
        )
        ax_e.set_xlim(x_min_s - 60, x_max_s + 420)
        ax_e.set_ylim(y_max_s + 60, y_min_s - 340)
        ax_e.set_xticks([])
        ax_e.set_yticks([])
        ax_e.set_title(
            disp_v,
            fontsize=9.6,
            fontweight="bold" if disp_v == "Full" else "normal",
            color=METHOD_EDGE["Full"] if disp_v == "Full" else "#181818",
            pad=4,
        )
        add_spatial_zoom_inset(
            fig,
            ax_e,
            sub_m["image_x"].to_numpy(),
            sub_m["image_y"].to_numpy(),
            sub_m["expression"].to_numpy(),
            roi_bounds=roi_e,
            inset_frac=(0.61, 0.59, 0.36, 0.38),
            cmap=CMAP_DIV,
            vmin=0.0,
            vmax=vmax_map1b,
            s_zoom=13.0,
            invert_y=True,
        )

    ax_cb_e = fig.add_axes([0.598, e_top_bot + 0.012, 0.0080, sp_h - 0.024])
    cb_e = fig.colorbar(im_e, cax=ax_cb_e, orientation="vertical", ticks=[0, 2, 4, 6])
    cb_e.outline.set_visible(False)
    cb_e.ax.tick_params(labelsize=8.2, length=1.8, pad=1.6)
    cb_e.set_label("Map1b expression\n(log1p CPM10k)", fontsize=8.4, labelpad=2.5)

    # --- v2 Panel f: Framed HVG\SVG vs SVG\HVG Spatial Quartet + Right Vertical Colorbar ---
    f_bot = 0.336
    add_top_bracket(fig, sp_xs[0], sp_xs[1] + sp_w, f_bot + sp_h + 0.018, f_bot + sp_h + 0.025, r"$\mathrm{HVG}\setminus\mathrm{SVG}$", METHOD_EDGE["Full"], fs=9.6)
    add_top_bracket(fig, sp_xs[2], sp_xs[3] + sp_w, f_bot + sp_h + 0.018, f_bot + sp_h + 0.025, r"$\mathrm{SVG}\setminus\mathrm{HVG}$", SIGNED_POS_EDGE, fs=9.6)

    im_f = None
    for grp_key, grp_xs in [("HVG_only_matched", sp_xs[:2]), ("SVG_only_matched", sp_xs[2:])]:
        sub_z = df_sp_z[df_sp_z["gene_set"] == grp_key]
        for sx, (col_z, lbl_z) in zip(grp_xs, [("full_score", "Full"), ("graph_free_score", "Graph-free")]):
            ax_f = fig.add_axes([sx, f_bot, sp_w, sp_h])
            style_box(ax_f, grid_axis=None, full_frame=True)
            ax_f.set_facecolor("#FAFBFD")
            im_f = ax_f.scatter(
                sub_z["image_x"], sub_z["image_y"],
                c=sub_z[col_z], s=5.6, cmap=CMAP_DIV, vmin=-z_vmax, vmax=z_vmax,
                linewidths=0, zorder=3,
            )
            ax_f.set_xlim(x_min_s - 60, x_max_s + 420)
            ax_f.set_ylim(y_max_s + 60, y_min_s - 340)
            ax_f.set_xticks([])
            ax_f.set_yticks([])
            ax_f.set_title(lbl_z, fontsize=9.4, pad=3, color="#181818")
            add_spatial_zoom_inset(
                fig,
                ax_f,
                sub_z["image_x"].to_numpy(),
                sub_z["image_y"].to_numpy(),
                sub_z[col_z].to_numpy(),
                roi_bounds=roi_f,
                inset_frac=(0.61, 0.59, 0.36, 0.38),
                cmap=CMAP_DIV,
                vmin=-z_vmax,
                vmax=z_vmax,
                s_zoom=13.0,
                invert_y=True,
            )

    ax_cb_f = fig.add_axes([0.598, f_bot + 0.012, 0.0080, sp_h - 0.024])
    cb_f = fig.colorbar(im_f, cax=ax_cb_f, orientation="vertical", ticks=[-0.6, 0.0, 0.6])
    cb_f.outline.set_visible(False)
    cb_f.ax.tick_params(labelsize=8.2, length=1.8, pad=1.6)
    cb_f.set_label("Mean gene z-score", fontsize=8.6, labelpad=2.5)

    # --- v2 Panel g: Unified Paired 7-Dataset Dumbbell + Trajectory Comparison ---
    ax_g = fig.add_axes([0.716, 0.336, 0.262, 0.374])
    style_box(ax_g, grid_axis="both", full_frame=False)
    ax_g.axvspan(0.0, 10.6, color=SIGNED_POS_FILL, alpha=0.10, zorder=0)
    ax_g.axvline(0.0, color="#64748B", linestyle="--", linewidth=0.95, zorder=2)
    ax_g.axhline(6.60, color="#94A3B8", linestyle="-", linewidth=0.75, zorder=1)

    sub_hvg = df_bar_g[df_bar_g["gene_set"] == "HVG_only_matched"].set_index("dataset")
    sub_svg = df_bar_g[df_bar_g["gene_set"] == "SVG_only_matched"].set_index("dataset")
    hvg_vals = [float(sub_hvg.loc[ds, "error_reduction_percent"]) for ds in DATASET_ORDER]
    svg_vals = [float(sub_svg.loc[ds, "error_reduction_percent"]) for ds in DATASET_ORDER]
    hvg_mean, svg_mean = float(np.mean(hvg_vals)), float(np.mean(svg_vals))

    ys_g = [0, 1, 2, 3, 4, 5, 6]
    for yi, hv, sv in zip(ys_g, hvg_vals, svg_vals):
        span_col = SIGNED_POS_EDGE if sv >= hv else METHOD_EDGE["Full"]
        ax_g.plot([hv, sv], [yi, yi], color=span_col, linewidth=2.2, alpha=0.55, zorder=3)
    ax_g.plot(hvg_vals, ys_g, color=METHOD_EDGE["Full"], linestyle=":", linewidth=1.15, alpha=0.65, zorder=3)
    ax_g.plot(svg_vals, ys_g, color=SIGNED_POS_EDGE, linestyle="-", linewidth=1.45, alpha=0.75, zorder=4)

    ax_g.scatter(hvg_vals, ys_g, marker="o", s=64, facecolor=METHOD_FILL["Full"], edgecolor=METHOD_EDGE["Full"], linewidth=1.2, label=r"$\mathrm{HVG}\setminus\mathrm{SVG}$", zorder=5)
    ax_g.scatter(svg_vals, ys_g, marker="s", s=64, facecolor=SIGNED_POS_FILL, edgecolor=SIGNED_POS_EDGE, linewidth=1.2, label=r"$\mathrm{SVG}\setminus\mathrm{HVG}$", zorder=6)

    y_gm = 7.30
    ax_g.plot([hvg_mean, svg_mean], [y_gm, y_gm], color="#334155", linewidth=2.5, zorder=4)
    ax_g.scatter([hvg_mean], [y_gm], marker="D", s=74, facecolor=METHOD_FILL["Full"], edgecolor="#111111", linewidth=1.1, zorder=6)
    ax_g.scatter([svg_mean], [y_gm], marker="D", s=74, facecolor=SIGNED_POS_FILL, edgecolor="#111111", linewidth=1.1, zorder=7)
    ax_g.text(svg_mean + 0.35, y_gm, f"+{svg_mean:.2f}%", fontsize=8.4, fontweight="bold", color=SIGNED_POS_EDGE, va="center")

    ax_g.set_yticks(ys_g + [y_gm])
    ax_g.set_yticklabels([DATASET_LABELS[d] for d in DATASET_ORDER] + ["Mean"], fontsize=9.0)
    ax_g.invert_yaxis()
    ax_g.set_xlim(-2.8, 10.6)
    ax_g.set_xticks([-2, 0, 2, 5, 8, 10])
    ax_g.set_xticklabels(["-2%", "0%", "2%", "5%", "8%", "10%"], fontsize=8.8)
    ax_g.set_xlabel("Nbr. RMSE reduction vs Graph-free (%) ↑", fontsize=9.5, labelpad=4)
    ax_g.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="none", framealpha=0.85, fontsize=9.0, handletextpad=0.3)

    # =========================================================================
    # ROW 4 (y = 0.068 .. 0.246):
    #   h: v2 Paired Columns + Within-Dataset Slope Lines (Retained from v2)
    #   i: ORIGINAL Panel i (Before & After matching teal/gray bars + loose dots + // break)
    # =========================================================================
    r4_bot, r4_h = 0.068, 0.178

    def draw_v2_panel_h(
        ax_sub: plt.Axes,
        ax_dict: dict,
        title_txt: str,
        y_lbl: str | None,
        ylims: tuple[float, float],
        yticks: list[float],
    ) -> None:
        style_box(ax_sub, grid_axis="y", full_frame=False)
        bars_v = [b["val"] for b in ax_dict["bars"]]
        dots_all = ax_dict["dots"]
        cols_by_bar = {bi: [d["val"] for d in dots_all if d["bar_idx"] == bi] for bi in range(4)}

        x_pos = [0.0, 0.76, 1.92, 2.68]
        fcs = [METHOD_FILL["Full"], METHOD_FILL["Graph-free"], METHOD_FILL["Full"], METHOD_FILL["Graph-free"]]
        ecs = [METHOD_EDGE["Full"], METHOD_EDGE["Graph-free"], METHOD_EDGE["Full"], METHOD_EDGE["Graph-free"]]
        hatches = [None, "///", None, "///"]

        for bi in range(4):
            ax_sub.bar(
                x_pos[bi], bars_v[bi], width=0.64,
                facecolor=fcs[bi], edgecolor=ecs[bi], linewidth=0.95,
                hatch=hatches[bi], zorder=3,
            )

        for b_left, b_right in [(0, 1), (2, 3)]:
            v_l = cols_by_bar[b_left]
            v_r = cols_by_bar[b_right]
            if len(v_l) == len(v_r):
                jit = np.linspace(-0.08, 0.08, len(v_l))
                for k in range(len(v_l)):
                    ax_sub.plot([x_pos[b_left] + jit[k], x_pos[b_right] + jit[k]], [v_l[k], v_r[k]], color="#94A3B8", linewidth=0.68, alpha=0.62, zorder=4)
                ax_sub.scatter(np.full(len(v_l), x_pos[b_left]) + jit, v_l, s=15, facecolor=fcs[b_left], edgecolor=ecs[b_left], linewidth=0.7, zorder=5)
                ax_sub.scatter(np.full(len(v_r), x_pos[b_right]) + jit, v_r, s=15, facecolor=fcs[b_right], edgecolor=ecs[b_right], linewidth=0.7, zorder=5)

        yb_span = ylims[1] - ylims[0]
        y_br0 = ylims[1] - 0.115 * yb_span
        y_br1 = ylims[1] - 0.085 * yb_span
        for x0_b, x1_b, br_lbl, br_col in [
            (x_pos[0] - 0.25, x_pos[1] + 0.25, r"$\mathrm{HVG}\setminus\mathrm{SVG}$", METHOD_EDGE["Full"]),
            (x_pos[2] - 0.25, x_pos[3] + 0.25, r"$\mathrm{SVG}\setminus\mathrm{HVG}$", SIGNED_POS_EDGE),
        ]:
            ax_sub.plot([x0_b, x0_b, x1_b, x1_b], [y_br0, y_br1, y_br1, y_br0], color=br_col, linewidth=0.85, zorder=5)
            ax_sub.text((x0_b + x1_b) / 2.0, y_br1 + 0.012 * yb_span, br_lbl, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=br_col)

        ax_sub.set_xticks(x_pos)
        ax_sub.set_xticklabels(["Full", "Graph-free", "Full", "Graph-free"], fontsize=8.3, rotation=26, ha="right")
        ax_sub.set_xlim(-0.52, 3.20)
        ax_sub.set_ylim(*ylims)
        ax_sub.set_yticks(yticks)
        ax_sub.tick_params(axis="y", labelsize=8.4)
        ax_sub.set_title(title_txt, fontsize=9.8, fontweight="bold", pad=5, color="#181818")
        if y_lbl:
            ax_sub.set_ylabel(y_lbl, fontsize=9.2)

    def draw_orig_panel_i(
        ax_sub: plt.Axes,
        ax_dict: dict,
        title_txt: str,
        y_lbl: str | None,
        ylims: tuple[float, float],
        yticks: list[float],
    ) -> None:
        style_box(ax_sub, grid_axis="y", full_frame=False)
        bars_v = [b["val"] for b in ax_dict["bars"]]
        dots_all = ax_dict["dots"]
        cols_by_bar = {bi: [d["val"] for d in dots_all if d["bar_idx"] == bi] for bi in range(4)}

        x_pos = [0.0, 0.85, 1.95, 2.80]
        fcs = ["#9CC6C1", "#D8DADE", "#9CC6C1", "#D8DADE"]
        dot_cs = ["#338C89", "#6E747A", "#338C89", "#6E747A"]
        hatches = [None, "///", None, "///"]

        for bi in range(4):
            ax_sub.bar(
                x_pos[bi], bars_v[bi], width=0.64,
                facecolor=fcs[bi], edgecolor="#B5BCC2" if hatches[bi] else "none",
                linewidth=0.55, hatch=hatches[bi], zorder=3,
            )
            vs = cols_by_bar[bi]
            jit = np.linspace(-0.12, 0.12, len(vs))
            ax_sub.scatter(np.full(len(vs), x_pos[bi]) + jit, vs, s=14, facecolor=dot_cs[bi], edgecolor="none", alpha=0.88, zorder=5)

        yb_span = ylims[1] - ylims[0]
        y_br0 = ylims[1] - 0.065 * yb_span
        y_br1 = ylims[1] - 0.035 * yb_span
        for x0_b, x1_b, br_lbl in [
            (x_pos[0] - 0.25, x_pos[1] + 0.25, r"$\mathrm{HVG}\setminus\mathrm{SVG}$"),
            (x_pos[2] - 0.25, x_pos[3] + 0.25, r"$\mathrm{SVG}\setminus\mathrm{HVG}$"),
        ]:
            ax_sub.plot([x0_b, x0_b, x1_b, x1_b], [y_br0, y_br1, y_br1, y_br0], color="#444444", linewidth=0.75, zorder=5)
            ax_sub.text((x0_b + x1_b) / 2.0, y_br1 + 0.012 * yb_span, br_lbl, ha="center", va="bottom", fontsize=8.0, color="#111111")

        # Original // axis break mark at bottom-left corner
        ax_sub.text(-0.01, 0.02, "//", transform=ax_sub.transAxes, fontsize=8.5, ha="center", va="center", color="#444444")

        ax_sub.set_xticks(x_pos)
        ax_sub.set_xticklabels(["Full model", "Graph-free model", "Full model", "Graph-free model"], fontsize=8.0, rotation=38, ha="right")
        ax_sub.set_xlim(-0.55, 3.35)
        ax_sub.set_ylim(*ylims)
        ax_sub.set_yticks(yticks)
        ax_sub.tick_params(axis="y", labelsize=8.4)
        ax_sub.set_title(title_txt, fontsize=9.8, pad=12, color="#111111")
        if y_lbl:
            ax_sub.set_ylabel(y_lbl, fontsize=9.0)

    ax_h1 = fig.add_axes([0.056, r4_bot, 0.185, r4_h])
    ax_h2 = fig.add_axes([0.285, r4_bot, 0.185, r4_h])
    draw_v2_panel_h(ax_h1, verified_45["fig5_h"][0], "Response", "RMSE ↓", (0.021, 0.053), [0.025, 0.035, 0.045])
    draw_v2_panel_h(ax_h2, verified_45["fig5_h"][1], "Neighborhood", "RMSE ↓", (0.105, 0.232), [0.12, 0.16, 0.20])

    ax_i1 = fig.add_axes([0.556, r4_bot, 0.185, r4_h])
    ax_i2 = fig.add_axes([0.785, r4_bot, 0.185, r4_h])
    draw_orig_panel_i(ax_i1, verified_45["fig5_i"][0], "Before matching", "Neighborhood\nRMSE ↓", (0.08, 0.325), [0.10, 0.20, 0.30])
    draw_orig_panel_i(ax_i2, verified_45["fig5_i"][1], "After matching", None, (0.08, 0.325), [0.10, 0.20, 0.30])

    label_specs = [
        ("a", 0.010, 0.968),
        ("b", 0.228, 0.968),
        ("c", 0.506, 0.968),
        ("d", 0.742, 0.968),
        ("e", 0.010, 0.728),
        ("f", 0.010, 0.508),
        ("g", 0.672, 0.728),
        ("h", 0.010, 0.272),
        ("i", 0.508, 0.272),
    ]

    caption_md = f"""# Figure 5 | Component ablations, strict graph-free benchmark, and HVG versus SVG error decomposition

**a**, Standardized perturbation-response `RMSE` (`lower is better`) across the seven spatial cohorts (`n = 7` datasets; 3-seed means per dataset) comparing `Identity baseline`, `Mean-shift baseline`, and `Full model` (horizontal quartile boxes, medians, diamond means, and dataset points). **b**, Distributional calibration (`Centered W1`, optimal at `0`, and `Variance ratio`, optimal at `1`) comparing `Full` and `Input-skip` (`bars ± 1 s.d.`). **c**, Percentage error reduction (`higher is better`) achieved by learned `GATv2` attention over fixed multi-edge `Uniform` and inverse-`Distance` kernels for population response and spatial ligand–receptor (`LR`) coupling. **d**, Relative reduction in standardized neighborhood-contrast `RMSE` (`%`, rightward favors `Full`) from adding neighbor aggregation across `RHY 1–4`, `WT`, `SHH`, `PSAPP`, and the 7-dataset `Mean` (`0.56%`). **e**, Predicted spatial expression (`log1p CPM10k`) of *Map1b* in `SHH` across `Full`, `Direct prediction`, `Graph-free`, and `No edge features`, with black `ROI` boxes and magnified top-right corner insets. **f**, Held-out spatial maps and magnified top-right corner insets of mean spot-wise `z`-scores in `SHH` comparing `Full` and strict `Graph-free` models on expression-matched `HVG \\ SVG` versus `SVG \\ HVG` gene sets. **g**, Paired per-dataset dumbbell and trajectory comparison of neighborhood `RMSE` reduction (`%` relative to strict `Graph-free`, rightward favors `Full`) between matched `HVG \\ SVG` (circles) and `SVG \\ HVG` (squares) across all seven datasets and the 7-dataset `Mean` (`+{svg_mean:.2f}%` on `SVG \\ HVG`). **h**, Unstandardized `Response` (left) and `Neighborhood` (right) `RMSE` comparing `Full` and strict `Graph-free` with paired dataset slope lines on matched `HVG \\ SVG` and `SVG \\ HVG` sets. **i**, Direct neighborhood `RMSE` (`lower is better`) before (left) and after (right) 1:1 source-mean and variance matching between `HVG \\ SVG` and `SVG \\ HVG`.
"""

    audit_path = export_and_audit_figure(
        fig=fig,
        fig_w=fig_w,
        fig_h=fig_h,
        stem_name="Figure6_ablation",
        diagram_id="Figure6_ablation_v3",
        diagram_title="Figure 6 Ablation v3",
        label_specs=label_specs,
        caption_markdown=caption_md,
    )
    print(f"Figure 5 v3 complete -> {audit_path}")


if __name__ == "__main__":
    main()
