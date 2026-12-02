#!/usr/bin/env python3
"""Build publication-grade Figure 6 (multi-geometry Nature/VirTues-inspired design
with exact Figures 1-5 pastel palette), Supplementary Figure S18, and Supplementary Tables S7 & S8.

Strictly read-only with respect to Figures 1-5, Supplementary Figures S1-S17, and DrugPerturb release manifests.
"""
from __future__ import annotations

import base64
import io
import os
from pathlib import Path
import xml.sax.saxutils as saxutils

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_spike")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd


DRUG_ROOT = Path(os.environ.get("SPIKE_DATA_ROOT", "./data")).expanduser().resolve()
DRUG_EXP = DRUG_ROOT / "experiments"
DRUG_OUT = DRUG_ROOT / "outputs"
SPIKE_ROOT = Path(os.environ.get("SPIKE_MANUSCRIPT_ROOT", "./manuscript")).expanduser().resolve()
FIG_DIR = SPIKE_ROOT / "Figures"
SUPP_FIG_DIR = SPIKE_ROOT / "SupplementaryFigures"
SUPP_TAB_DIR = SPIKE_ROOT / "SupplementaryTables"

# Exact pastel color palette extracted byte-for-byte from Figure2_benchmark.drawio & Figure5_ablation.drawio
FILL_COLOR = {
    "Spike": "#B5D1E6",        # Exact pastel sky-blue from Figure 2 & Figure S3
    "No-Graph": "#FFD7A0",     # Exact pastel apricot/peach from Figure 2
    "Graph-Free": "#DBC9E0",   # Exact pastel lavender/lilac from Figure 2
    "Mean-shift": "#A8CBBC",   # Exact pastel seafoam-sage from Figure 2 & Figure S3
    "CellOT": "#FFDB63",       # Exact pastel warm yellow from Figure 2 & Figure S3
    "Identity": "#C7CBD0",     # Exact cool silver-gray from Figure 2 & Figure S3
}

EDGE_COLOR = {
    "Spike": "#3570A4",        # Deep steel-blue accent matching Figure 1 (#287fb5) & Figure 5 (#4e75a1)
    "No-Graph": "#CC7A22",     # Warm amber stroke matching Figure 1 (#e39b49)
    "Graph-Free": "#7E5290",   # Muted plum stroke matching Figure 1 (#9662b2)
    "Mean-shift": "#3F7F66",   # Deep sage-teal stroke
    "CellOT": "#B8860B",       # Goldenrod stroke matching Figure 3 (#b8860b)
    "Identity": "#666D75",     # Slate-gray stroke
}

DISPLAY_NAME = {
    "Spike": "Spike",
    "No-Graph": "No-graph",
    "Graph-Free": "Graph-free",
    "Mean-shift": "Mean-shift",
    "CellOT": "CellOT",
    "Identity": "Identity",
}

DATASET_ORDER = [
    "brain_sleep1",
    "brain_sleep2",
    "brain_sleep3",
    "brain_sleep4",
    "WT",
    "SHH",
    "PSAPP",
]
DATASET_LABELS = {
    "brain_sleep1": "RHY 1",
    "brain_sleep2": "RHY 2",
    "brain_sleep3": "RHY 3",
    "brain_sleep4": "RHY 4",
    "WT": "WT",
    "SHH": "SHH",
    "PSAPP": "PSAPP",
}


def configure_rc() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.72,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "xtick.major.width": 0.68,
        "ytick.major.width": 0.68,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "text.color": "#111111",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })


def style_box(ax: plt.Axes, grid_axis: str | None = "both", full_frame: bool = False) -> None:
    """Apply minimalist Nature-style open L-spine axes (bottom + left only unless full_frame=True)."""
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(full_frame or side in ("bottom", "left"))
        ax.spines[side].set_color("#444444")
        ax.spines[side].set_linewidth(0.68)
    if grid_axis is not None:
        ax.grid(True, axis=grid_axis, color="#F0F2F5", linewidth=0.50, linestyle="-", zorder=0)
        ax.set_axisbelow(True)
    else:
        ax.grid(False)


def add_cohort_header(fig: plt.Figure, x_left: float, y_base: float, badge_color: str, text: str, fontsize: float = 12.2) -> None:
    """Add a VirTues-style colored square cohort badge + title above a panel."""
    rect = mpatches.FancyBboxPatch(
        (x_left, y_base + 0.0025),
        0.0095,
        0.0110,
        boxstyle="round,pad=0.0,rounding_size=0.0015",
        transform=fig.transFigure,
        facecolor=badge_color,
        edgecolor="#444444",
        linewidth=0.45,
        zorder=10,
    )
    fig.patches.append(rect)
    fig.text(x_left + 0.0135, y_base + 0.0080, text, ha="left", va="center", fontsize=fontsize, color="#181818", fontweight="bold")


def make_drawio_from_svg_and_labels(
    svg_bytes_no_labels: bytes,
    page_w: int,
    page_h: int,
    panel_labels: list[tuple[str, float, float]],
    diagram_id: str,
    diagram_name: str,
) -> str:
    b64_svg = base64.b64encode(svg_bytes_no_labels).decode("ascii")
    cells = [
        '        <mxCell id="0" />',
        '        <mxCell id="1" parent="0" />',
        (
            f'        <mxCell id="canvas_svg" parent="1" value="" '
            f'style="shape=image;imageAspect=0;editableCssRules=.*;image=data:image/svg+xml,{b64_svg};" vertex="1">\n'
            f'          <mxGeometry as="geometry" x="0" y="0" width="{page_w}" height="{page_h}" />\n'
            f'        </mxCell>'
        ),
    ]
    for idx, (letter, x_px, y_px) in enumerate(panel_labels):
        esc_letter = saxutils.escape(letter)
        cells.append(
            f'        <mxCell id="panel_label_{esc_letter}_{idx}" parent="1" value="{esc_letter}" '
            f'style="text;html=0;strokeColor=none;fillColor=none;align=left;verticalAlign=top;'
            f'whiteSpace=nowrap;overflow=visible;spacing=0;fontFamily=Arial;fontSize=24.36;'
            f'fontColor=#000000;fontStyle=1;rotation=0;" vertex="1">\n'
            f'          <mxGeometry as="geometry" x="{x_px:.1f}" y="{y_px:.1f}" width="40" height="32" />\n'
            f'        </mxCell>'
        )
    cells_xml = "\n".join(cells)
    return (
        "<?xml version='1.0' encoding='utf-8'?>\n"
        '<mxfile host="Electron" agent="Spike manuscript figure builder">\n'
        f'  <diagram id="{diagram_id}" name="{saxutils.escape(diagram_name)}">\n'
        f'    <mxGraphModel dx="1400" dy="1200" grid="0" guides="1" page="1" pageScale="1" '
        f'pageWidth="{page_w}" pageHeight="{page_h}" background="#FFFFFF">\n'
        "      <root>\n"
        f"{cells_xml}\n"
        "      </root>\n"
        "    </mxGraphModel>\n"
        "  </diagram>\n"
        "</mxfile>\n"
    )


def build_figure6() -> None:
    configure_rc()
    exp1_overall = pd.read_csv(DRUG_OUT / "key_exp1_spatial_niche_benchmark_20261130/overall_gamma_summary.csv")
    exp1_scaf = pd.read_csv(DRUG_OUT / "key_exp1_spatial_niche_benchmark_20261130/per_scaffold_gamma_summary.csv")
    exp2a_overall = pd.read_csv(DRUG_OUT / "key_exp2a_gse203424_cross_animal_20261130/overall_6fold_summary.csv")
    exp2a_fold = pd.read_csv(DRUG_OUT / "key_exp2a_gse203424_cross_animal_20261130/per_fold_summary.csv")
    exp2b_ds = pd.read_csv(DRUG_OUT / "key_exp2b_singlecell_spatial_20261130/per_dataset_summary.csv")
    exp2b_fold = pd.read_csv(DRUG_OUT / "key_exp2b_singlecell_spatial_20261130/per_fold_summary.csv")
    exp2b_scale = pd.read_csv(DRUG_OUT / "key_exp2b_singlecell_spatial_20261130/singlecell_scalability.csv")

    # Custom diverging & sequential colormaps matching Figure 2c (#2b5c8f <-> #f7f7f7 <-> #a83232) & Figure 3c/4g (#f1fafa -> #1b5e8a)
    cmap_div = LinearSegmentedColormap.from_list(
        "spike_div",
        ["#2B6296", "#7FB0D6", "#F6F7F8", "#E39576", "#A93529"],
    )
    cmap_seq_blue = LinearSegmentedColormap.from_list(
        "spike_seq_blue",
        ["#EEF6FA", "#B5D1E6", "#5F97B4", "#296E8D", "#153E5C"],
    )
    cmap_seq_plum = LinearSegmentedColormap.from_list(
        "spike_seq_plum",
        ["#F6F1F8", "#DBC9E0", "#B486C2", "#844898", "#4A1C60"],
    )

    fig_w, fig_h = 16.6, 13.8
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=350)

    # Top shared method legend using exact Figures 2-5 pastel fills + crisp borders
    legend_methods = ["Spike", "No-Graph", "Graph-Free", "Mean-shift", "CellOT", "Identity"]
    legend_handles = [
        mpatches.Patch(
            facecolor=FILL_COLOR[m],
            edgecolor=EDGE_COLOR[m],
            linewidth=1.1,
            hatch="///" if m == "Identity" else None,
            label=DISPLAY_NAME[m],
        )
        for m in legend_methods
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.994),
        ncol=6,
        frameon=False,
        fontsize=12.8,
        handlelength=1.6,
        handleheight=0.95,
        columnspacing=1.8,
        borderpad=0.30,
    )

    # =========================================================================
    # ROW 1 (y = 0.705 .. 0.922): Counterfactual Niche Benchmark (Panels a, b, c)
    # =========================================================================
    r1_bot, r1_top = 0.705, 0.920
    r1_h = r1_top - r1_bot

    # --- Panel a: Spatial Tissue Triptych on PSAPP Coronal Brain (gamma = 1.0) ---
    tag_psapp = "1A_PSAPP__gamma_100"
    p_prep = DRUG_EXP / "key_exp1_spatial_niche_benchmark_20261130/prepared_data" / tag_psapp
    p_vault = DRUG_EXP / "key_exp1_spatial_niche_benchmark_20261130/counterfactual_vault" / tag_psapp / "test_counterfactual_truth.npz"
    p_runs1 = DRUG_EXP / "key_exp1_spatial_niche_benchmark_20261130/runs" / tag_psapp

    coords_bg = np.vstack([
        np.load(p_prep / "train.source.npz", allow_pickle=True)["coords"],
        np.load(p_prep / "validation.source.npz", allow_pickle=True)["coords"],
    ])
    coords_te = np.load(p_prep / "test.source.npz", allow_pickle=True)["coords"]
    with np.load(p_vault, allow_pickle=True) as cf:
        y_cf = cf["y_counterfactual"]
        x_src = cf["x_source"]
        is_rec = cf["is_receiver"].astype(bool)
        g1, g2 = cf["g_resp1"], cf["g_resp2"]

    diff_true = np.abs(y_cf[:, g1] - x_src[:, g1]).mean(axis=1) - np.abs(y_cf[:, g2] - x_src[:, g2]).mean(axis=1)
    pred_spike = np.mean([np.load(p_runs1 / "Spike" / f"seed_{s}" / "test_pred.npz", allow_pickle=True)["X"] for s in (41, 42, 43)], axis=0)
    pred_gf = np.mean([np.load(p_runs1 / "Graph-Free" / f"seed_{s}" / "test_pred.npz", allow_pickle=True)["X"] for s in (41, 42, 43)], axis=0)
    diff_spike = np.abs(pred_spike[:, g1] - x_src[:, g1]).mean(axis=1) - np.abs(pred_spike[:, g2] - x_src[:, g2]).mean(axis=1)
    diff_gf = np.abs(pred_gf[:, g1] - x_src[:, g1]).mean(axis=1) - np.abs(pred_gf[:, g2] - x_src[:, g2]).mean(axis=1)

    v_gt = diff_true[is_rec] - diff_true[is_rec].mean()
    v_sp = diff_spike[is_rec] - diff_spike[is_rec].mean()
    v_gf = diff_gf[is_rec] - diff_gf[is_rec].mean()
    vmax_a = float(np.percentile(np.abs(np.concatenate([v_gt, v_sp])), 96))

    # Miniature full coronal hemisphere context on far left of Panel a
    ax_a0 = fig.add_axes([0.016, r1_bot + 0.012, 0.062, r1_h - 0.024])
    ax_a0.scatter(coords_bg[:, 0], coords_bg[:, 1], s=2.2, c="#DCE2E8", linewidths=0, rasterized=True)
    ax_a0.scatter(coords_te[:, 0], coords_te[:, 1], s=2.8, c=FILL_COLOR["Spike"], edgecolors="none", rasterized=True)
    bx0, bx1 = coords_te[:, 0].min() - 60, coords_te[:, 0].max() + 60
    by0, by1 = coords_te[:, 1].min() - 60, coords_te[:, 1].max() + 60
    ax_a0.add_patch(mpatches.Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, edgecolor=EDGE_COLOR["Spike"], linewidth=1.1, linestyle="--"))
    ax_a0.set_aspect("equal")
    ax_a0.invert_yaxis()
    ax_a0.axis("off")
    ax_a0.set_title("PSAPP", fontsize=10.5, pad=4, color="#222222")

    # Three frameless zoom-in cortical slabs + right vertical colorbar: Ground truth | Spike | Graph-free
    slab_specs = [
        ("Ground truth", v_gt),
        ("Spike", v_sp),
        ("Graph-free", v_gf),
    ]
    im_a = None
    for idx_s, (stitle, vals_rec) in enumerate(slab_specs):
        x_s = 0.082 + idx_s * 0.062
        ax_s = fig.add_axes([x_s, r1_bot + 0.008, 0.058, r1_h - 0.020])
        ax_s.axis("off")
        ax_s.scatter(coords_te[~is_rec, 0], coords_te[~is_rec, 1], s=7.0, c="#DCE2E9", linewidths=0, zorder=2)
        im_a = ax_s.scatter(
            coords_te[is_rec, 0],
            coords_te[is_rec, 1],
            s=17.0,
            c=vals_rec,
            cmap=cmap_div,
            vmin=-vmax_a,
            vmax=vmax_a,
            edgecolors="#333333",
            linewidths=0.25,
            zorder=4,
        )
        ax_s.set_xlim(bx0, bx1)
        ax_s.set_ylim(by1, by0)
        ax_s.set_title(stitle, fontsize=10.2, pad=4, color="#111111")
        if idx_s < 2:
            sep_x = x_s + 0.060
            fig.add_artist(
                mlines.Line2D(
                    [sep_x, sep_x],
                    [r1_bot + 0.022, r1_top - 0.018],
                    transform=fig.transFigure,
                    color="#E5E9EF",
                    linewidth=0.60,
                    zorder=1,
                )
            )

    ax_cb_a = fig.add_axes([0.270, r1_bot + 0.024, 0.0072, r1_h - 0.048])
    cb_a = fig.colorbar(im_a, cax=ax_cb_a, orientation="vertical")
    cb_a.set_ticks([-round(vmax_a, 2), 0.0, round(vmax_a, 2)])
    cb_a.ax.tick_params(labelsize=8.8, length=2.0, pad=1.5)
    cb_a.outline.set_visible(False)
    cb_a.set_label("Dual-axis shift\n(ΔM1 − ΔM2)", fontsize=9.4, labelpad=2.5)

    # --- Panel b: Regime Crossover Curves + Shaded Ribbons ---
    ax_b1 = fig.add_axes([0.382, r1_bot, 0.132, r1_h])
    ax_b2 = fig.add_axes([0.556, r1_bot, 0.132, r1_h])
    m_exp1 = ["Spike", "No-Graph", "Graph-Free", "Mean-shift", "Identity"]
    gammas = [0.0, 0.25, 0.5, 0.75, 1.0]
    markers_m = {"Spike": "o", "No-Graph": "s", "Graph-Free": "^", "Mean-shift": "D", "Identity": "v"}
    ls_m = {"Spike": "-", "No-Graph": "-", "Graph-Free": "-", "Mean-shift": "--", "Identity": ":"}

    style_box(ax_b1)
    for m in m_exp1:
        means = [exp1_overall[(exp1_overall["method"] == m) & (exp1_overall["gamma"] == g)]["cf_niche_spot_rmse"].iloc[0] for g in gammas]
        lw = 2.3 if m == "Spike" else 1.55
        zord = 6 if m == "Spike" else 4
        ax_b1.plot(
            gammas,
            means,
            color=EDGE_COLOR[m],
            linestyle=ls_m[m],
            marker=markers_m[m],
            markersize=6.2 if m == "Spike" else 5.0,
            markerfacecolor=FILL_COLOR[m],
            markeredgecolor=EDGE_COLOR[m],
            markeredgewidth=0.95,
            linewidth=lw,
            zorder=zord,
        )
    ax_b1.axvline(0.25, color="#888888", linestyle=":", linewidth=0.8, zorder=1)
    ax_b1.set_ylabel("Receiver niche RMSE ↓", fontsize=11.5, labelpad=3)
    ax_b1.set_xlabel("Gating fraction γ", fontsize=11.2, labelpad=4)
    ax_b1.set_xticks(gammas)
    ax_b1.set_xticklabels(["0", "0.25", "0.5", "0.75", "1.0"], fontsize=10.2)
    ax_b1.set_xlim(-0.05, 1.05)
    ax_b1.set_ylim(0.0, 0.74)
    ax_b1.tick_params(axis="y", labelsize=10.2)

    style_box(ax_b2)
    gammas_pos = [0.25, 0.5, 0.75, 1.0]
    for m in m_exp1:
        means, sems = [], []
        for g in gammas_pos:
            vals = exp1_scaf[(exp1_scaf["method"] == m) & (exp1_scaf["gamma"] == g)]["cf_niche_spatial_r"].to_numpy()
            means.append(float(np.mean(vals)))
            sems.append(float(np.std(vals, ddof=1) / np.sqrt(len(vals))))
        means_arr, sems_arr = np.array(means), np.array(sems)
        lw = 2.3 if m == "Spike" else 1.55
        zord = 6 if m == "Spike" else 4
        if m in ("Spike", "No-Graph", "Graph-Free"):
            ax_b2.fill_between(gammas_pos, means_arr - sems_arr, means_arr + sems_arr, color=FILL_COLOR[m], alpha=0.38 if m == "Spike" else 0.22, linewidth=0, zorder=2)
        ax_b2.plot(
            gammas_pos,
            means_arr,
            color=EDGE_COLOR[m],
            linestyle=ls_m[m],
            marker=markers_m[m],
            markersize=6.2 if m == "Spike" else 5.0,
            markerfacecolor=FILL_COLOR[m],
            markeredgecolor=EDGE_COLOR[m],
            markeredgewidth=0.95,
            linewidth=lw,
            zorder=zord,
        )
    ax_b2.set_ylabel("Within-receiver r ↑", fontsize=11.5, labelpad=3)
    ax_b2.set_xlabel("Gating fraction γ", fontsize=11.2, labelpad=4)
    ax_b2.set_xticks(gammas_pos)
    ax_b2.set_xticklabels(["0.25", "0.5", "0.75", "1.0"], fontsize=10.2)
    ax_b2.set_xlim(0.21, 1.04)
    ax_b2.set_ylim(-0.04, 0.64)
    ax_b2.tick_params(axis="y", labelsize=10.2)

    # --- Panel c: Forest / Cleveland Lollipop Interval Plot ---
    ax_c1 = fig.add_axes([0.768, r1_bot, 0.098, r1_h])
    ax_c2 = fig.add_axes([0.882, r1_bot, 0.098, r1_h], sharey=ax_c1)
    high_g = exp1_scaf[exp1_scaf["gamma"].isin([0.75, 1.0])]
    y_c = np.arange(len(m_exp1))

    for ax_sub, col, x_lbl, ref_x, xlims, xticks in [
        (ax_c1, "cf_responder_auroc", "Responder AUC ↑", 0.5, (0.34, 1.00), [0.5, 0.75, 1.0]),
        (ax_c2, "cf_axis_spec_r", "Dual-axis r ↑", 0.0, (-0.18, 0.94), [0.0, 0.4, 0.8]),
    ]:
        style_box(ax_sub, grid_axis="both", full_frame=False)
        ax_sub.axvline(ref_x, color="#666666", linestyle="--", linewidth=0.85, zorder=2)
        for i, m in enumerate(m_exp1):
            vals = high_g[high_g["method"] == m][col].to_numpy()
            mean_v = float(np.mean(vals))
            sem_v = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
            ax_sub.plot([ref_x, mean_v], [i, i], color=EDGE_COLOR[m], linewidth=2.2, alpha=0.85, zorder=3)
            ax_sub.errorbar(
                mean_v,
                i,
                xerr=sem_v,
                fmt="none",
                ecolor="#222222",
                elinewidth=0.95,
                capsize=2.8,
                capthick=0.9,
                zorder=5,
            )
            jitter = np.linspace(-0.18, 0.18, len(vals))
            ax_sub.scatter(vals, np.full_like(vals, i) + jitter, s=13, facecolor=FILL_COLOR[m], edgecolor=EDGE_COLOR[m], linewidth=0.5, alpha=0.72, zorder=4)
            ax_sub.scatter([mean_v], [i], s=66, facecolor=FILL_COLOR[m], edgecolor=EDGE_COLOR[m], linewidth=1.3, zorder=6)
        ax_sub.set_xlim(*xlims)
        ax_sub.set_xticks(xticks)
        ax_sub.set_xlabel(x_lbl, fontsize=11.0, labelpad=4)
        ax_sub.tick_params(axis="x", labelsize=10.0)
        ax_sub.set_ylim(-0.55, len(m_exp1) - 0.45)

    ax_c1.set_yticks(y_c)
    ax_c1.set_yticklabels([DISPLAY_NAME[m] for m in m_exp1], fontsize=11.0)
    ax_c1.invert_yaxis()
    ax_c2.spines["left"].set_visible(False)
    ax_c2.tick_params(axis="y", length=0)
    plt.setp(ax_c2.get_yticklabels(), visible=False)

    # =========================================================================
    # ROW 2 (y = 0.375 .. 0.595): Cross-Individual & Single-Cell Cohorts (d, e, f)
    # =========================================================================
    r2_bot, r2_top = 0.378, 0.595
    r2_h = r2_top - r2_bot
    m_exp2 = ["Spike", "No-Graph", "Graph-Free", "Mean-shift", "CellOT", "Identity"]

    # --- Panel d: Vertical Quartile Box-and-Strip Plot ---
    ax_d = fig.add_axes([0.052, r2_bot, 0.215, r2_h])
    style_box(ax_d, grid_axis="y")
    ax_d.axhline(0.5, color="#777777", linestyle="--", linewidth=0.80, zorder=1)

    for i, m in enumerate(m_exp2):
        vals_all = exp2a_fold[exp2a_fold["method"] == m]["response_direction_auroc"].to_numpy()
        bp = ax_d.boxplot(
            [vals_all],
            positions=[i],
            widths=0.52,
            patch_artist=True,
            showfliers=False,
            whis=(0, 100),
            zorder=3,
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(FILL_COLOR[m])
            patch.set_edgecolor(EDGE_COLOR[m])
            patch.set_linewidth(1.0)
            if m == "Identity":
                patch.set_hatch("///")
        for elem in ("whiskers", "caps"):
            for line in bp[elem]:
                line.set_color(EDGE_COLOR[m])
                line.set_linewidth(0.95)
        for med in bp["medians"]:
            med.set_color("#111111")
            med.set_linewidth(1.25)

        wt_vals = exp2a_fold[(exp2a_fold["method"] == m) & (exp2a_fold["genotype"] == "WT")]["response_direction_auroc"].to_numpy()
        ps_vals = exp2a_fold[(exp2a_fold["method"] == m) & (exp2a_fold["genotype"] == "PSAPP")]["response_direction_auroc"].to_numpy()
        ax_d.scatter(np.full_like(wt_vals, i) - 0.09, wt_vals, marker="o", s=20, facecolor="#FFFFFF", edgecolor="#222222", linewidth=0.8, zorder=5, label="WT" if i == 0 else None)
        ax_d.scatter(np.full_like(ps_vals, i) + 0.09, ps_vals, marker="^", s=22, facecolor="#222222", edgecolor="#222222", linewidth=0.6, zorder=5, label="PSAPP" if i == 0 else None)

    ax_d.set_xticks(np.arange(len(m_exp2)))
    ax_d.set_xticklabels([DISPLAY_NAME[m] for m in m_exp2], fontsize=10.0, rotation=30, ha="right")
    ax_d.set_xlim(-0.55, len(m_exp2) - 0.45)
    ax_d.set_ylim(0.44, 0.785)
    ax_d.set_ylabel("Response-direction AUC ↑", fontsize=11.5)
    ax_d.tick_params(axis="y", labelsize=10.2)
    ax_d.legend(loc="lower left", frameon=False, fontsize=9.5, handletextpad=0.25, borderpad=0.20)

    # --- Panel e: Mouse Brain Single-Cell MERFISH Map + Zoom Inset + 2D Pareto Scatter ---
    p_mer_in = DRUG_EXP / "key_exp2b_singlecell_spatial_20261130/inputs/MERFISH_MouseBrain_LPS/F1/test.source.npz"
    p_mer_runs = DRUG_EXP / "key_exp2b_singlecell_spatial_20261130/runs/MERFISH_MouseBrain_LPS/F1/Spike"
    with np.load(p_mer_in, allow_pickle=True) as zm:
        m_sec = zm["sections"].astype(str)
        m_mask = m_sec == "MsBrainAgingSpatialDonor_6"
        m_coords = zm["coords"][m_mask]
        m_x0 = zm["x"][m_mask]
    m_pred = np.mean([np.load(p_mer_runs / f"seed_{s}" / "test_pred.npz", allow_pickle=True)["X"][m_mask] for s in (41, 42, 43)], axis=0)
    m_shift = np.linalg.norm(m_pred - m_x0, axis=1) / np.sqrt(m_x0.shape[1])
    vmin_m, vmax_m = float(np.percentile(m_shift, 3)), float(np.percentile(m_shift, 98))

    ax_e_map = fig.add_axes([0.284, r2_bot + 0.006, 0.126, r2_h - 0.012])
    ax_e_map.axis("off")
    im_e = ax_e_map.scatter(m_coords[:, 0], m_coords[:, 1], c=m_shift, s=3.8, cmap=cmap_seq_blue, vmin=vmin_m, vmax=vmax_m, linewidths=0, rasterized=True)
    mx0, mx1 = float(m_coords[:, 0].min()), float(m_coords[:, 0].max())
    my0, my1 = float(m_coords[:, 1].min()), float(m_coords[:, 1].max())
    mpad_x, mpad_y = 0.04 * (mx1 - mx0), 0.08 * (my1 - my0)
    ax_e_map.set_xlim(mx0 - mpad_x, mx1 + mpad_x)
    ax_e_map.set_ylim(my0 - mpad_y * 1.35, my1 + mpad_y * 0.55)
    ax_e_map.set_aspect("equal")
    ax_e_map.set_title("MERFISH", fontsize=10.8, pad=4, color="#222222")

    zx0, zx1, zy0, zy1 = 2780.0, 3130.0, 2820.0, 3170.0
    ax_e_map.add_patch(mpatches.Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, edgecolor="#222222", linewidth=0.85))
    sb_x0 = mx0 + 15.0
    sb_y0 = my0 - mpad_y * 0.72
    ax_e_map.plot([sb_x0, sb_x0 + 300], [sb_y0, sb_y0], color="#111111", linewidth=1.8)
    ax_e_map.text(sb_x0 + 150, sb_y0 + 38, "300 µm", ha="center", va="bottom", fontsize=8.5, color="#111111")

    ax_e_ins = fig.add_axes([0.368, r2_bot + 0.010, 0.040, 0.064])
    ax_e_ins.set_facecolor("#FFFFFF")
    for sp in ax_e_ins.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.82)
        sp.set_color("#222222")
    zmask = (m_coords[:, 0] >= zx0) & (m_coords[:, 0] <= zx1) & (m_coords[:, 1] >= zy0) & (m_coords[:, 1] <= zy1)
    ax_e_ins.scatter(m_coords[zmask, 0], m_coords[zmask, 1], c=m_shift[zmask], s=14.5, cmap=cmap_seq_blue, vmin=vmin_m, vmax=vmax_m, edgecolors="#222222", linewidths=0.25)
    ax_e_ins.set_xlim(zx0, zx1)
    ax_e_ins.set_ylim(zy0, zy1)
    ax_e_ins.set_xticks([])
    ax_e_ins.set_yticks([])

    ax_cb_e = fig.add_axes([0.414, r2_bot + 0.028, 0.0070, r2_h - 0.056])
    cb_e = fig.colorbar(im_e, cax=ax_cb_e, orientation="vertical")
    cb_e.set_ticks([round(vmin_m, 2), round(vmax_m, 2)])
    cb_e.ax.tick_params(labelsize=8.6, length=1.8, pad=1.4)
    cb_e.outline.set_visible(False)
    cb_e.set_label("LPS shift RMS", fontsize=9.2, labelpad=2.0)

    ax_e_sc = fig.add_axes([0.492, r2_bot, 0.132, r2_h])
    style_box(ax_e_sc)
    mer_fd = exp2b_fold[exp2b_fold["dataset"] == "MERFISH_MouseBrain_LPS"]
    for m in m_exp2:
        sub = mer_fd[mer_fd["method"] == m]
        xs = sub["standardized_response_rmse"].to_numpy()
        ys = sub["response_direction_auroc"].to_numpy()
        xm, ym = float(np.mean(xs)), float(np.mean(ys))
        xsd, ysd = float(np.std(xs, ddof=1)), float(np.std(ys, ddof=1))
        ax_e_sc.scatter(xs, ys, s=16, facecolor=FILL_COLOR[m], edgecolor=EDGE_COLOR[m], linewidth=0.5, alpha=0.65, zorder=3)
        ax_e_sc.errorbar(xm, ym, xerr=xsd, yerr=ysd, fmt="none", ecolor=EDGE_COLOR[m], elinewidth=1.0, capsize=2.5, zorder=4)
        ax_e_sc.scatter([xm], [ym], s=85 if m == "Spike" else 65, marker="o", facecolor=FILL_COLOR[m], edgecolor=EDGE_COLOR[m], linewidth=1.35, zorder=6 if m == "Spike" else 5)

    ax_e_sc.set_xlim(0.11, 0.295)
    ax_e_sc.set_ylim(0.46, 0.945)
    ax_e_sc.set_xlabel("Std. response RMSE ↓", fontsize=11.0, labelpad=4)
    ax_e_sc.set_ylabel("Direction AUC ↑", fontsize=11.2, labelpad=2)
    ax_e_sc.tick_params(labelsize=9.8)

    # --- Panel f: Human BCC 10x Xenium Subcellular Map + Zoom Inset + Grouped Columns ---
    p_xen_in = DRUG_EXP / "key_exp2b_singlecell_spatial_20261130/inputs/Xenium_HumanBCC_PD1/F1_test_su007/test.source.npz"
    p_xen_runs = DRUG_EXP / "key_exp2b_singlecell_spatial_20261130/runs/Xenium_HumanBCC_PD1/F1_test_su007/Spike"
    with np.load(p_xen_in, allow_pickle=True) as zx:
        x_coords = zx["coords"]
        x_x0 = zx["x"]
    x_pred = np.mean([np.load(p_xen_runs / f"seed_{s}" / "test_pred.npz", allow_pickle=True)["X"] for s in (41, 42, 43)], axis=0)
    x_shift = np.linalg.norm(x_pred - x_x0, axis=1) / np.sqrt(x_x0.shape[1])
    vmin_x, vmax_x = float(np.percentile(x_shift, 3)), float(np.percentile(x_shift, 98))

    ax_f_map = fig.add_axes([0.642, r2_bot + 0.006, 0.124, r2_h - 0.012])
    ax_f_map.axis("off")
    im_f = ax_f_map.scatter(x_coords[:, 0], x_coords[:, 1], c=x_shift, s=3.0, cmap=cmap_seq_plum, vmin=vmin_x, vmax=vmax_x, linewidths=0, rasterized=True)
    fx0, fx1 = float(x_coords[:, 0].min()), float(x_coords[:, 0].max())
    fy0, fy1 = float(x_coords[:, 1].min()), float(x_coords[:, 1].max())
    fpad_x, fpad_y = 0.04 * (fx1 - fx0), 0.08 * (fy1 - fy0)
    ax_f_map.set_xlim(fx0 - fpad_x, fx1 + fpad_x)
    ax_f_map.set_ylim(fy0 - fpad_y * 1.35, fy1 + fpad_y * 0.55)
    ax_f_map.set_aspect("equal")
    ax_f_map.set_title("10x Xenium", fontsize=10.8, pad=4, color="#222222")

    xx0, xx1, xy0, xy1 = 1580.0, 1730.0, 1460.0, 1610.0
    ax_f_map.add_patch(mpatches.Rectangle((xx0, xy0), xx1 - xx0, xy1 - xy0, fill=False, edgecolor="#222222", linewidth=0.85))
    sbx = fx0 + 10.0
    sby = fy0 - fpad_y * 0.72
    ax_f_map.plot([sbx, sbx + 150], [sby, sby], color="#111111", linewidth=1.8)
    ax_f_map.text(sbx + 75, sby + 18, "150 µm", ha="center", va="bottom", fontsize=8.5, color="#111111")

    ax_f_ins = fig.add_axes([0.725, r2_bot + 0.010, 0.040, 0.064])
    ax_f_ins.set_facecolor("#FFFFFF")
    for sp in ax_f_ins.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.82)
        sp.set_color("#222222")
    xzmask = (x_coords[:, 0] >= xx0) & (x_coords[:, 0] <= xx1) & (x_coords[:, 1] >= xy0) & (x_coords[:, 1] <= xy1)
    ax_f_ins.scatter(x_coords[xzmask, 0], x_coords[xzmask, 1], c=x_shift[xzmask], s=14.0, cmap=cmap_seq_plum, vmin=vmin_x, vmax=vmax_x, edgecolors="#222222", linewidths=0.25)
    ax_f_ins.set_xlim(xx0, xx1)
    ax_f_ins.set_ylim(xy0, xy1)
    ax_f_ins.set_xticks([])
    ax_f_ins.set_yticks([])

    ax_cb_f = fig.add_axes([0.770, r2_bot + 0.028, 0.0070, r2_h - 0.056])
    cb_f = fig.colorbar(im_f, cax=ax_cb_f, orientation="vertical")
    cb_f.set_ticks([round(vmin_x, 2), round(vmax_x, 2)])
    cb_f.ax.tick_params(labelsize=8.6, length=1.8, pad=1.4)
    cb_f.outline.set_visible(False)
    cb_f.set_label("Anti-PD-1 shift RMS", fontsize=9.2, labelpad=2.0)

    ax_f_c1 = fig.add_axes([0.832, r2_bot, 0.062, r2_h])
    ax_f_c2 = fig.add_axes([0.922, r2_bot, 0.062, r2_h])
    xen_ds = exp2b_ds[exp2b_ds["dataset"] == "Xenium_HumanBCC_PD1"]
    xen_fd = exp2b_fold[exp2b_fold["dataset"] == "Xenium_HumanBCC_PD1"]

    for ax_sub, col, y_lbl, ylims, ref_y in [
        (ax_f_c1, "response_rmse", "Resp. RMSE ↓", (0.0, 1.42), None),
        (ax_f_c2, "response_direction_auroc", "Direction AUC ↑", (0.42, 0.86), 0.5),
    ]:
        style_box(ax_sub, grid_axis="y")
        if ref_y is not None:
            ax_sub.axhline(ref_y, color="#777777", linestyle="--", linewidth=0.8, zorder=1)
        for i, m in enumerate(m_exp2):
            mv = float(xen_ds[xen_ds["method"] == m][col].iloc[0])
            fvals = xen_fd[xen_fd["method"] == m][col].to_numpy()
            sem_f = float(np.std(fvals, ddof=1) / np.sqrt(len(fvals)))
            ax_sub.bar(
                i,
                mv,
                width=0.70,
                facecolor=FILL_COLOR[m],
                edgecolor=EDGE_COLOR[m],
                linewidth=0.95,
                hatch="///" if m == "Identity" else None,
                zorder=3,
            )
            ax_sub.errorbar(i, mv, yerr=sem_f, fmt="none", ecolor="#222222", elinewidth=0.85, capsize=2.0, zorder=5)
            ax_sub.scatter(np.full_like(fvals, i), fvals, s=11, color="#222222", alpha=0.72, zorder=4)
        ax_sub.set_ylim(*ylims)
        ax_sub.set_xlim(-0.65, len(m_exp2) - 0.35)
        ax_sub.set_xticks([])
        ax_sub.set_title(y_lbl, fontsize=10.3, pad=5, color="#181818")
        ax_sub.tick_params(axis="y", labelsize=9.5, pad=1.5)

    # =========================================================================
    # ROW 3 (y = 0.060 .. 0.275): Single-Cell Contrast & Scaling Laws (g, h)
    # =========================================================================
    r3_bot, r3_top = 0.060, 0.275
    r3_h = r3_top - r3_bot

    # --- Panel g: Figure 2b-style Dot-and-Whisker Strip with Spike Dashed Reference Line ---
    ax_g1 = fig.add_axes([0.088, r3_bot, 0.165, r3_h])
    ax_g2 = fig.add_axes([0.275, r3_bot, 0.165, r3_h], sharey=ax_g1)
    y_e2 = np.arange(len(m_exp2))

    for ax_sub, ds_key, sub_hdr, xlims, xticks in [
        (ax_g1, "MERFISH_MouseBrain_LPS", "MERFISH", (0.192, 0.326), [0.21, 0.25, 0.29]),
        (ax_g2, "Xenium_HumanBCC_PD1", "10x Xenium", (0.165, 0.254), [0.18, 0.21, 0.24]),
    ]:
        style_box(ax_sub, grid_axis="both", full_frame=False)
        sub_d = exp2b_ds[exp2b_ds["dataset"] == ds_key]
        sub_f = exp2b_fold[exp2b_fold["dataset"] == ds_key]
        spike_ref = float(sub_d[sub_d["method"] == "Spike"]["neighborhood_contrast_rmse"].iloc[0])
        ax_sub.axvline(spike_ref, color=EDGE_COLOR["Spike"], linestyle="--", linewidth=0.95, alpha=0.85, zorder=2)

        for i, m in enumerate(m_exp2):
            mv = float(sub_d[sub_d["method"] == m]["neighborhood_contrast_rmse"].iloc[0])
            fvals = sub_f[sub_f["method"] == m]["neighborhood_contrast_rmse"].dropna().to_numpy()
            sd_v = float(np.std(fvals, ddof=1)) if len(fvals) > 1 else 0.0
            ax_sub.errorbar(mv, i, xerr=sd_v, fmt="none", ecolor="#333333", elinewidth=0.9, capsize=2.6, zorder=4)
            if len(fvals) > 0:
                ax_sub.scatter(fvals, np.full_like(fvals, i) + np.linspace(-0.14, 0.14, len(fvals)), s=15, facecolor=FILL_COLOR[m], edgecolor=EDGE_COLOR[m], linewidth=0.6, alpha=0.78, zorder=3)
            ax_sub.scatter([mv], [i], s=70, facecolor=FILL_COLOR[m], edgecolor=EDGE_COLOR[m], linewidth=1.3, zorder=6)

        ax_sub.set_xlim(*xlims)
        ax_sub.set_xticks(xticks)
        ax_sub.set_title(sub_hdr, fontsize=10.8, pad=5, color="#222222")
        ax_sub.set_xlabel("Neighborhood RMSE ↓", fontsize=11.0, labelpad=4)
        ax_sub.tick_params(axis="x", labelsize=10.0)
        ax_sub.set_ylim(-0.55, len(m_exp2) - 0.45)

    ax_g1.set_yticks(y_e2)
    ax_g1.set_yticklabels([DISPLAY_NAME[m] for m in m_exp2], fontsize=11.0)
    ax_g1.invert_yaxis()
    ax_g2.spines["left"].set_visible(False)
    ax_g2.tick_params(axis="y", length=0)
    plt.setp(ax_g2.get_yticklabels(), visible=False)

    # --- Panel h: VirTues Fig. 1e-Style Scaling Laws (Dual-Axis Compute + RSS Bubble Curve) ---
    ax_h1 = fig.add_axes([0.520, r3_bot, 0.195, r3_h])
    ax_h2 = fig.add_axes([0.790, r3_bot, 0.190, r3_h])

    cells_k = exp2b_scale["n_single_cells"].to_numpy() / 1000.0
    t_train = exp2b_scale["train_200steps_seconds"].to_numpy()
    t_graph_inf = (exp2b_scale["graph_build_seconds"] + exp2b_scale["inference_seconds"]).to_numpy()
    edges_k = exp2b_scale["n_active_lr_edges"].to_numpy() / 1000.0
    rss_mb = exp2b_scale["rss_memory_mb"].to_numpy()

    style_box(ax_h1, full_frame=False)
    ax_h1.spines["left"].set_color(EDGE_COLOR["Spike"])
    ax_h1_r = ax_h1.twinx()
    for side in ("top", "bottom", "left"):
        ax_h1_r.spines[side].set_visible(False)
    ax_h1_r.spines["right"].set_visible(True)
    ax_h1_r.spines["right"].set_color(EDGE_COLOR["No-Graph"])
    ax_h1_r.spines["right"].set_linewidth(0.68)

    l1 = ax_h1.plot(
        cells_k,
        t_train,
        color=EDGE_COLOR["Spike"],
        linestyle="-",
        marker="o",
        markersize=6.2,
        markerfacecolor=FILL_COLOR["Spike"],
        markeredgecolor=EDGE_COLOR["Spike"],
        markeredgewidth=1.0,
        linewidth=2.2,
        label="200-step train",
        zorder=5,
    )
    l2 = ax_h1_r.plot(
        cells_k,
        t_graph_inf,
        color=EDGE_COLOR["No-Graph"],
        linestyle="--",
        marker="D",
        markersize=5.4,
        markerfacecolor=FILL_COLOR["No-Graph"],
        markeredgecolor=EDGE_COLOR["No-Graph"],
        markeredgewidth=1.0,
        linewidth=1.9,
        label="Graph + infer",
        zorder=4,
    )
    ax_h1.set_xlabel("No. of single cells (×10³)", fontsize=11.0, labelpad=4)
    ax_h1.set_ylabel("Training time (s) ↓", fontsize=11.0, color=EDGE_COLOR["Spike"])
    ax_h1_r.set_ylabel("Graph + infer (s) ↓", fontsize=10.8, color=EDGE_COLOR["No-Graph"])
    ax_h1.set_xticks([1, 5, 10, 15, 20])
    ax_h1.set_xlim(0.0, 21.5)
    ax_h1.set_ylim(0.0, 94.0)
    ax_h1_r.set_ylim(0.0, 1.65)
    ax_h1.tick_params(axis="both", labelsize=10.0)
    ax_h1_r.tick_params(axis="y", labelsize=9.8, colors=EDGE_COLOR["No-Graph"])
    ax_h1.legend(l1 + l2, [h.get_label() for h in l1 + l2], loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="none", framealpha=0.82, fontsize=9.8, handlelength=1.8)

    style_box(ax_h2, full_frame=False)
    ax_h2.plot(cells_k, edges_k, color=EDGE_COLOR["Spike"], linewidth=1.8, linestyle="-", zorder=3)
    bubble_sizes = (rss_mb / 250.0) ** 2 * 230.0
    ax_h2.scatter(
        cells_k,
        edges_k,
        s=bubble_sizes,
        facecolor=FILL_COLOR["Spike"],
        edgecolor=EDGE_COLOR["Spike"],
        linewidth=1.25,
        alpha=0.88,
        zorder=5,
    )

    # Clean miniature bubble-size legend in upper-left (no text callouts cluttering points)
    rss_handles = [
        plt.scatter([], [], s=(mb / 250.0) ** 2 * 230.0, facecolor=FILL_COLOR["Spike"], edgecolor=EDGE_COLOR["Spike"], linewidth=1.1, label=f"{mb} MB")
        for mb in (150, 250)
    ]
    leg_rss = ax_h2.legend(handles=rss_handles, title="Peak RSS", loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="none", framealpha=0.82, fontsize=9.4, title_fontsize=9.6, labelspacing=0.6, handletextpad=0.6)
    leg_rss._legend_box.align = "left"

    ax_h2.set_xlabel("No. of single cells (×10³)", fontsize=11.0, labelpad=4)
    ax_h2.set_ylabel("Active LR edges (×10³)", fontsize=11.0)
    ax_h2.set_xticks([1, 5, 10, 15, 20])
    ax_h2.set_xlim(-0.5, 22.0)
    ax_h2.set_ylim(-8, 215)
    ax_h2.tick_params(labelsize=10.0)

    # Panel letter coordinates in figure fraction (0..1, origin bottom-left)
    label_specs = [
        ("a", 0.010, 0.942),
        ("b", 0.336, 0.942),
        ("c", 0.708, 0.942),
        ("d", 0.010, 0.616),
        ("e", 0.278, 0.616),
        ("f", 0.636, 0.616),
        ("g", 0.010, 0.296),
        ("h", 0.472, 0.296),
    ]

    svg_buf = io.BytesIO()
    fig.savefig(svg_buf, format="svg")
    page_w_px, page_h_px = int(fig_w * 100), int(fig_h * 100)
    drawio_labels = [
        (ltr, fx * page_w_px, (1.0 - fy) * page_h_px - 5.0)
        for ltr, fx, fy in label_specs
    ]
    drawio_xml = make_drawio_from_svg_and_labels(
        svg_buf.getvalue(),
        page_w_px,
        page_h_px,
        drawio_labels,
        diagram_id="figure5",
        diagram_name="Figure 5 — Niche benchmark and single-cell cross-individual generalization",
    )
    (FIG_DIR / "Figure5_generalization.drawio").write_text(drawio_xml, encoding="utf-8")

    for ltr, fx, fy in label_specs:
        fig.text(fx, fy, ltr, fontsize=20.0, fontweight="bold", ha="left", va="top", color="#000000")

    fig.savefig(FIG_DIR / "Figure5_generalization.pdf")
    fig.savefig(FIG_DIR / "Figure5_generalization.svg")
    fig.savefig(FIG_DIR / "Figure5_generalization.png", dpi=350)
    plt.close(fig)
    print("Saved redesigned Figure5_generalization.{pdf,png,svg,drawio}")


if __name__ == "__main__":
    build_figure6()
