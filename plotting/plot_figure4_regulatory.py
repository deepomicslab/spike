#!/usr/bin/env python3
"""Build Nature / Figure-6 / VirTues-style Figure 4 (Figure4_regulatory, v2)
in 4 editable formats (.pdf, .png, .svg, .drawio) + standalone English caption."""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines

from style_common import (
    CELLTYPE_EDGE,
    CELLTYPE_FILL,
    CMAP_DIV,
    CMAP_SEQ_BLUE,
    CMAP_SEQ_PLUM,
    DRUG_OUT,
    METHOD_EDGE,
    METHOD_FILL,
    SCRATCH_DIR,
    SPIKE_ROOT,
    add_spatial_zoom_inset,
    configure_nature_rc,
    draw_bezier_curve,
    export_and_audit_figure,
    style_box,
)


def hex_to_rgb01(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=float) / 255.0


def main() -> None:
    configure_nature_rc()

    supp_tabs = SPIKE_ROOT / "SupplementaryTables"
    psapp_comm = DRUG_OUT / "manuscript_completion_no_figure5_20261113/PSAPP_communication"
    mc38_dir = DRUG_OUT / "mc38_reprogramming_lr_20261112"
    scratch_root = SCRATCH_DIR.parent

    df_psapp_sp = pd.read_csv(psapp_comm / "NCAM1_spots.csv")
    ctrl_spots = df_psapp_sp[df_psapp_sp["drug"] == "control"].copy()

    df_mod = pd.read_csv(supp_tabs / "TableS5_modules_complete.csv")
    df_mod_spike = df_mod[df_mod["Method"] == "spike"].sort_values("Mod_Num").reset_index(drop=True)
    mod_short = [
        "Hypoxia\nresponse",
        "Metabolism",
        "Epithelial\ndev.",
        "Ear dev.",
        "Macromol.\ncatabolism",
        "Cornified\nenvelope",
        "Mitotic\ndivision",
    ]

    df_go10 = pd.read_csv(DRUG_OUT / "tf_target_enrichment_20261126/Figure4C_ten_terms.csv").sort_values("row").reset_index(drop=True)

    verified_45 = json.loads((scratch_root / "verified_fig4_fig5_arrays.json").read_text(encoding="utf-8"))
    f4d_info = verified_45["fig4d"]

    df_prog_anim = pd.read_csv(mc38_dir / "fold1_animal_readouts_20261113/program_animal_scores.csv")
    df_pred_sp = pd.read_csv(mc38_dir / "fold1_spatial_bars_v3_20261113/predicted_spatial_example.csv")
    df_obs_sp = pd.read_csv(mc38_dir / "fold1_spatial_bars_v3_20261113/observed_spatial_example.csv")
    df_lr6 = pd.read_csv(mc38_dir / "fold1_spatial_bars_v3_20261113/displayed_lr_bars.csv")
    df_chain_v = pd.read_csv(mc38_dir / "fold1_a_statistics_v10_20261113/displayed_chain_values.csv")

    fig_w, fig_h = 18.2, 15.2
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=350)

    # =========================================================================
    # ROW 1 (y = 0.805 .. 0.968):
    #   a: PSAPP Cell-Type Map + Corner Zoom Inset
    #   b: VirTues Fig. 1b-Style Polar Nightingale Radial Sector Plot (7 Modules)
    #   c: Overlap-Scaled Bubble + Shaded Guide Enrichment Plot (10 GO/Reactome Terms)
    # =========================================================================
    r1_bot, r1_h = 0.806, 0.160

    # --- Panel a: PSAPP Control Spatial Cell Types + Top-Right Magnified Zoom Inset ---
    ax_a = fig.add_axes([0.024, r1_bot, 0.148, r1_h])
    style_box(ax_a, grid_axis=None, full_frame=True)
    ax_a.set_facecolor("#FAFBFD")
    ct_specs = [
        ("Astrocyte", "Astrocyte"),
        ("Cajal-Retzius Cell", "Cajal–Retzius"),
        ("Neuron", "Neuron"),
        ("Oligodendrocyte", "Oligodendrocyte"),
        ("Hypothalamic Ependymal Cell", "Ependymal"),
        ("Schwann Cell", "Schwann cell"),
    ]
    a_handles = []
    ctrl_spots["fill_hex"] = ctrl_spots["cell_type"].map(lambda c: CELLTYPE_FILL.get(c, "#E2E8F0"))
    for raw_c, disp_c in ct_specs:
        sub_c = ctrl_spots[ctrl_spots["cell_type"] == raw_c]
        ax_a.scatter(
            sub_c["x"], sub_c["y"],
            s=5.8,
            facecolor=CELLTYPE_FILL[raw_c],
            edgecolor=CELLTYPE_EDGE[raw_c],
            linewidths=0.30, zorder=3,
        )
        a_handles.append(
            mlines.Line2D([], [], marker="o", linestyle="", markersize=6.4, markerfacecolor=CELLTYPE_FILL[raw_c], markeredgecolor=CELLTYPE_EDGE[raw_c], markeredgewidth=0.85, label=disp_c)
        )

    x_min_a, x_max_a = float(ctrl_spots["x"].min()), float(ctrl_spots["x"].max())
    y_min_a, y_max_a = float(ctrl_spots["y"].min()), float(ctrl_spots["y"].max())
    ax_a.set_xlim(x_min_a - 100, x_max_a + 780)
    ax_a.set_ylim(y_max_a + 100, y_min_a - 440)
    ax_a.set_xticks([])
    ax_a.set_yticks([])
    add_spatial_zoom_inset(
        fig,
        ax_a,
        ctrl_spots["x"].to_numpy(),
        ctrl_spots["y"].to_numpy(),
        ctrl_spots["fill_hex"].to_numpy(),
        roi_bounds=(1150.0, 1950.0, 1280.0, 2080.0),
        inset_frac=(0.60, 0.56, 0.37, 0.40),
        cmap=None,
        s_zoom=14.0,
        invert_y=True,
    )
    ax_a.legend(handles=a_handles, loc="center left", bbox_to_anchor=(1.02, 0.50), frameon=False, fontsize=8.3, handletextpad=0.35, labelspacing=0.45)

    # --- Panel b: VirTues Fig. 1b-Inspired Polar Nightingale Rose Plot of 7 Modules ---
    ax_b = fig.add_axes([0.335, r1_bot - 0.008, 0.200, r1_h + 0.014], projection="polar")
    ax_b.set_facecolor("#FAFBFD")
    ax_b.set_theta_zero_location("N")
    ax_b.set_theta_direction(-1)

    n_mod = len(df_mod_spike)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_mod, endpoint=False)
    width_th = (2.0 * np.pi / n_mod) * 0.80
    radii_b = np.maximum(0.08, df_mod_spike["Log_P"].to_numpy(dtype=float))
    ratios_b = df_mod_spike["Overlap_Count"].to_numpy(dtype=float) / df_mod_spike["Cluster_Size"].to_numpy(dtype=float)

    for th, rad, rat, (_, row), m_lbl in zip(thetas, radii_b, ratios_b, df_mod_spike.iterrows(), mod_short):
        rgba = CMAP_SEQ_BLUE(0.25 + 0.70 * min(1.0, rat / 0.50))
        fc_hex = "#{:02X}{:02X}{:02X}".format(int(rgba[0] * 255), int(rgba[1] * 255), int(rgba[2] * 255))
        ax_b.bar(th, rad, width=width_th, bottom=0.06, facecolor=fc_hex, edgecolor=METHOD_EDGE["Spike"], linewidth=0.95, alpha=0.92, zorder=4)
        frac_txt = f"{int(row['Overlap_Count'])}/{int(row['Cluster_Size'])}"
        r_lbl = max(rad + 0.34, 0.62)
        ax_b.text(
            th, r_lbl, f"{m_lbl}\n({frac_txt})",
            ha="center", va="center", fontsize=6.9, color="#1E293B",
            fontweight="bold" if rad > 0.7 else "normal",
            bbox=dict(boxstyle="round,pad=0.10", facecolor="#FAFBFD", edgecolor="none", alpha=0.82),
            zorder=6,
        )

    ax_b.set_ylim(0.0, 1.56)
    ax_b.set_yticks([0.4, 0.8, 1.2])
    ax_b.set_yticklabels(["0.4", "0.8", "1.2"], fontsize=6.6, color="#64748B")
    ax_b.set_xticks([])
    ax_b.grid(True, color="#DCE4EC", linestyle="--", linewidth=0.65)
    ax_b.spines["polar"].set_color("#94A3B8")
    ax_b.spines["polar"].set_linewidth(0.75)

    # --- Panel c: Overlap-Scaled Bubble + Pastel Bar Envelope for GO/Reactome Enrichment ---
    ax_c = fig.add_axes([0.742, r1_bot, 0.238, r1_h])
    style_box(ax_c, grid_axis="x")
    ys_c = np.arange(len(df_go10))
    vals_c = -np.log10(df_go10["S5_library_p"].to_numpy(dtype=float))
    ov_c = df_go10["S5_library_overlap"].to_numpy(dtype=float)

    ax_c.barh(
        ys_c, vals_c, height=0.46,
        facecolor=METHOD_FILL["scGen"], edgecolor=METHOD_EDGE["scGen"],
        alpha=0.55, linewidth=0.75, zorder=2,
    )
    ax_c.scatter(
        vals_c, ys_c,
        s=22.0 + ov_c * 5.2,
        c=vals_c, cmap=CMAP_SEQ_PLUM, vmin=4.5, vmax=8.0,
        edgecolors="#3B1D52", linewidths=0.85, zorder=5,
    )
    for yi, row in df_go10.iterrows():
        ax_c.text(vals_c[yi] + 0.24, yi, f"n={int(row['S5_library_overlap'])}", fontsize=7.5, va="center", color="#334155")

    ax_c.set_yticks(ys_c)
    ax_c.set_yticklabels(df_go10["short_label"].tolist(), fontsize=8.0)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0.0, 9.0)
    ax_c.set_xticks([0, 2, 4, 6, 8])
    ax_c.tick_params(axis="x", labelsize=8.5)
    ax_c.set_xlabel("-log10(unadjusted enrichment P)", fontsize=9.2, labelpad=3)

    # =========================================================================
    # ROW 2 (y = 0.576 .. 0.742): Panel d — 5-Method 12x14 Ligand x Target Heatmaps
    # =========================================================================
    r2_bot, r2_h = 0.576, 0.148
    ligands_d = f4d_info["ligands"]
    targets_d = f4d_info["targets"]
    methods_d = f4d_info["methods"]
    w_d = 0.166
    gap_d = 0.017
    left_d0 = 0.052

    im_d = None
    for idx_m, m_name in enumerate(methods_d):
        ax_d = fig.add_axes([left_d0 + idx_m * (w_d + gap_d), r2_bot, w_d, r2_h])
        mat = np.array(f4d_info["matrices"][m_name], dtype=float)
        im_d = ax_d.imshow(mat, aspect="auto", cmap=CMAP_SEQ_PLUM, vmin=0.0, vmax=1.0, interpolation="nearest")
        ax_d.set_xticks(np.arange(-0.5, len(targets_d), 1), minor=True)
        ax_d.set_yticks(np.arange(-0.5, len(ligands_d), 1), minor=True)
        ax_d.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=0.45)
        ax_d.tick_params(which="minor", bottom=False, left=False)
        for side in ("top", "right", "bottom", "left"):
            ax_d.spines[side].set_visible(True)
            ax_d.spines[side].set_color("#444444")
            ax_d.spines[side].set_linewidth(0.70)

        ax_d.set_xticks(range(len(targets_d)))
        ax_d.set_xticklabels(targets_d, rotation=90, fontsize=7.3)
        ax_d.xaxis.tick_top()
        ax_d.tick_params(axis="x", length=0, pad=1.5)
        ax_d.set_yticks(range(len(ligands_d)))
        if idx_m == 0:
            ax_d.set_yticklabels(ligands_d, fontsize=7.8)
            ax_d.set_ylabel("Ligand", fontsize=9.2, color="#9A3412", fontweight="bold")
        else:
            ax_d.set_yticklabels([])
        ax_d.tick_params(axis="y", length=0, pad=2)
        ax_d.text(
            0.5, 1.30, m_name,
            transform=ax_d.transAxes,
            fontsize=10.5, fontweight="bold",
            color=METHOD_EDGE["Spike"] if m_name == "Spike" else "#181818",
            ha="center", va="bottom",
        )

    ax_cb_d = fig.add_axes([0.960, r2_bot + 0.010, 0.009, r2_h - 0.020])
    cb_d = fig.colorbar(im_d, cax=ax_cb_d, orientation="vertical")
    cb_d.set_ticks([0.0, 0.25, 0.50, 0.75, 1.00])
    cb_d.outline.set_linewidth(0.55)
    cb_d.ax.tick_params(labelsize=7.8, length=2.0)
    cb_d.set_label("Relative path support", fontsize=8.8, labelpad=3)

    # =========================================================================
    # ROW 3 (y = 0.308 .. 0.534):
    #   e: Smooth Cubic Bezier Alluvial Cascades (Spike vs State)
    #   f: Figure 6d/f Slim Contiguous Program Score Columns + Animal Circles
    # =========================================================================
    ax_e = fig.add_axes([0.022, 0.306, 0.688, 0.236])
    ax_e.set_xlim(0, 2352)
    ax_e.set_ylim(655, -10)
    ax_e.axis("off")

    r4e = ET.parse(scratch_root / "fig4_panel_E.svg").getroot()
    orig_colorbar_rects = [
        el for el in r4e
        if el.tag.endswith("rect") and float(el.attrib.get("y", 0)) > 580 and float(el.attrib.get("height", 0)) < 25
    ]
    orig_colorbar_rects.sort(key=lambda el: float(el.attrib["x"]))
    orig_lut_rgb = np.array([hex_to_rgb01(el.attrib["fill"]) for el in orig_colorbar_rects])
    lut_t = np.linspace(0.0, 1.0, len(orig_lut_rgb))

    def map_node_color(hex_c: str) -> str:
        rgb = hex_to_rgb01(hex_c)
        idx = int(np.argmin(np.sum((orig_lut_rgb - rgb) ** 2, axis=1)))
        rgba = CMAP_DIV(float(lut_t[idx]))
        return "#{:02X}{:02X}{:02X}".format(int(rgba[0] * 255), int(rgba[1] * 255), int(rgba[2] * 255))

    for card_x, card_w in [(10, 1148), (1194, 1148)]:
        ax_e.add_patch(
            mpatches.FancyBboxPatch(
                (card_x, 54), card_w, 512,
                boxstyle="round,pad=0.0,rounding_size=14",
                facecolor="#FAFBFD", edgecolor="#D8E0E8", linewidth=0.85, zorder=1,
            )
        )

    for el in r4e:
        tag = el.tag.split("}")[-1]
        if tag == "path":
            d_str = el.attrib.get("d", "")
            m_ln = re.match(r"M\s*([-\d.]+)\s+([-\d.]+)\s+L\s*([-\d.]+)\s+([-\d.]+)", d_str)
            if m_ln:
                x1, y1, x2, y2 = map(float, m_ln.groups())
                if max(y1, y2) > 570:
                    continue
                st_col = el.attrib.get("stroke", "#b4b2bc").lower()
                is_strong = st_col not in ("#b4b2bc", "#777777", "#888888")
                draw_bezier_curve(
                    ax_e, x1, y1, x2, y2,
                    color="#7E5290" if is_strong else "#CBD5E1",
                    lw=1.55 if is_strong else 0.72,
                    alpha=0.92 if is_strong else 0.60,
                    zorder=4 if is_strong else 2,
                )
        elif tag == "rect":
            rx = float(el.attrib.get("x", 0))
            ry = float(el.attrib.get("y", 0))
            rw = float(el.attrib.get("width", 0))
            rh = float(el.attrib.get("height", 0))
            fill_c = el.attrib.get("fill", "#ffffff")
            if fill_c.lower() == "#eeeeee" or ry > 580:
                continue
            mapped_fc = map_node_color(fill_c)
            ax_e.add_patch(
                mpatches.Rectangle((rx, ry), rw, rh, facecolor=mapped_fc, edgecolor="#334155", linewidth=0.45, zorder=5)
            )
        elif tag == "text":
            txt = "".join(el.itertext()).strip()
            if not txt:
                continue
            tx = float(el.attrib.get("x", 0))
            ty = float(el.attrib.get("y", 0))
            if ty > 575:
                continue
            fs_svg = float(el.attrib.get("font-size", 20))
            anch = {"start": "left", "middle": "center", "end": "right"}.get(el.attrib.get("text-anchor", "start"), "left")
            fw = "bold" if el.attrib.get("font-weight") == "bold" else "normal"
            t_col = METHOD_EDGE["Spike"] if txt == "Spike" else ("#1E293B" if fw == "bold" else "#222222")
            ax_e.text(tx, ty - 4, txt, fontsize=fs_svg * 0.34, fontweight=fw, ha=anch, va="center", color=t_col, zorder=6)

    for k in range(40):
        rgba = CMAP_DIV(k / 39.0)
        fc_h = "#{:02X}{:02X}{:02X}".format(int(rgba[0] * 255), int(rgba[1] * 255), int(rgba[2] * 255))
        ax_e.add_patch(mpatches.Rectangle((220 + k * 5.2, 594), 5.5, 15.0, facecolor=fc_h, edgecolor="none", zorder=5))
    ax_e.add_patch(mpatches.Rectangle((220, 594), 40 * 5.2, 15.0, facecolor="none", edgecolor="#444444", linewidth=0.5, zorder=6))
    ax_e.text(208, 602, "Node support  0", fontsize=8.2, ha="right", va="center", color="#222222")
    ax_e.text(220 + 40 * 5.2 + 10, 602, "1 (within method & column)", fontsize=8.2, ha="left", va="center", color="#222222")
    ax_e.plot([980, 1045], [602, 602], color="#7E5290", linewidth=1.6)
    ax_e.text(1058, 602, "Strongest outgoing link", fontsize=8.3, va="center", color="#222222")
    ax_e.plot([1480, 1545], [602, 602], color="#B8C2CC", linewidth=1.1)
    ax_e.text(1558, 602, "Other retained links", fontsize=8.3, va="center", color="#222222")

    # --- Panel f: Slim Contiguous Program Score Columns + Animal Whiskers ---
    ax_f = fig.add_axes([0.754, 0.332, 0.226, 0.202])
    style_box(ax_f, grid_axis="y")
    progs_f = [
        ("IFN_response_subset", "IFN response"),
        ("cytotoxicity_subset", "Cytotoxicity"),
        ("cholesterol_biosynthesis_subset", "Cholesterol"),
    ]
    states_f = [
        ("control", "Control", METHOD_FILL["Control"], METHOD_EDGE["Control"]),
        ("observed_treated", "Observed treated", METHOD_FILL["Observed treated"], METHOD_EDGE["Observed treated"]),
        ("Spike", "Spike", METHOD_FILL["Spike"], METHOD_EDGE["Spike"]),
    ]
    x_prog = np.arange(len(progs_f))
    bw_f = 0.24
    for s_idx, (s_raw, s_lbl, s_fc, s_ec) in enumerate(states_f):
        off = (s_idx - 1) * (bw_f + 0.025)
        for p_idx, (p_raw, _) in enumerate(progs_f):
            sub_pa = df_prog_anim[(df_prog_anim["state"] == s_raw) & (df_prog_anim["program"] == p_raw)]["score"].to_numpy(dtype=float)
            mu = float(np.mean(sub_pa))
            lo, hi = float(np.min(sub_pa)), float(np.max(sub_pa))
            ax_f.bar(
                p_idx + off, mu, width=bw_f,
                facecolor=s_fc, edgecolor=s_ec, linewidth=0.95,
                hatch="///" if s_raw == "control" else None,
                label=s_lbl if p_idx == 0 else None, zorder=3,
            )
            ax_f.errorbar(p_idx + off, mu, yerr=[[mu - lo], [hi - mu]], fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.4, zorder=5)
            jit = np.linspace(-0.045, 0.045, len(sub_pa))
            ax_f.scatter(np.full_like(sub_pa, p_idx + off) + jit, sub_pa, s=18, facecolor="#FFFFFF", edgecolor="#222222", linewidth=0.85, zorder=6)

    ax_f.set_xticks(x_prog)
    ax_f.set_xticklabels([p[1] for p in progs_f], fontsize=9.0, rotation=22, ha="right")
    ax_f.set_ylim(0.0, 1.56)
    ax_f.set_yticks([0.0, 0.4, 0.8, 1.2, 1.6])
    ax_f.tick_params(axis="y", labelsize=8.8)
    ax_f.set_ylabel("Mean logCPM program score", fontsize=9.4)
    ax_f.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#DCE1E7", fontsize=8.2, handlelength=1.3, borderpad=0.30)

    # =========================================================================
    # ROW 4 (y = 0.046 .. 0.258):
    #   g: FN1-SDC2 Spatial Maps + Corner Zoom Insets
    #   h: Figure 6e-Style 2D Parity Concordance Scatter (y = x) across 6 LR Pairs
    #   i: Prior-Linked FN1->CDKN1A Cascade + 3 Signed Delta Strips
    # =========================================================================
    ax_g_top = fig.add_axes([0.036, 0.160, 0.130, 0.098])
    ax_g_bot = fig.add_axes([0.036, 0.052, 0.130, 0.098])
    im_g = None
    for ax_sub, df_s, tag_g in [(ax_g_top, df_pred_sp, "Predicted"), (ax_g_bot, df_obs_sp, "Observed")]:
        style_box(ax_sub, grid_axis=None, full_frame=True)
        ax_sub.set_facecolor("#FAFBFD")
        c_min, c_max = float(df_s["pixel_col"].min()), float(df_s["pixel_col"].max())
        r_min, r_max = float(df_s["pixel_row"].min()), float(df_s["pixel_row"].max())
        im_g = ax_sub.scatter(
            df_s["pixel_col"], df_s["pixel_row"],
            c=df_s["support"],
            s=3.0, cmap=CMAP_SEQ_BLUE, vmin=0.0, vmax=20.0,
            edgecolors="none", zorder=3,
        )
        ax_sub.set_xlim(c_min - 900, c_max + 7800)
        ax_sub.set_ylim(r_max + 2200, r_min - 900)
        ax_sub.set_xticks([])
        ax_sub.set_yticks([])
        ax_sub.set_ylabel(tag_g, fontsize=8.4, fontweight="bold", labelpad=3)
        roi_mc = (c_min + 0.32 * (c_max - c_min), c_min + 0.62 * (c_max - c_min), r_min + 0.35 * (r_max - r_min), r_min + 0.65 * (r_max - r_min))
        add_spatial_zoom_inset(
            fig,
            ax_sub,
            df_s["pixel_col"].to_numpy(),
            df_s["pixel_row"].to_numpy(),
            df_s["support"].to_numpy(),
            roi_bounds=roi_mc,
            inset_frac=(0.61, 0.05, 0.36, 0.44),
            cmap=CMAP_SEQ_BLUE,
            vmin=0.0,
            vmax=20.0,
            s_zoom=10.5,
            invert_y=True,
        )
    ax_g_top.set_title("FN1–SDC2", fontsize=9.6, fontweight="bold", pad=4)

    ax_cb_g = fig.add_axes([0.042, 0.030, 0.118, 0.008])
    cb_g = fig.colorbar(im_g, cax=ax_cb_g, orientation="horizontal")
    cb_g.set_ticks([0, 10, 20])
    cb_g.outline.set_linewidth(0.50)
    cb_g.ax.tick_params(labelsize=7.6, length=1.8, pad=1.2)
    cb_g.set_label("LR support (logCPM²)", fontsize=8.2, labelpad=1.5)

    # --- Panel h: 2D Parity Concordance Scatter (Observed vs Predicted LR Support, y = x) ---
    ax_h = fig.add_axes([0.236, 0.050, 0.222, 0.206])
    style_box(ax_h, grid_axis="both")
    ax_h.plot([0.0, 11.8], [0.0, 11.8], color="#64748B", linestyle="--", linewidth=0.95, zorder=1)
    ax_h.fill_between([0.0, 11.8], [0.0, 10.6], [1.2, 13.0], color=METHOD_FILL["Spike"], alpha=0.14, zorder=0)

    obs_v = df_lr6["observed"].to_numpy(dtype=float)
    pred_v = df_lr6["predicted"].to_numpy(dtype=float)
    r_lr = float(np.corrcoef(obs_v, pred_v)[0, 1])

    label_offsets_h = {
        "FN1–SDC2": (-0.35, -0.65, "right"),
        "APOE–SDC2": (0.35, -0.45, "left"),
        "LGALS3–FCGR2B": (-0.28, 0.65, "right"),
        "CCL8–CCR5": (-0.15, 1.15, "center"),
        "FN1–ITGB8": (0.55, 0.28, "left"),
        "CCL8–CCR2": (0.52, -0.78, "left"),
    }
    for _, row in df_lr6.iterrows():
        pname = f"{row['ligand']}–{row['receptor']}"
        vo, vp = float(row["observed"]), float(row["predicted"])
        ax_h.plot([vo, vo], [vo, vp], color=METHOD_EDGE["Spike"], linewidth=0.9, linestyle=":", alpha=0.75, zorder=3)
        ax_h.scatter([vo], [vp], s=72, facecolor=METHOD_FILL["Spike"], edgecolor=METHOD_EDGE["Spike"], linewidth=1.25, zorder=5)
        dx, dy, ha_lbl = label_offsets_h.get(pname, (0.3, 0.2, "left"))
        if pname in ("CCL8–CCR5", "FN1–ITGB8", "CCL8–CCR2"):
            ax_h.plot([vo, vo + dx * 0.78], [vp, vp + dy * 0.78], color="#94A3B8", linewidth=0.6, zorder=2)
        ax_h.text(vo + dx, vp + dy, f"{pname} ({vp:.2f}/{vo:.2f})", fontsize=6.9, ha=ha_lbl, va="center", color="#1E293B", fontweight="bold" if pname == "FN1–SDC2" else "normal")

    ax_h.text(0.05, 0.94, f"Concordance r = {r_lr:.3f}\n(pred. / obs.)", transform=ax_h.transAxes, fontsize=8.0, va="top", bbox=dict(boxstyle="round,pad=0.26", facecolor="#FAFBFD", edgecolor="#DCE1E7", linewidth=0.65))
    ax_h.set_xlim(0.2, 11.6)
    ax_h.set_ylim(-0.2, 11.6)
    ax_h.set_xticks([2, 5, 8, 11])
    ax_h.set_yticks([2, 5, 8, 11])
    ax_h.tick_params(labelsize=8.5)
    ax_h.set_xlabel("Observed treated support (logCPM²)", fontsize=9.0, labelpad=3)
    ax_h.set_ylabel("Predicted support (logCPM²)", fontsize=9.0, labelpad=2)

    # --- Panel i: Clean Vertical Cascade Card + 3 Signed Delta Strips ---
    ax_i_net = fig.add_axes([0.506, 0.050, 0.212, 0.206])
    style_box(ax_i_net, grid_axis=None, full_frame=True)
    ax_i_net.set_facecolor("#FAFBFD")
    ax_i_net.set_xlim(0.0, 1.0)
    ax_i_net.set_ylim(0.0, 1.0)
    ax_i_net.set_xticks([])
    ax_i_net.set_yticks([])

    chain_nodes = [
        ("FN1", "Ligands", METHOD_FILL["Spike"], METHOD_EDGE["Spike"], 0.88),
        ("SDC2", "Receptors", METHOD_FILL["Mean-shift"], METHOD_EDGE["Mean-shift"], 0.71),
        ("NOS3", "", "#E2E8F0", "#64748B", 0.54),
        ("MAPK11", "", "#E2E8F0", "#64748B", 0.37),
        ("CBX8", "Transcriptional\nregulators", METHOD_FILL["scGen"], METHOD_EDGE["scGen"], 0.21),
        ("CDKN1A", "Targets", METHOD_FILL["Observed treated"], METHOD_EDGE["Observed treated"], 0.06),
    ]
    for idx_n, (g_lbl, stage_lbl, nfc, nec, ny) in enumerate(chain_nodes):
        ax_i_net.scatter([0.56], [ny], s=95, facecolor=nfc, edgecolor=nec, linewidth=1.25, zorder=5)
        ax_i_net.text(0.64, ny, g_lbl, fontsize=8.8, fontweight="bold", color="#1E293B", va="center")
        if stage_lbl:
            ax_i_net.text(0.24, ny, stage_lbl, fontsize=8.1, fontweight="bold", color=nec, ha="center", va="center")
        if idx_n < len(chain_nodes) - 1:
            ny_next = chain_nodes[idx_n + 1][4]
            ax_i_net.plot([0.56, 0.56], [ny - 0.038, ny_next + 0.048], color="#475569", linewidth=1.25, zorder=4)
            ax_i_net.scatter([0.56], [ny_next + 0.048], marker="v", s=24, color="#475569", zorder=4)

    delta_specs = [
        ("FN1–SDC2", "Δ support (logCPM²)", (-3.45, 0.65), [-3, -2, -1, 0], 0.204),
        ("CBX8", "Δ expression (logCPM)", (-0.042, 0.042), [-0.03, 0.0, 0.03], 0.125),
        ("CDKN1A", "Δ expression (logCPM)", (-0.035, 0.185), [0.0, 0.08, 0.16], 0.046),
    ]
    for rd_name, unit_lbl, xlims_d, xticks_d, y_bot_d in delta_specs:
        ax_id = fig.add_axes([0.790, y_bot_d, 0.190, 0.047])
        style_box(ax_id, grid_axis="x")
        ax_id.axvline(0.0, color="#64748B", linestyle="--", linewidth=0.85, zorder=2)

        sub_dv = df_chain_v[df_chain_v["readout"] == rd_name].set_index("state")
        vp = float(sub_dv.loc["predicted", "change"])
        vo = float(sub_dv.loc["observed", "change"])

        ax_id.barh(0, vp, height=0.54, facecolor=METHOD_FILL["Spike"], edgecolor=METHOD_EDGE["Spike"], linewidth=1.05, zorder=4)
        ax_id.barh(1, vo, height=0.54, facecolor=METHOD_FILL["Observed treated"], edgecolor=METHOD_EDGE["Observed treated"], linewidth=1.05, zorder=4)

        ax_id.set_yticks([0, 1])
        ax_id.set_yticklabels(["Predicted", "Observed"], fontsize=7.5)
        ax_id.invert_yaxis()
        ax_id.set_xlim(*xlims_d)
        ax_id.set_xticks(xticks_d)
        ax_id.tick_params(axis="x", labelsize=7.3, pad=1.0)
        ax_id.text(0.0, 1.06, rd_name, transform=ax_id.transAxes, fontsize=8.1, fontweight="bold", color="#1E293B", ha="left", va="bottom")
        ax_id.text(1.0, 1.06, f"{unit_lbl}: {vp:+.4f} vs {vo:+.4f}", transform=ax_id.transAxes, fontsize=7.1, color="#334155", ha="right", va="bottom")

    label_specs = [
        ("a", 0.008, 0.985),
        ("b", 0.305, 0.985),
        ("c", 0.630, 0.985),
        ("d", 0.008, 0.768),
        ("e", 0.008, 0.548),
        ("f", 0.715, 0.548),
        ("g", 0.008, 0.276),
        ("h", 0.194, 0.276),
        ("i", 0.490, 0.276),
    ]

    caption_md = f"""# Figure 4 | Inferred regulatory cascades and transcriptional responses across PSAPP brain and MC38 immunotherapy cohorts

**a**, Spatial cell-type map across `PSAPP` coronal brain control spots (`six` cell lineages) paired with a black `ROI` box and magnified top-right corner inset highlighting the cortical–callosal–hippocampal niche interface. **b**, Polar Nightingale radial sector summary of the `44` clustered `Spike` target genes across seven `PSAPP` co-expression modules (sector radius, `-log10` unadjusted `P`; sector shade, overlap fraction `overlap/module size`). **c**, Gene Ontology (`GO`) and Reactome pathway enrichment of the `45` inferred `Spike` targets (`-log10` unadjusted `P`; circle size and shade proportional to overlapping target count `n`). **d**, `12 × 14` ligand-by-target relative path-support matrices across `Spike`, `State`, `scGPT`, `scGen`, and `CellOT` (`Spike` retains paths to all `14` targets versus `12` for `State`, `7` for `CellOT`, and `5` each for `scGPT` and `scGen`). **e**, Smooth cubic-Bezier tripartite `Receptor -> Transcription Factor -> Target` cascades for `Spike` (left) and `State` (right); node colors encode relative within-column support, plum curves denote strongest outgoing links, and light-slate curves mark other retained links. **f**, Interferon (`IFN`)-response, cytotoxicity, and cholesterol-biosynthesis program scores on held-out `MC38` tumors across `IgG` controls (`Control`, hatched), anti-`PD-1`-treated animals (`Observed treated`), and `Spike` predictions (columns, group means; open circles, individual animals, `n = 2` per group; whiskers, min–max range). **g**, Predicted (top) and observed anti-`PD-1`-treated (bottom) `FN1–SDC2` spatial support (`0–20 logCPM²`) on held-out `MC38` tumor sections with black `ROI` frames and magnified bottom-right corner insets. **h**, Two-dimensional parity concordance plot (`y = x` dashed diagonal, Pearson `r = {r_lr:.3f}`) comparing observed treated (`x`-axis) versus `Spike`-predicted (`y`-axis) mean `LR` support across the six training-selected `MC38` `LR` pairs (`predicted/observed` values annotated). **i**, Prior-linked `FN1 -> SDC2 -> NOS3 -> MAPK11 -> CBX8 -> CDKN1A` cascade (left) and predicted versus observed treatment shifts from control (`right`: `FN1–SDC2` `-2.9062` vs `-1.0898 logCPM²`, `CBX8` `-0.0276` vs `-0.0136 logCPM`, `CDKN1A` `+0.1434` vs `+0.1174 logCPM`).
"""

    audit_p = export_and_audit_figure(
        fig=fig,
        fig_w=fig_w,
        fig_h=fig_h,
        stem_name="Figure4_regulatory",
        diagram_id="Figure4_regulatory_v2",
        diagram_title="Figure 4 Regulatory v2",
        label_specs=label_specs,
        caption_markdown=caption_md,
        label_fontsize=20.0,
    )
    print("Figure 4 v2 complete ->", audit_p)


if __name__ == "__main__":
    main()
