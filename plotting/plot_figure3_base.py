#!/usr/bin/env python3
"""Build Figure 3 v3 hybrid preview:
- Panels a, b, c: v2 redesigned geometries (KEGG dot matrices + sleek bottom colorbars in a;
                  ranked vertical slim columns + ★/◇ in b;
                  Ncam1 Control & Tamoxifen maps + ROI + corner zoom insets in c)
- Panels d, e, f: Original Figure 3 geometries & colors (unframed NCAM1 network + Pastel1 legend +
                  horizontal Sender->Receiver stacked bars in d;
                  open L-spine vertical OmniPath bars in e;
                  rounded #EEEEEF card + straight directional Receptor->TF->Target links in f)
Without modifying any official files."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from matplotlib.colors import Normalize

from style_common import (
    CMAP_SEQ_BLUE,
    DRUG_OUT,
    METHOD_EDGE,
    SIGNED_NEG_EDGE,
    SIGNED_NEG_FILL,
    SIGNED_POS_EDGE,
    SIGNED_POS_FILL,
    SPIKE_ROOT,
    add_spatial_zoom_inset,
    configure_nature_rc,
    export_and_audit_figure,
    style_box,
)


def main() -> None:
    configure_nature_rc()

    supp_tabs = SPIKE_ROOT / "SupplementaryTables"
    psapp_comm = DRUG_OUT / "manuscript_completion_no_figure5_20261113/PSAPP_communication"

    df_3a_hi = pd.read_csv(supp_tabs / "Figure3A_highlights.csv")
    df_3a_names = pd.read_csv(supp_tabs / "Table_Figure3A_pathway_names.csv")
    short_map_3a = dict(zip(df_3a_names["full_name"], df_3a_names["figure_label"]))
    df_kegg = pd.read_csv(psapp_comm / "kegg_current_available.csv")

    df_3b = pd.read_csv(supp_tabs / "Figure3B_displayed_values.csv")

    df_ncam_spots = pd.read_csv(psapp_comm / "NCAM1_spots.csv")
    df_ncam_edges = pd.read_csv(psapp_comm / "NCAM1_edges_after.csv")
    df_ncam_routes = pd.read_csv(psapp_comm / "NCAM1_routes_after.csv")
    df_catalog = pd.read_csv(psapp_comm / "catalog_before_after.csv")

    df_3f_chains = pd.read_csv(DRUG_OUT / "figure3_ccc_inferred_links_20261118/displayed_chains.csv")
    df_3f_roles = pd.read_csv(DRUG_OUT / "figure3_ccc_inferred_links_20261118/displayed_color_roles.csv")

    fig_w, fig_h = 18.0, 14.6
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=350)

    # =========================================================================
    # ROW 1 (y = 0.706 .. 0.960): v2 Panel a — 4-Method KEGG Dot Matrices + Right Vertical Colorbars
    # =========================================================================
    r1_bot, r1_h = 0.706, 0.254
    methods_3 = [("spike", "Spike"), ("spatialDM", "SpatialDM"), ("COMMOT", "COMMOT"), ("stLearn", "stLearn")]
    x_cols_a = [0.162, 0.408, 0.654, 0.896]

    for idx_m, ((raw_m, disp_m), x_left) in enumerate(zip(methods_3, x_cols_a)):
        ax_a = fig.add_axes([x_left, r1_bot, 0.046, r1_h])
        style_box(ax_a, grid_axis="both", full_frame=True)
        ax_a.set_facecolor("#FAFBFD")

        sub_hi = df_3a_hi[df_3a_hi["method"] == raw_m].copy()
        sub_hi = sub_hi.sort_values(["min_fdr", "Term"], kind="stable").head(15)
        terms = sub_hi["Term"].tolist()[::-1]
        hi_set = set(sub_hi[sub_hi["highlighted"] == True]["Term"].tolist())
        short_labels = [short_map_3a.get(t, t) for t in terms]

        sub_k = df_kegg[(df_kegg["method"] == raw_m) & (df_kegg["Term"].isin(terms))]
        vmax_fdr = max(1.0, float((-np.log10(sub_k["fdr"].clip(lower=1e-300))).max()))
        norm_a = Normalize(0.0, vmax_fdr)

        im_a = None
        for cond_i, cond_key in enumerate(["source", "target"]):
            g_cond = sub_k[sub_k["condition"] == cond_key].set_index("Term").reindex(terms).dropna(subset=["fdr"])
            ys = [terms.index(t) for t in g_cond.index]
            fdr_vals = -np.log10(g_cond["fdr"].clip(lower=1e-300).to_numpy(dtype=float))
            sizes = 18.0 + g_cond["overlap"].to_numpy(dtype=float) * 8.5
            im_a = ax_a.scatter(
                np.full(len(ys), cond_i),
                ys,
                s=sizes,
                c=fdr_vals,
                cmap=CMAP_SEQ_BLUE,
                norm=norm_a,
                edgecolors="#2C3E50",
                linewidths=0.55,
                zorder=4,
            )

        ax_a.set_xticks([0, 1])
        ax_a.set_xticklabels(["Src", "Tgt"], fontsize=8.4)
        ax_a.set_yticks(range(len(terms)))
        ax_a.set_yticklabels(short_labels, fontsize=8.2)
        for tick_lbl, full_t in zip(ax_a.get_yticklabels(), terms):
            if full_t in hi_set:
                tick_lbl.set_color("#9A6700")
                tick_lbl.set_fontweight("bold")
        ax_a.set_xlim(-0.55, 1.55)
        ax_a.set_ylim(-0.65, len(terms) - 0.35)
        ax_a.tick_params(axis="y", length=0, pad=3)
        ax_a.set_title(
            disp_m,
            fontsize=10.8,
            fontweight="bold",
            color=METHOD_EDGE["Spike"] if disp_m == "Spike" else "#181818",
            pad=5,
        )

        cb_h = 0.112 if idx_m == 0 else 0.132
        ax_cb = fig.add_axes([x_left + 0.053, r1_bot + 0.008, 0.0068, cb_h])
        cb = fig.colorbar(im_a, cax=ax_cb, orientation="vertical")
        cb.set_ticks([0, int(round(vmax_fdr))])
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=7.4, length=1.6, pad=1.4)
        cb.set_label("-log10(FDR)", fontsize=7.6, labelpad=1.5)
        if idx_m == 0:
            sz_handles = [
                mlines.Line2D([], [], marker="o", linestyle="", markersize=np.sqrt(18.0 + n_ov * 8.5), markerfacecolor="#B5D1E6", markeredgecolor="#2C3E50", markeredgewidth=0.6, label=str(n_ov))
                for n_ov in (2, 5, 10)
            ]
            leg_sz = ax_a.legend(
                handles=sz_handles,
                title="Genes",
                loc="upper left",
                bbox_to_anchor=(1.04, 1.01),
                frameon=False,
                fontsize=7.6,
                title_fontsize=7.8,
                handletextpad=0.3,
                labelspacing=0.40,
            )
            leg_sz._legend_box.align = "left"

    # =========================================================================
    # ROW 2 (y = 0.440 .. 0.612): v2 Panel b — Ranked Vertical Slim Columns
    # =========================================================================
    r2_bot, r2_h = 0.440, 0.172

    b_leg_handles = [
        mpatches.Patch(facecolor=SIGNED_POS_FILL, edgecolor=SIGNED_POS_EDGE, linewidth=0.95, label="Upregulated (+)"),
        mpatches.Patch(facecolor=SIGNED_NEG_FILL, edgecolor=SIGNED_NEG_EDGE, linewidth=0.95, label="Downregulated (−)"),
        mlines.Line2D([], [], marker="*", linestyle="", markersize=10.5, markerfacecolor="#355C7D", markeredgecolor="#1E293B", markeredgewidth=0.6, label="Cell-type association"),
        mlines.Line2D([], [], marker="D", linestyle="", markersize=6.6, markerfacecolor="#FFFFFF", markeredgecolor="#7E5290", markeredgewidth=1.35, label="Perturbation response"),
    ]
    fig.legend(
        handles=b_leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.658),
        ncol=4,
        frameon=False,
        fontsize=9.8,
        columnspacing=1.8,
        borderpad=0.25,
    )

    x_cols_b = [0.056, 0.296, 0.536, 0.776]
    w_col_b = 0.204
    for idx_m, ((raw_m, disp_m), xb) in enumerate(zip(methods_3, x_cols_b)):
        ax_b = fig.add_axes([xb, r2_bot, w_col_b, r2_h])
        style_box(ax_b, grid_axis="y", full_frame=False)

        sub_b = df_3b[df_3b["method"] == raw_m].sort_values("normalized_abs_log2fc", ascending=False).reset_index(drop=True)
        xs = np.arange(len(sub_b))

        for xi, row in sub_b.iterrows():
            val = float(row["normalized_abs_log2fc"])
            is_up = float(row["log2fc"]) > 0
            fc = SIGNED_POS_FILL if is_up else SIGNED_NEG_FILL
            ec = SIGNED_POS_EDGE if is_up else SIGNED_NEG_EDGE
            ax_b.bar(xi, val, width=0.68, facecolor=fc, edgecolor=ec, linewidth=0.95, zorder=3)

            has_ct = bool(row["celltype_related"])
            has_pr = bool(row["perturbation_response"])
            off_y = val + 0.065
            if has_ct and has_pr:
                ax_b.scatter([xi - 0.16], [off_y], marker="*", s=62, facecolor="#355C7D", edgecolor="#1E293B", linewidth=0.5, zorder=5)
                ax_b.scatter([xi + 0.18], [off_y], marker="D", s=28, facecolor="#FFFFFF", edgecolor="#7E5290", linewidth=1.2, zorder=5)
            elif has_ct:
                ax_b.scatter([xi], [off_y], marker="*", s=66, facecolor="#355C7D", edgecolor="#1E293B", linewidth=0.5, zorder=5)
            elif has_pr:
                ax_b.scatter([xi], [off_y], marker="D", s=30, facecolor="#FFFFFF", edgecolor="#7E5290", linewidth=1.2, zorder=5)

        short_pairs = [
            str(p).replace("Sema6d-PLXNA1_TREM2_TYROBP", "Sema6d-Trem2")
            for p in sub_b["pair"].tolist()
        ]
        ax_b.set_xticks(xs)
        ax_b.set_xticklabels(short_pairs, fontsize=8.0, rotation=34, ha="right")
        ax_b.set_xlim(-0.65, len(sub_b) - 0.35)
        ax_b.set_ylim(0.0, 1.22)
        ax_b.set_yticks([0.0, 0.5, 1.0])
        ax_b.tick_params(axis="y", labelsize=8.6)
        if idx_m == 0:
            ax_b.set_ylabel("Normalized |log2FC|", fontsize=9.6)
        ax_b.set_title(
            disp_m,
            fontsize=10.6,
            fontweight="bold",
            color=METHOD_EDGE["Spike"] if disp_m == "Spike" else "#181818",
            pad=4,
        )

    # =========================================================================
    # ROW 3 (y = 0.048 .. 0.352):
    #   c: v2 Ncam1 Spatial Maps + ROI + Corner Zoom Insets
    #   d: ORIGINAL NCAM1 Network (unframed) + Horizontal Sender->Receiver Stacked Bars
    #   e: ORIGINAL Vertical OmniPath Enrichment Bar Chart
    #   f: ORIGINAL Rounded #EEEEEF Card + Straight Receptor->TF->Target Links
    # =========================================================================
    src_sp = df_ncam_spots[df_ncam_spots["drug"] == "control"]
    tgt_sp = df_ncam_spots[df_ncam_spots["drug"] != "control"]
    vmax_ncam = 1.85
    x_min_p, x_max_p = float(src_sp["x"].min()), float(src_sp["x"].max())
    y_min_p, y_max_p = float(src_sp["y"].min()), float(src_sp["y"].max())
    roi_ncam = (1150.0, 1950.0, 1320.0, 2120.0)

    ax_c_top = fig.add_axes([0.020, 0.204, 0.132, 0.138])
    ax_c_bot = fig.add_axes([0.020, 0.052, 0.132, 0.138])
    im_ncam = None
    for ax_sub, sub_df, lbl_c in [(ax_c_top, src_sp, "Control"), (ax_c_bot, tgt_sp, "Tamoxifen")]:
        style_box(ax_sub, grid_axis=None, full_frame=True)
        ax_sub.set_facecolor("#FAFBFD")
        im_ncam = ax_sub.scatter(
            sub_df["x"], sub_df["y"],
            c=sub_df["expression"],
            s=4.0, cmap=CMAP_SEQ_BLUE, vmin=0.0, vmax=vmax_ncam,
            edgecolors="none", zorder=3,
        )
        ax_sub.set_xlim(x_min_p - 100, x_max_p + 760)
        ax_sub.set_ylim(y_max_p + 100, y_min_p - 420)
        ax_sub.set_xticks([])
        ax_sub.set_yticks([])
        ax_sub.text(0.04, 0.94, lbl_c, transform=ax_sub.transAxes, fontsize=8.8, fontweight="bold", color="#1E293B", va="top")
        add_spatial_zoom_inset(
            fig,
            ax_sub,
            sub_df["x"].to_numpy(),
            sub_df["y"].to_numpy(),
            sub_df["expression"].to_numpy(),
            roi_bounds=roi_ncam,
            inset_frac=(0.60, 0.56, 0.37, 0.40),
            cmap=CMAP_SEQ_BLUE,
            vmin=0.0,
            vmax=vmax_ncam,
            s_zoom=12.0,
            invert_y=True,
        )

    ax_cb_c = fig.add_axes([0.158, 0.105, 0.0072, 0.184])
    cb_nc = fig.colorbar(im_ncam, cax=ax_cb_c, orientation="vertical")
    cb_nc.set_ticks([0.0, 0.6, 1.2, 1.8])
    cb_nc.outline.set_visible(False)
    cb_nc.ax.tick_params(labelsize=7.8, length=1.8, pad=1.5)
    cb_nc.set_label("Ncam1 (log1p CPM10k)", fontsize=8.4, labelpad=2.0)

    # --- Original Panel d: Pastel1 Cell-Type Network (unframed) + Horizontal Stacked Bar Chart ---
    orig_ct_order = [
        ("Neuron", "Neuron"),
        ("Astrocyte", "Astrocyte"),
        ("Oligodendrocyte", "Oligodendrocyte"),
        ("Cajal-Retzius Cell", "Cajal–Retzius"),
        ("Hypothalamic Ependymal Cell", "Hypothalamic ependymal"),
        ("Schwann Cell", "Schwann cell"),
    ]
    orig_ct_fill = {
        "Neuron": "#CCEBC5",
        "Astrocyte": "#FBB4AE",
        "Oligodendrocyte": "#DECBE4",
        "Cajal-Retzius Cell": "#B3CDE3",
        "Hypothalamic Ependymal Cell": "#FED9A6",
        "Schwann Cell": "#FFFFCC",
    }

    ct_handles = [
        mlines.Line2D([], [], marker="o", linestyle="", markersize=7.2, markerfacecolor=orig_ct_fill[raw_c], markeredgecolor="#777777", markeredgewidth=0.75, label=disp_c)
        for raw_c, disp_c in orig_ct_order
    ]

    ax_d_map = fig.add_axes([0.214, 0.048, 0.185, 0.256])
    ax_d_map.axis("off")
    ax_d_map.legend(
        handles=ct_handles,
        title="Cell type",
        loc="lower center",
        bbox_to_anchor=(1.08, 0.98),
        ncol=3,
        frameon=False,
        fontsize=8.6,
        title_fontsize=9.2,
        columnspacing=1.0,
        handletextpad=0.3,
    )

    for raw_c, _ in orig_ct_order:
        sub_ct = src_sp[src_sp["cell_type"] == raw_c]
        ax_d_map.scatter(sub_ct["x"], sub_ct["y"], s=4.2, color=orig_ct_fill[raw_c], alpha=0.55, linewidths=0, zorder=1)
    other_ct = src_sp[~src_sp["cell_type"].isin([c[0] for c in orig_ct_order])]
    ax_d_map.scatter(other_ct["x"], other_ct["y"], s=3.2, color="#E2E8F0", alpha=0.40, linewidths=0, zorder=1)

    src_coord_lookup = src_sp.assign(stem=src_sp["spot_id"].str.replace(r"-[ct]$", "", regex=True)).set_index("stem")[["x", "y", "cell_type"]]
    active_stems = set()
    for _, erow in df_ncam_edges.iterrows():
        s_stem = str(erow["source_id"]).rsplit("-", 1)[0]
        t_stem = str(erow["target_id"]).rsplit("-", 1)[0]
        if s_stem in src_coord_lookup.index and t_stem in src_coord_lookup.index:
            sx, sy = float(src_coord_lookup.loc[s_stem, "x"]), float(src_coord_lookup.loc[s_stem, "y"])
            tx, ty = float(src_coord_lookup.loc[t_stem, "x"]), float(src_coord_lookup.loc[t_stem, "y"])
            ax_d_map.plot([sx, tx], [sy, ty], color="#444444", linewidth=0.72, alpha=0.70, zorder=3)
            active_stems.add(s_stem)
            active_stems.add(t_stem)

    act_df = src_coord_lookup.loc[sorted(active_stems)]
    for raw_c, _ in orig_ct_order:
        sub_a = act_df[act_df["cell_type"] == raw_c]
        if len(sub_a):
            ax_d_map.scatter(sub_a["x"], sub_a["y"], s=24, facecolor=orig_ct_fill[raw_c], edgecolor="#333333", linewidth=0.8, zorder=5)
    ax_d_map.invert_yaxis()
    ax_d_map.set_aspect("equal", adjustable="datalim")

    # Right half of d: Original horizontal stacked bar chart (% of all 234 edges)
    ax_d_bar = fig.add_axes([0.486, 0.062, 0.168, 0.228])
    style_box(ax_d_bar, grid_axis=None, full_frame=False)
    route_piv = df_ncam_routes.pivot_table(index="sender_type", columns="receiver_type", values="percent_all_edges", aggfunc="sum", fill_value=0.0)

    ys_d = np.arange(len(orig_ct_order))
    for yi, (snd_raw, _) in enumerate(orig_ct_order):
        left_pct = 0.0
        for rec_raw, _ in orig_ct_order:
            pct = float(route_piv.loc[snd_raw, rec_raw]) if (snd_raw in route_piv.index and rec_raw in route_piv.columns) else 0.0
            if pct > 0:
                ax_d_bar.barh(
                    yi, pct, left=left_pct, height=0.62,
                    facecolor=orig_ct_fill[rec_raw], edgecolor="#999999",
                    linewidth=0.45, zorder=3,
                )
                if pct >= 10.0:
                    ax_d_bar.text(left_pct + pct / 2.0, yi, f"{pct:.1f}", ha="center", va="center", fontsize=7.6, color="#111111", zorder=5)
            left_pct += pct
        ax_d_bar.text(left_pct + 0.9, yi, f"{left_pct:.1f}%", ha="left", va="center", fontsize=7.8, color="#111111")

    ax_d_bar.set_yticks(ys_d)
    ax_d_bar.set_yticklabels(["Neuron", "Astrocyte", "Oligodendrocyte", "Cajal–Retzius", "Hypothalamic\nependymal", "Schwann cell"], fontsize=8.0)
    ax_d_bar.invert_yaxis()
    ax_d_bar.set_xlim(0.0, 60.0)
    ax_d_bar.set_xticks([0, 10, 20, 30, 40, 50, 60])
    ax_d_bar.tick_params(axis="x", labelsize=8.0)
    ax_d_bar.set_xlabel("% of all 234 edges", fontsize=8.6, labelpad=3)
    ax_d_bar.set_title("Sender → Receiver", fontsize=8.2, pad=5, color="#222222")

    # --- Original Panel e: Open L-Spine Vertical OmniPath Enrichment Bar Chart ---
    ax_e = fig.add_axes([0.715, 0.242, 0.258, 0.105])
    style_box(ax_e, grid_axis=None, full_frame=False)
    ax_e.axhline(1.0, color="#888888", linestyle="--", linewidth=0.90, zorder=1)

    e_methods = [("spike", "Spike"), ("spatialDM", "SpatialDM"), ("COMMOT", "COMMOT"), ("stLearn", "stLearn")]
    cat_idx = df_catalog[df_catalog["catalog"] == "OmniPath"].set_index("method")
    for xi, (raw_m, disp_m) in enumerate(e_methods):
        enr = float(cat_idx.loc[raw_m, "lift_over_pool_after"])
        ax_e.bar(xi, enr, width=0.46, facecolor="#92B7CD", edgecolor="#555555", linewidth=0.75, zorder=3)
        ax_e.text(xi, enr + 0.08, f"{enr:.2f}×", ha="center", va="bottom", fontsize=8.0, color="#111111")

    ax_e.set_xticks([0, 1, 2, 3])
    ax_e.set_xticklabels([m[1] for m in e_methods], fontsize=8.4)
    ax_e.set_xlim(-0.55, 3.55)
    ax_e.set_ylim(0.0, 2.55)
    ax_e.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax_e.tick_params(axis="y", labelsize=8.0)
    ax_e.set_ylabel("OmniPath\nenrichment", fontsize=8.8)

    # --- Original Panel f: Rounded #EEEEEF Card + Straight Directional Receptor->TF->Target Links ---
    ax_f = fig.add_axes([0.692, 0.036, 0.292, 0.168])
    ax_f.axis("off")
    ax_f.set_xlim(0.0, 1.0)
    ax_f.set_ylim(0.0, 1.02)

    ax_f.add_patch(
        mpatches.FancyBboxPatch(
            (0.02, 0.02), 0.96, 0.78,
            boxstyle="round,pad=0.0,rounding_size=0.04",
            facecolor="#EEEEEF", edgecolor="none", zorder=1,
        )
    )

    role_map = dict(zip(df_3f_roles["node"], df_3f_roles["color_role"]))
    recs_f = ["Fcgr1", "Il1rap", "Il6st", "Plxnb1", "Tlr4"]
    tfs_f = ["Esr1", "Jund", "Mitf"]
    tgts_f = ["Arid1a", "Rprm", "Grb10", "Gng7", "Actb", "Prkce", "Cers6", "Hivep3", "Eps15l1", "Bhlhe40", "Axin2"]

    y_rec = {g: 0.68 - i * 0.145 for i, g in enumerate(recs_f)}
    y_tf = {g: 0.60 - i * 0.22 for i, g in enumerate(tfs_f)}
    y_tgt = {g: 0.72 - i * 0.064 for i, g in enumerate(tgts_f)}

    def orig_f_color(gene: str) -> tuple[str, str]:
        role = str(role_map.get(gene, ""))
        if "Reported" in role:
            return ("#A5489E", "#A5489E")
        if "Inferred" in role:
            return ("#3D8AA8", "#3D8AA8")
        return ("#B4B5BE", "#6E707A")

    anchor_nodes = {g for g, r in role_map.items() if "Reported" in str(r) or "Inferred" in str(r)}
    drawn_rt, drawn_tt = set(), set()
    for _, crow in df_3f_chains.iterrows():
        r_g, tf_g, tg_g = str(crow["receptor"]), str(crow["tf"]), str(crow["target"])
        is_anc = (r_g in anchor_nodes) and (tf_g in anchor_nodes) and (tg_g in anchor_nodes)
        if (r_g, tf_g) not in drawn_rt and r_g in y_rec and tf_g in y_tf:
            drawn_rt.add((r_g, tf_g))
            ax_f.plot([0.195, 0.455], [y_rec[r_g], y_tf[tf_g]], color="#3D8AA8" if is_anc else "#B8BAC2", linewidth=1.15 if is_anc else 0.70, zorder=3 if is_anc else 2)
        if (tf_g, tg_g) not in drawn_tt and tf_g in y_tf and tg_g in y_tgt:
            drawn_tt.add((tf_g, tg_g))
            ax_f.plot([0.480, 0.790], [y_tf[tf_g], y_tgt[tg_g]], color="#3D8AA8" if is_anc else "#B8BAC2", linewidth=1.15 if is_anc else 0.70, zorder=3 if is_anc else 2)

    for g, yy in y_rec.items():
        bc, tc = orig_f_color(g)
        ax_f.add_patch(mpatches.Rectangle((0.172, yy - 0.055), 0.022, 0.110, facecolor=bc, edgecolor="none", zorder=4))
        ax_f.text(0.158, yy, g, ha="right", va="center", fontsize=8.0, fontweight="bold" if bc != "#B4B5BE" else "normal", color=tc, zorder=5)

    for g, yy in y_tf.items():
        bc, tc = orig_f_color(g)
        ax_f.add_patch(mpatches.Rectangle((0.456, yy - 0.085), 0.022, 0.170, facecolor=bc, edgecolor="none", zorder=4))
        ax_f.text(
            0.490, yy, g,
            ha="left", va="center", fontsize=8.0,
            fontweight="bold" if bc != "#B4B5BE" else "normal",
            color=tc,
            bbox=dict(boxstyle="square,pad=0.05", facecolor="#EEEEEF", edgecolor="none", alpha=0.88),
            zorder=5,
        )

    for g, yy in y_tgt.items():
        bc, tc = orig_f_color(g)
        ax_f.add_patch(mpatches.Rectangle((0.792, yy - 0.026), 0.022, 0.052, facecolor=bc, edgecolor="none", zorder=4))
        ax_f.text(0.824, yy, g, ha="left", va="center", fontsize=7.6, fontweight="bold" if bc != "#B4B5BE" else "normal", color=tc, zorder=5)

    ax_f.text(0.16, 0.85, "Receptors", ha="center", fontsize=8.4, fontweight="bold", color="#111111")
    ax_f.text(0.47, 0.85, "TFs", ha="center", fontsize=8.4, fontweight="bold", color="#111111")
    ax_f.text(0.83, 0.85, "Target genes", ha="center", fontsize=8.4, fontweight="bold", color="#111111")

    f_leg = [
        mpatches.Patch(facecolor="#A5489E", edgecolor="none", label="Reported perturbation response"),
        mpatches.Patch(facecolor="#3D8AA8", edgecolor="none", label="Inferred association"),
    ]
    ax_f.legend(handles=f_leg, loc="upper center", bbox_to_anchor=(0.52, 1.03), ncol=2, frameon=False, fontsize=7.6, handlelength=0.9, columnspacing=1.2)

    label_specs = [
        ("a", 0.010, 0.978),
        ("b", 0.010, 0.654),
        ("c", 0.010, 0.368),
        ("d", 0.210, 0.368),
        ("e", 0.678, 0.368),
        ("f", 0.678, 0.214),
    ]

    caption_md = """# Figure 3 | Recovery of perturbation-responsive cell–cell communication and cross-cell signaling routes in PSAPP Alzheimer cortex

**a**, Top enriched KEGG signaling pathways (`-log10(FDR)` color scale; circle size proportional to gene overlap) among candidate ligand–receptor (`LR`) interactions detected in `PSAPP` source (`Src`, corn-oil control) and target (`Tgt`, tamoxifen-treated) states by `Spike`, `SpatialDM`, `COMMOT`, and `stLearn`; bold amber labels highlight pathways shared across methods. **b**, Ranked vertical column profiles of the top ten candidate `LR` pairs per method ordered by normalized `|log2FC|` between predicted/treated and control states (coral columns, upregulated `+`; pastel blue columns, downregulated `−`); filled stars denote cell-type-associated pairs and open diamonds mark literature-reported perturbation responses. **c**, Spatial expression (`log1p CPM10k`) of *Ncam1* across `Control` (top) and `Tamoxifen` (bottom) `PSAPP` coronal brain sections, each paired with a black `ROI` box and magnified top-right corner inset. **d**, Spatial `NCAM1–NCAM1` active spot-to-spot communication network (left, colored by six Visium cell types) and horizontal stacked sender-to-receiver composition bars across all `234` active edges (`Neuron` `23.1%`, `Astrocyte` `36.3%`, `Oligodendrocyte` `22.2%`, `Cajal–Retzius` `6.4%`, `Hypothalamic ependymal` `7.7%`, `Schwann cell` `4.3%`). **e**, Curated `OmniPath` fold enrichment (`top 20` differential `LR` pairs versus background candidate pool; dashed line, `1.0×` expectation) comparing `Spike` (`1.11×`), `SpatialDM` (`0.73×`), `COMMOT` (`0.99×`), and `stLearn` (`0.98×`). **f**, Tripartite `Receptors -> TFs -> Target genes` subnetwork in `PSAPP` highlighting literature-reported perturbation genes (`magenta`) and `Spike`-inferred associations (`teal-blue`).
"""

    audit_path = export_and_audit_figure(
        fig=fig,
        fig_w=fig_w,
        fig_h=fig_h,
        stem_name="Figure3_cci",
        diagram_id="Figure3_cci_v3",
        diagram_title="Figure 3 CCI v3",
        label_specs=label_specs,
        caption_markdown=caption_md,
    )
    print(f"Figure 3 v3 complete -> {audit_path}")


if __name__ == "__main__":
    main()
