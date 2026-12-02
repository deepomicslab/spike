from __future__ import annotations
import os

import json
from pathlib import Path
import sys

import h5py
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, os.environ.get("SPIKE_DATA_ROOT", "./data"))

from figures import current
from nature_supp_common import (
    CMAP_DIVERGING,
    CMAP_PASTEL_BLUE,
    CMAP_PASTEL_PLUM,
    DATASETS,
    DP,
    DS_NAMES,
    EDGE,
    FILL,
    ST,
    configure_nature_rc,
    export_and_audit,
    style_box,
)


def _sub_cmap(cmap, lo: float = 0.12, hi: float = 0.96):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("sub", cmap(np.linspace(lo, hi, 128)))


CELLTYPE_STYLE: dict[str, tuple[str, str]] = {
    "Neuron": ("#B8DCB2", "#43853B"),
    "Excitatory neuron": ("#B8DCB2", "#43853B"),
    "Astrocyte": ("#F2B8A2", "#B84A39"),
    "Reactive glia": ("#FFD7A0", "#CC7A22"),
    "Oligodendrocyte": ("#DBC9E0", "#7E5290"),
    "Oligodendrocyte / white matter": ("#DBC9E0", "#7E5290"),
    "Ependymal cell": ("#FFDB63", "#B8860B"),
    "Ependymal Cell": ("#FFDB63", "#B8860B"),
    "Hypothalamic Ependymal cell": ("#FFE699", "#B8860B"),
    "Hypothalamic Ependymal Cell": ("#FFE699", "#B8860B"),
    "Microglia / macrophage": ("#A8CBBC", "#3F7F66"),
    "Microglial cell": ("#A8CBBC", "#3F7F66"),
    "Microglial Cell": ("#A8CBBC", "#3F7F66"),
    "Granule neuron / glial mix": ("#A8CBBC", "#3F7F66"),
    "Pericyte / smooth muscle": ("#E8B8C8", "#9E4B6C"),
    "Pericyte": ("#E8B8C8", "#9E4B6C"),
    "Blood / vascular stroma": ("#E8B8C8", "#9E4B6C"),
    "Mixed / uncertain": ("#C7CBD0", "#666D75"),
    "SHH-MB / progenitor-like": ("#B5D1E6", "#3570A4"),
    "Purkinje layer": ("#FFDB63", "#B8860B"),
    "Cajal-Retzius cell": ("#B5D1E6", "#3570A4"),
    "Cajal-Retzius Cell": ("#B5D1E6", "#3570A4"),
    "Schwann cell": ("#E5DC9E", "#8A7D24"),
    "Schwann Cell": ("#E5DC9E", "#8A7D24"),
    "Pan-GABAergic": ("#9ED2BE", "#2E7D67"),
    "Pan-Gabaergic": ("#9ED2BE", "#2E7D67"),
}


def _clean_ct_label(raw: str) -> str:
    rep = {
        "Ependymal Cell": "Ependymal cell",
        "Hypothalamic Ependymal Cell": "Hypothalamic ependymal cell",
        "Hypothalamic Ependymal cell": "Hypothalamic ependymal cell",
        "Microglial Cell": "Microglial cell",
        "Cajal-Retzius Cell": "Cajal-Retzius cell",
        "Schwann Cell": "Schwann cell",
        "Pan-Gabaergic": "Pan-GABAergic",
    }
    return rep.get(raw, raw)


def build_s6() -> None:
    configure_nature_rc()
    fig = plt.figure(figsize=(15.4, 17.6))
    panel_specs = []

    top0 = 0.948
    row_step = 0.132
    box_h = 0.112

    # Column headers
    fig.text(0.165, 0.974, "Source", ha="center", va="center", fontsize=11.0, fontweight="bold")
    fig.text(0.355, 0.974, "Target", ha="center", va="center", fontsize=11.0, fontweight="bold")
    fig.text(0.770, 0.974, "Cell-type composition", ha="center", va="center", fontsize=11.0, fontweight="bold")

    leg_handles = [
        mpatches.Patch(facecolor="#FFFFFF", edgecolor="#444444", linewidth=1.1, label="Source"),
        mpatches.Patch(facecolor="#94A3B8", edgecolor="#444444", linewidth=0.9, label="Target"),
    ]
    fig.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.770, 0.962),
        ncol=2,
        frameon=False,
        fontsize=9.6,
        columnspacing=1.5,
    )

    for r_idx, ds in enumerate(DATASETS):
        ann = pd.read_csv(DP / f"DrugPerturb_S4_S5_State_data_addendum_20261001/S4/annotations/S4_{ds}_annotations.csv")
        # In WT & PSAPP forward CO->TAM, CO was stored as 'rhynchophylline' and TAM as 'control' in Oct 1 addendum
        src_tag, tgt_tag = ("rhynchophylline", "control") if ds in ("WT", "PSAPP") else ("control", "rhynchophylline")
        src_df = ann[ann["drug"] == src_tag].copy()
        tgt_df = ann[ann["drug"] == tgt_tag].copy()

        types_raw = sorted(ann["cell_type"].unique().tolist())

        bottom = top0 - (r_idx + 1) * row_step + (row_step - box_h) * 0.5
        ltr = chr(ord("a") + r_idx)
        panel_specs.append((ltr, 0.010, bottom + box_h + 0.010))

        fig.text(
            0.040,
            bottom + box_h * 0.5,
            DS_NAMES[ds],
            ha="center",
            va="center",
            fontsize=10.2,
            fontweight="bold",
            rotation=90,
            color="#111111",
        )

        # Source & Target spatial cell-type maps (borderless)
        for c_i, sub in enumerate((src_df, tgt_df)):
            ax_m = fig.add_axes([0.080 + c_i * 0.190, bottom, 0.170, box_h])
            x = sub["x"].to_numpy(float)
            y = sub["y"].to_numpy(float)
            cols = [CELLTYPE_STYLE.get(ct, ("#C7CBD0", "#666D75"))[0] for ct in sub["cell_type"]]
            edges_c = [CELLTYPE_STYLE.get(ct, ("#C7CBD0", "#666D75"))[1] for ct in sub["cell_type"]]
            ax_m.scatter(
                x,
                y,
                c=cols,
                edgecolors=edges_c,
                s=4.2 if len(x) < 3200 else 2.8,
                linewidths=0.18,
                rasterized=True,
            )
            x_pad, y_pad = max(np.ptp(x) * 0.05, 1.0), max(np.ptp(y) * 0.05, 1.0)
            ax_m.set_xlim(x.min() - x_pad, x.max() + x_pad)
            ax_m.set_ylim(y.max() + y_pad, y.min() - y_pad)
            ax_m.set_aspect("equal", adjustable="datalim")
            ax_m.axis("off")

        # Paired horizontal composition bar chart (borderless top/right)
        ax_b = fig.add_axes([0.635, bottom + 0.006, 0.335, box_h - 0.012])
        style_box(ax_b, grid_axis="x", full_frame=False)

        src_freq = src_df["cell_type"].value_counts(normalize=True).reindex(types_raw, fill_value=0.0)
        tgt_freq = tgt_df["cell_type"].value_counts(normalize=True).reindex(types_raw, fill_value=0.0)

        y_centers = np.arange(len(types_raw), dtype=float)[::-1]
        bh = 0.36
        for yi, ct in zip(y_centers, types_raw):
            fc, ec = CELLTYPE_STYLE.get(ct, ("#C7CBD0", "#666D75"))
            sf = float(src_freq[ct])
            tf = float(tgt_freq[ct])
            if sf > 0:
                ax_b.barh(yi + bh * 0.52, sf, height=bh, facecolor="#FFFFFF", edgecolor=ec, linewidth=0.95, zorder=3)
            if tf > 0:
                ax_b.barh(yi - bh * 0.52, tf, height=bh, facecolor=fc, edgecolor=ec, linewidth=0.85, zorder=3)
            # Small pastel swatch dot next to y-axis spine
            ax_b.scatter(-0.025, yi, s=22, marker="s", facecolor=fc, edgecolor=ec, linewidths=0.7, clip_on=False, zorder=5)

        ax_b.set_xlim(0.0, 1.0)
        ax_b.set_ylim(-0.65, len(types_raw) - 0.35)
        ax_b.set_yticks(y_centers)
        ax_b.set_yticklabels([_clean_ct_label(ct) for ct in types_raw], fontsize=8.6)
        ax_b.tick_params(axis="y", pad=15, length=0)
        ax_b.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
        ax_b.set_xticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"], fontsize=8.2)
        if r_idx == len(DATASETS) - 1:
            ax_b.set_xlabel("Fraction of observed spots", fontsize=9.6)

    caption = (
        "**Figure S6 | Spatial cell-type distributions and spot-composition fractions across seven datasets.**\n"
        "**a–g**, Spatial Visium spot-level cell-type annotations for `Source` (left) and `Target` (middle) sections alongside paired spot-composition fractions (right; outlined white bars, `Source`; pastel-filled bars, `Target`) across **a**, `RHY 1`; **b**, `RHY 2`; **c**, `RHY 3`; **d**, `RHY 4`; **e**, `WT` (`CO` source to `TAM` target); **f**, `SHH` (`C1` source to `A1` target); and **g**, `PSAPP` (`CO` source to `TAM` target)."
    )
    export_and_audit(fig, "FigureS6", 15.4, 17.6, panel_specs, caption)


def _pretty_go_term(raw: str) -> str:
    s = raw
    for pref in ("GOBP_", "REACTOME_", "KEGG_"):
        if s.startswith(pref):
            s = s[len(pref) :]
    s = s.lower().replace("_", " ")
    s = s.replace("mrna ", "mRNA ")
    if len(s) > 36:
        words = s.split()
        mid = len(words) // 2
        s = " ".join(words[:mid]) + "\n" + " ".join(words[mid:])
    return s


def _load_s7_row(ds: str):
    if ds == "SHH":
        obs_corr = pd.read_csv(DP / "spike_fixed_graph_sync_20261005/tables/S5_SHH_target_correlation.csv", index_col=0)
        spk_corr = pd.read_csv(DP / "spike_fixed_graph_sync_20261005/tables/S5_SHH_graph_prediction_correlation.csv", index_col=0)
        mods = pd.read_csv(DP / "spike_fixed_graph_sync_20261005/tables/S5_SHH_modules.csv")
        sil = float(pd.read_csv(DP / "spike_fixed_graph_sync_20261005/tables/S5_SHH_module_quality.csv")["silhouette"].iloc[0])
        en = pd.read_csv(DP / "spike_fixed_graph_sync_20261005/tables/S5_SHH_enrichment_audit.csv")
        terms = [
            "GOBP_REGULATION_OF_PROGRAMMED_CELL_DEATH",
            "GOBP_NEGATIVE_REGULATION_OF_MULTICELLULAR_ORGANISMAL_PROCESS",
            "GOBP_REGULATION_OF_MULTICELLULAR_ORGANISMAL_DEVELOPMENT",
            "GOBP_CIRCULATORY_SYSTEM_DEVELOPMENT",
            "GOBP_RESPONSE_TO_ENDOGENOUS_STIMULUS",
        ]
    elif ds == "brain_sleep4":
        obs_corr = pd.read_csv(DP / "experiments/supplementary_refresh_20260929/tables/S5_brain_sleep4_target_correlation.csv", index_col=0)
        mods = pd.read_csv(DP / "experiments/supplementary_refresh_20260929/tables/S5_brain_sleep4_modules.csv")
        sil = float(pd.read_csv(DP / "experiments/supplementary_refresh_20260929/tables/S5_brain_sleep4_module_quality.csv")["silhouette"].iloc[0])
        # Compute three-seed ensemble Spike correlation on identical ordered target genes
        genes = obs_corr.columns.tolist()
        mats = []
        for sd in (41, 42, 43):
            p = current.prediction_path("spike", "brain_sleep4", sd)
            with h5py.File(p, "r") as fh:
                vnames = [x.upper() for x in fh["var/_index"].asstr()[:]]
                idxs = [vnames.index(g.upper()) for g in genes]
                mats.append(fh["X"][:][:, idxs])
        ens = pd.DataFrame(np.mean(mats, axis=0), columns=genes)
        spk_corr = ens.corr()
        en = pd.read_csv(DP / "experiments/supplementary_refresh_20260929/tables/S5_brain_sleep4_displayed_enrichment.csv")
        terms = [
            "GOBP_NEGATIVE_REGULATION_OF_MULTICELLULAR_ORGANISMAL_PROCESS",
            "GOBP_RESPONSE_TO_PEPTIDE",
            "GOBP_RESPONSE_TO_LIPID",
            "GOBP_REGULATION_OF_PROGRAMMED_CELL_DEATH",
            "GOBP_CELL_ACTIVATION",
        ]
    else:  # WT
        mdir = DP / "outputs/manuscript_completion_no_figure5_20261113/modules"
        obs_corr = pd.read_csv(mdir / "WT_target_correlation.csv", index_col=0)
        spk_corr = pd.read_csv(mdir / "WT_spike_ensemble_correlation.csv", index_col=0)
        mods = pd.read_csv(mdir / "WT_modules.csv")
        sil = float(pd.read_csv(mdir / "WT_module_quality.csv")["silhouette"].iloc[0])
        en = pd.read_csv(DP / "outputs/manuscript_completion_no_figure5_20261113/S7_WT_displayed_enrichment.csv")
        terms = [
            "GOBP_GLAND_DEVELOPMENT",
            "GOBP_REGULATION_OF_PROGRAMMED_CELL_DEATH",
            "GOBP_HEPATICOBILIARY_SYSTEM_DEVELOPMENT",
            "REACTOME_MRNA_POLYADENYLATION",
            "GOBP_RESPONSE_TO_LIPID",
        ]

    obs_corr = obs_corr.loc[:, obs_corr.index.tolist()]
    spk_corr = spk_corr.loc[obs_corr.index.tolist(), obs_corr.index.tolist()]
    en_sub = en[(en["query"] == "All targets") & (en["term"].isin(terms))].copy()
    return obs_corr, spk_corr, mods, sil, terms, en_sub


def build_s7() -> None:
    configure_nature_rc()
    fig = plt.figure(figsize=(14.8, 12.2))
    panel_specs = [("a", 0.012, 0.955), ("b", 0.515, 0.955)]

    # Shared legend for panel b (borderless, unified naming with SI caption)
    leg_handles = [
        plt.Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=FILL["Spike"], markeredgecolor=EDGE["Spike"], markersize=7.5, markeredgewidth=1.2, label="Measured genes"),
        plt.Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=FILL["scGPT"], markeredgecolor=EDGE["scGPT"], markersize=7.5, markeredgewidth=1.2, label="Eligible TF targets"),
        plt.Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="#FFFFFF", markeredgecolor="#444444", markersize=7.5, markeredgewidth=1.2, label="Adjusted q ≥ 0.05"),
    ]
    fig.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.765, 0.955),
        ncol=3,
        frameon=False,
        fontsize=9.4,
        columnspacing=1.3,
    )

    row_bottoms = [0.680, 0.382, 0.084]
    box_h = 0.236

    for r_idx, ds in enumerate(["SHH", "brain_sleep4", "WT"]):
        obs_corr, spk_corr, mods, sil, terms, en_sub = _load_s7_row(ds)
        bottom = row_bottoms[r_idx]

        fig.text(
            0.032,
            bottom + box_h * 0.5,
            DS_NAMES[ds],
            ha="center",
            va="center",
            fontsize=10.8,
            fontweight="bold",
            rotation=90,
        )

        # Module boundaries in ordered correlation matrix
        mod_map = dict(zip(mods["gene"].astype(str), mods["module"].astype(str)))
        ordered_mods = [mod_map.get(str(g), "") for g in obs_corr.index]
        boundaries = []
        mod_spans = []
        start_i = 0
        for i in range(1, len(ordered_mods) + 1):
            if i == len(ordered_mods) or ordered_mods[i] != ordered_mods[start_i]:
                mod_spans.append((ordered_mods[start_i], start_i, i))
                if i < len(ordered_mods):
                    boundaries.append(i - 0.5)
                start_i = i

        n_g = len(obs_corr)
        for m_i, (mat, m_lbl) in enumerate([(obs_corr, f"Observed target (silhouette = {sil:.3f})"), (spk_corr, "Spike")]):
            ax_c = fig.add_axes([0.068 + m_i * 0.215, bottom, 0.185, box_h])
            ax_c.imshow(mat.to_numpy(float), cmap=CMAP_DIVERGING, vmin=-1.0, vmax=1.0, aspect="equal", interpolation="nearest")
            for b in boundaries:
                ax_c.axhline(b, color="#475569", linewidth=0.45, alpha=0.75)
                ax_c.axvline(b, color="#475569", linewidth=0.45, alpha=0.75)
            # Label modules >= 3 genes to prevent overlap
            ticks_pos = [0.5 * (s + e - 1) for mname, s, e in mod_spans if (e - s) >= max(3, n_g // 28)]
            ticks_lbl = [mname for mname, s, e in mod_spans if (e - s) >= max(3, n_g // 28)]
            ax_c.set_yticks(ticks_pos)
            ax_c.set_yticklabels(ticks_lbl, fontsize=7.4)
            ax_c.set_xticks(ticks_pos)
            ax_c.set_xticklabels(ticks_lbl, rotation=90, fontsize=7.2)
            ax_c.tick_params(length=1.8, width=0.5, pad=1.5)
            for s in ax_c.spines.values():
                s.set_visible(False)
            ax_c.set_title(m_lbl, fontsize=9.4, fontweight="bold" if m_i == 1 else "normal", color=EDGE["Spike"] if m_i == 1 else "#111111", pad=4)

        # Panel b row: Paired Cleveland dumbbell plot on log2 fold-enrichment axis (borderless top/right)
        ax_e = fig.add_axes([0.715, bottom + 0.015, 0.255, box_h - 0.025])
        style_box(ax_e, grid_axis="x", full_frame=False)
        ax_e.axvline(1.0, color="#666D75", linestyle="--", linewidth=0.9, zorder=1)

        y_pos = np.arange(len(terms))[::-1]
        for yi, t_key in zip(y_pos, terms):
            r_meas = en_sub[(en_sub["term"] == t_key) & (en_sub["background"] == "Measured genes")].iloc[0]
            r_elig = en_sub[(en_sub["term"] == t_key) & (en_sub["background"] == "Eligible TF targets")].iloc[0]
            f_m, q_m = float(r_meas["fold_enrichment"]), float(r_meas["q_query"])
            f_e, q_e = float(r_elig["fold_enrichment"]), float(r_elig["q_query"])

            ax_e.plot([f_e, f_m], [yi, yi], color="#94A3B8", linewidth=1.6, zorder=2)
            ax_e.scatter(
                f_e,
                yi,
                s=64,
                facecolor=FILL["scGPT"] if q_e < 0.05 else "#FFFFFF",
                edgecolor=EDGE["scGPT"],
                linewidths=1.35,
                zorder=4,
            )
            ax_e.scatter(
                f_m,
                yi,
                s=64,
                facecolor=FILL["Spike"] if q_m < 0.05 else "#FFFFFF",
                edgecolor=EDGE["Spike"],
                linewidths=1.35,
                zorder=4,
            )

        ax_e.set_xscale("log", base=2)
        ax_e.set_xlim(0.85, 24.0)
        ax_e.set_xticks([1, 2, 4, 8, 16])
        ax_e.set_xticklabels(["1", "2", "4", "8", "16"], fontsize=8.8)
        ax_e.minorticks_off()
        ax_e.set_ylim(-0.6, len(terms) - 0.4)
        ax_e.set_yticks(y_pos)
        ax_e.set_yticklabels([_pretty_go_term(t) for t in terms], fontsize=8.5)
        if r_idx == 2:
            ax_e.set_xlabel("Fold enrichment (log scale) ↑", fontsize=9.8)

    # Bottom shared horizontal colorbar for panel a
    cax = fig.add_axes([0.135, 0.036, 0.255, 0.011])
    sm = plt.cm.ScalarMappable(cmap=CMAP_DIVERGING, norm=plt.Normalize(vmin=-1.0, vmax=1.0))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[-1.0, -0.5, 0.0, 0.5, 1.0])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8.2, width=0.6, length=2.2)
    cb.set_label("Target-gene Pearson r", fontsize=9.2, labelpad=2)

    caption = (
        "**Figure S7 | Target-gene coexpression modules and functional pathway enrichment in SHH, RHY 4, and WT.**\n"
        "**a**, Pairwise Pearson correlation matrices ($r$) across `Spike`-inferred downstream target genes in observed target populations (left, annotated with average-linkage module silhouette score) and three-seed ensemble `Spike` predictions (right) in `SHH`, `RHY 4`, and `WT`, ordered identically by hierarchical module assignments (`M1–M12`).\n"
        "**b**, Paired fold enrichment (log scale) of `Spike` target genes across Gene Ontology Biological Process and Reactome gene sets from Mouse MSigDB evaluated against all 5,000 measured genes (sky-blue circles) or eligible transcription-factor (TF) targets (apricot circles; solid markers, Benjamini–Hochberg $q < 0.05$; hollow white markers, $q \\ge 0.05$; vertical dashed line, `1x` null expectation)."
    )
    export_and_audit(fig, "FigureS7", 14.8, 12.2, panel_specs, caption)


def build_s8() -> None:
    configure_nature_rc()
    old_c = pd.read_csv(DP / "experiments/supplementary_refresh_20260929/tables/S6_component_means.csv")
    upd_c = pd.read_csv(DP / "outputs/manuscript_completion_no_figure5_20261113/component_updated_means.csv")
    comp = pd.concat([old_c[~old_c["dataset"].isin(["WT", "PSAPP"])], upd_c], ignore_index=True)
    lookup = {(r["dataset"], r["arm"]): r for _, r in comp.iterrows()}

    arms = [("global_shift", "Global shift"), ("expression_only", "Expression only"), ("graph", "Graph residual")]
    panels = [
        ("a", "Pearson", "Expression Pearson r ↑", ".4f", CMAP_PASTEL_BLUE),
        ("b", "RMSE", "Expression RMSE ↓", ".3f", CMAP_PASTEL_PLUM),
        ("c", "skill_vs_zero", "Neighborhood skill vs zero ↑", ".3f", CMAP_PASTEL_BLUE),
    ]

    fig = plt.figure(figsize=(14.4, 5.4))
    panel_specs = []
    col_x = [0.062, 0.392, 0.722]
    ax_w, ax_h = 0.228, 0.725
    bottom = 0.155

    for idx, (ltr, col_key, title, fmt, cmap) in enumerate(panels):
        left = col_x[idx]
        ax = fig.add_axes([left, bottom, ax_w, ax_h])
        panel_specs.append((ltr, left - 0.042, bottom + ax_h + 0.085))

        mat = np.zeros((8, 3), dtype=float)
        for i, ds in enumerate(DATASETS):
            for j, (arm_k, _) in enumerate(arms):
                mat[i, j] = float(lookup[(ds, arm_k)][col_key])
        mat[7, :] = mat[:7, :].mean(axis=0)

        vmin, vmax = float(mat.min()), float(mat.max())
        span = max(vmax - vmin, 1e-9)

        for i in range(8):
            yc = 7 - i - (0.24 if i == 7 else 0.0)
            for j in range(3):
                val = mat[i, j]
                q = (val - vmin) / span
                fc = cmap(0.12 + 0.85 * q)
                ax.add_patch(
                    mpatches.Rectangle((j - 0.47, yc - 0.46), 0.94, 0.92, facecolor=fc, edgecolor="#FFFFFF", linewidth=0.9)
                )
                ax.text(
                    j,
                    yc,
                    format(val, fmt),
                    ha="center",
                    va="center",
                    fontsize=9.0,
                    fontweight="bold" if (i == 7 or j == 2) else "normal",
                    color="#111111",
                )

        ax.plot([-0.47, 2.47], [0.38, 0.38], color="#94A3B8", linewidth=0.75, clip_on=False)
        ax.set_xlim(-0.50, 2.50)
        ax.set_ylim(-0.74, 7.50)
        for s in ax.spines.values():
            s.set_visible(False)

        ax.set_yticks([7 - i - (0.24 if i == 7 else 0.0) for i in range(8)])
        ax.set_yticklabels([DS_NAMES[d] for d in DATASETS] + ["Mean"], fontsize=9.4)
        for tl in ax.get_yticklabels():
            if tl.get_text() == "Mean":
                tl.set_fontweight("bold")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels([lbl for _, lbl in arms], rotation=26, ha="right", fontsize=9.2)
        for tl in ax.get_xticklabels():
            if tl.get_text() == "Graph residual":
                tl.set_fontweight("bold")
                tl.set_color(EDGE["Spike"])
        ax.tick_params(length=2.5, width=0.65)
        ax.set_title(title, fontsize=10.6, fontweight="bold", pad=8)

        cax = fig.add_axes([left + ax_w + 0.008, bottom + 0.04, 0.009, ax_h - 0.08])
        sm = plt.cm.ScalarMappable(cmap=_sub_cmap(cmap), norm=plt.Normalize(vmin=vmin, vmax=vmax))
        cb = fig.colorbar(sm, cax=cax)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=8.0, width=0.6, length=2.2)

    caption = (
        "**Figure S8 | Residual predictor component performance across seven datasets.**\n"
        "**a–c**, Per-dataset comparisons across `Global shift` (training population mean shift without learned residual), `Expression only` (residual multilayer perceptron trained with neighborhood supervision), and `Graph residual` (`Spike` full graph-attention residual model) for **a**, population-mean expression Pearson correlation ($r$, higher is better); **b**, population-mean expression root mean squared error (RMSE, lower is better); and **c**, neighborhood-contrast skill relative to a zero-contrast baseline (higher is better). Cells report three-seed means (seeds 41–43) on identical held-out splits; bottom bold `Mean` rows report unweighted seven-dataset averages."
    )
    export_and_audit(fig, "FigureS8", 14.4, 5.4, panel_specs, caption)


def build_s9() -> None:
    configure_nature_rc()
    prog_df = pd.read_csv(ST / "SupplementaryTables/FigureS09_animal_program_scores.csv")
    chains_df = pd.read_csv(ST / "SupplementaryTables/FigureS09_fold_chains.csv").set_index("fold")
    folds = ["F1", "F2", "F3", "F4"]

    fig = plt.figure(figsize=(14.2, 7.6))
    panel_specs = []

    # Shared borderless top legend matching Main Figure 4f,i exactly
    leg_handles = [
        mpatches.Patch(facecolor=FILL["Control"], edgecolor=EDGE["Control"], linewidth=1.0, label="Control"),
        mpatches.Patch(facecolor=FILL["Observed treated"], edgecolor=EDGE["Observed treated"], linewidth=1.0, label="Observed treated"),
        mpatches.Patch(facecolor=FILL["Spike"], edgecolor=EDGE["Spike"], linewidth=1.0, label="Spike"),
    ]
    fig.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.990),
        ncol=3,
        frameon=False,
        fontsize=10.2,
        columnspacing=1.8,
    )

    col_x = [0.068, 0.395, 0.722]
    ax_w = 0.255

    # Top row (a-c): Program scores across held-out folds F1-F4
    progs = [
        ("a", "IFN_response_subset", "Interferon response"),
        ("b", "cytotoxicity_subset", "Cytotoxicity"),
        ("c", "cholesterol_biosynthesis_subset", "Cholesterol biosynthesis"),
    ]
    states = [("control", "Control"), ("observed_treated", "Observed treated"), ("Spike", "Spike")]

    for idx, (ltr, p_key, p_title) in enumerate(progs):
        left, bottom, ax_h = col_x[idx], 0.560, 0.340
        ax = fig.add_axes([left, bottom, ax_w, ax_h])
        style_box(ax, grid_axis="y", full_frame=False)
        panel_specs.append((ltr, left - 0.042, bottom + ax_h + 0.055))

        x_centers = np.arange(len(folds), dtype=float)
        bw = 0.23
        for s_i, (st_raw, st_pal) in enumerate(states):
            offs = (s_i - 1.0) * (bw + 0.025)
            for f_i, f in enumerate(folds):
                vals = (
                    prog_df[(prog_df["fold"] == f) & (prog_df["program"] == p_key) & (prog_df["state"] == st_raw)]
                    .sort_values("animal")["value"]
                    .to_numpy(float)
                )
                mu = float(vals.mean())
                xc = x_centers[f_i] + offs
                ax.bar(xc, mu, width=bw, facecolor=FILL[st_pal], edgecolor=EDGE[st_pal], linewidth=0.95, zorder=2)
                ax.plot([xc, xc], [vals.min(), vals.max()], color="#333333", linewidth=1.0, zorder=4)
                for dx, vv in zip([-0.035, 0.035], vals):
                    ax.scatter(xc + dx, vv, s=18, facecolor="#FFFFFF", edgecolor=EDGE[st_pal], linewidths=0.95, zorder=5)

        ax.set_xlim(-0.55, 3.55)
        ax.set_ylim(0.0, 2.0)
        ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
        ax.set_xticks(x_centers)
        ax.set_xticklabels(folds, fontsize=9.8)
        if idx == 0:
            ax.set_ylabel("Mean program score (logCPM)", fontsize=9.8)
        ax.set_title(p_title, fontsize=10.4, fontweight="bold", pad=6)
        ax.tick_params(labelsize=9.0)

    # Bottom row (d-f): Paired horizontal delta bars for FN1-SDC2 cascade (exact Δ symbols matching Main Fig 4i)
    deltas = [
        ("d", "lr", "FN1–SDC2 support", "Δ support (logCPM²)", (-4.0, 0.25), [-4, -3, -2, -1, 0]),
        ("e", "tf", "Regulator expression", "Δ expression (logCPM)", (-0.040, 0.003), [-0.04, -0.03, -0.02, -0.01, 0]),
        ("f", "target", "Target expression", "Δ expression (logCPM)", (-0.16, 0.18), [-0.16, -0.08, 0, 0.08, 0.16]),
    ]
    for idx, (ltr, pref, d_title, x_lbl, xlim, xticks) in enumerate(deltas):
        left, bottom, ax_h = col_x[idx], 0.105, 0.340
        ax = fig.add_axes([left + (0.032 if idx > 0 else 0.0), bottom, ax_w - (0.032 if idx > 0 else 0.0), ax_h])
        style_box(ax, grid_axis="x", full_frame=False)
        panel_specs.append((ltr, left - 0.042, bottom + ax_h + 0.055))

        ax.axvline(0.0, color="#666D75", linestyle="--", linewidth=0.9, zorder=2)
        y_centers = np.arange(len(folds), dtype=float)[::-1]
        bh = 0.30
        y_labels = []
        for yi, f in zip(y_centers, folds):
            row = chains_df.loc[f]
            if idx == 0:
                y_labels.append(f)
            elif idx == 1:
                y_labels.append(f"{f} · {row['tf']}")
            else:
                y_labels.append(f"{f} · {row['target']}")

            v_pred = float(row[f"{pref}_predicted_delta"])
            v_obs = float(row[f"{pref}_observed_delta"])
            ax.barh(yi + bh * 0.56, v_pred, height=bh, facecolor=FILL["Spike"], edgecolor=EDGE["Spike"], linewidth=0.95, zorder=3)
            ax.barh(yi - bh * 0.56, v_obs, height=bh, facecolor=FILL["Observed treated"], edgecolor=EDGE["Observed treated"], linewidth=0.95, zorder=3)

        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.set_ylim(-0.60, 3.60)
        ax.set_yticks(y_centers)
        ax.set_yticklabels(y_labels, fontsize=8.8)
        ax.set_xlabel(x_lbl, fontsize=9.6)
        ax.set_title(d_title, fontsize=10.4, fontweight="bold", pad=6)
        ax.tick_params(labelsize=8.8)

    caption = (
        "**Figure S9 | MC38 treatment responses across four held-out animal folds.**\n"
        "**a–c**, Mean gene-program expression scores (`logCPM`) for **a**, interferon response; **b**, cytotoxicity; and **c**, cholesterol biosynthesis across four animal-level held-out folds (`F1–F4`, two mice per condition per fold; silver-gray bars, IgG `Control`; apricot bars, `Observed treated` anti-PD-1 mice; sky-blue bars, three-seed mean `Spike` predictions on held-out control mice; whiskers span the range of the two animals and open circles mark individual animals).\n"
        "**d–f**, Changes from the held-out control mean in **d**, spatial `FN1–SDC2` ligand–receptor support (`logCPM`$^2$); **e**, regulator expression (`logCPM`); and **f**, downstream target expression (`logCPM`) for the training-selected `FN1–SDC2` regulatory chain evaluated in each fold (`Spike`, sky blue; `Observed treated`, apricot; vertical dashed line, zero change)."
    )
    export_and_audit(fig, "FigureS9", 14.2, 7.6, panel_specs, caption)


def build_s10() -> None:
    configure_nature_rc()
    ver = json.loads((DP / "outputs/manuscript_numeric_update_20261113/FigureS8.png_verification.json").read_text())
    lookup = {(r["method"], int(r["gene_count"]), r["metric"]): r["new"] for r in ver["values"]}

    methods = ["Spike", "scGen", "scGPT", "CellOT", "State"]
    counts = [1000, 2000, 5000, 10000]
    count_labels = ["1k", "2k", "5k", "10k"]
    panels = [
        ("a", "Pearson_mean", "Expression Pearson r ↑", CMAP_PASTEL_BLUE, False),
        ("b", "RMSE_mean", "Expression RMSE ↓", CMAP_PASTEL_PLUM, True),
        ("c", "response", "Response Pearson r ↑", CMAP_PASTEL_BLUE, False),
    ]

    fig = plt.figure(figsize=(14.4, 4.9))
    panel_specs = []
    col_x = [0.068, 0.398, 0.728]
    ax_w, ax_h = 0.228, 0.695
    bottom = 0.165

    for idx, (ltr, m_key, title, cmap, lower_better) in enumerate(panels):
        left = col_x[idx]
        ax = fig.add_axes([left, bottom, ax_w, ax_h])
        panel_specs.append((ltr, left - 0.044, bottom + ax_h + 0.095))

        mat = np.full((len(methods), len(counts)), np.nan)
        for i, m in enumerate(methods):
            for j, c in enumerate(counts):
                val = lookup[(m, c, m_key)]
                if val is not None:
                    mat[i, j] = float(val)

        finite = mat[np.isfinite(mat)]
        vmin, vmax = float(finite.min()), float(finite.max())
        span = max(vmax - vmin, 1e-9)

        # Best per gene count column
        best_i_per_col = [
            int(np.nanargmin(mat[:, j])) if lower_better else int(np.nanargmax(mat[:, j]))
            for j in range(len(counts))
        ]

        for i, m in enumerate(methods):
            yc = len(methods) - 1 - i
            for j, c in enumerate(counts):
                val = mat[i, j]
                if np.isnan(val):
                    fc = "#F4F6F9"
                    txt = "—"
                else:
                    q = (val - vmin) / span
                    fc = cmap(0.12 + 0.85 * q)
                    txt = f"{val:.3f}"
                ax.add_patch(
                    mpatches.Rectangle((j - 0.47, yc - 0.46), 0.94, 0.92, facecolor=fc, edgecolor="#FFFFFF", linewidth=0.95)
                )
                is_best = (i == best_i_per_col[j]) and not np.isnan(val)
                ax.text(
                    j,
                    yc,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=9.2,
                    fontweight="bold" if is_best else "normal",
                    color="#666D75" if np.isnan(val) else "#111111",
                )

        ax.set_xlim(-0.50, 3.50)
        ax.set_ylim(-0.52, len(methods) - 0.48)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_yticks(np.arange(len(methods))[::-1])
        ax.set_yticklabels(methods, fontsize=9.6)
        for tl in ax.get_yticklabels():
            if tl.get_text() == "Spike":
                tl.set_fontweight("bold")
                tl.set_color(EDGE["Spike"])
        ax.set_xticks(range(len(counts)))
        ax.set_xticklabels(count_labels, fontsize=9.5)
        ax.set_xlabel("Number of input genes", fontsize=9.8)
        ax.tick_params(length=2.5, width=0.65)
        ax.set_title(title, fontsize=10.6, fontweight="bold", pad=8)

        cax = fig.add_axes([left + ax_w + 0.008, bottom + 0.04, 0.009, ax_h - 0.08])
        sm = plt.cm.ScalarMappable(cmap=_sub_cmap(cmap), norm=plt.Normalize(vmin=vmin, vmax=vmax))
        cb = fig.colorbar(sm, cax=cax)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=8.0, width=0.6, length=2.2)

    caption = (
        "**Figure S10 | Predictive performance across input gene-set sizes.**\n"
        "**a–c**, Equal-weight seven-dataset means (after averaging seeds 41–43 within each dataset) across `1,000` (`1k`), `2,000` (`2k`), `5,000` (`5k`), and `10,000` (`10k`) input genes on identical held-out populations for `Spike`, `scGen`, `scGPT`, `CellOT`, and `State` on **a**, population-mean expression Pearson correlation ($r$, higher is better); **b**, population-mean expression root mean squared error (RMSE, lower is better); and **c**, gene-wise response Pearson correlation ($r$, higher is better). Bold entries indicate the strongest method at each input gene count; `—` marks the omitted `scGen` `10k` seven-dataset aggregate where `PSAPP` lacked a complete valid three-seed result."
    )
    export_and_audit(fig, "FigureS10", 14.4, 4.9, panel_specs, caption)


if __name__ == "__main__":
    build_s6()
    build_s7()
    build_s8()
    build_s9()
    build_s10()
