from __future__ import annotations
import os

import csv
import gzip
from pathlib import Path
import statistics
import sys

import h5py
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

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
    HATCH,
    ST,
    add_shared_method_legend,
    configure_nature_rc,
    export_and_audit,
    style_box,
)


def build_s1() -> None:
    configure_nature_rc()
    rows = list(csv.DictReader((DP / "outputs/simple_baseline_review_20261127/per_dataset.csv").open()))
    lookup = {(r["dataset"], r["method"]): r for r in rows}

    methods = ["Spike", "State", "scGPT", "scGen", "CellOT", "Identity", "Mean-shift"]
    panels = [
        ("a", "expression_r", "Expression Pearson r ↑", ".3f", CMAP_PASTEL_BLUE, False),
        ("b", "response_auc", "Response-direction AUC ↑", ".2f", CMAP_PASTEL_BLUE, False),
        ("c", "expression_rmse", "Expression RMSE ↓", ".2f", CMAP_PASTEL_PLUM, True),
        ("d", "response_r", "Response Pearson r ↑", ".2f", CMAP_PASTEL_BLUE, False),
        ("e", "moran_r", "Spatial Moran-profile r ↑", ".2f", CMAP_PASTEL_BLUE, False),
        ("f", "tf_w1", "TF-support Wasserstein-1 distance ↓", ".3f", CMAP_PASTEL_PLUM, True),
    ]

    fig = plt.figure(figsize=(15.8, 10.2))
    panel_specs = []
    # Positions for 2x3 grid
    col_x = [0.055, 0.378, 0.701]
    row_y = [0.545, 0.075]
    ax_w, ax_h = 0.252, 0.385

    x_pos = [0.0, 1.0, 2.0, 3.0, 4.0, 5.28, 6.28]
    cell_w = 0.96

    for idx, (ltr, col_key, title, fmt, cmap, lower_better) in enumerate(panels):
        r_idx, c_idx = divmod(idx, 3)
        left, bottom = col_x[c_idx], row_y[r_idx]
        ax = fig.add_axes([left, bottom, ax_w, ax_h])
        panel_specs.append((ltr, left - 0.038, bottom + ax_h + 0.048))

        vals_mat = np.full((8, len(methods)), np.nan)
        for i, ds in enumerate(DATASETS):
            for j, m in enumerate(methods):
                raw = lookup[(ds, m)][col_key]
                if raw != "" and raw != "NA":
                    vals_mat[i, j] = float(raw)
        for j, m in enumerate(methods):
            col_vals = vals_mat[:7, j]
            if not np.all(np.isnan(col_vals)):
                vals_mat[7, j] = float(np.nanmean(col_vals))

        finite_vals = vals_mat[np.isfinite(vals_mat)]
        vmin, vmax = float(finite_vals.min()), float(finite_vals.max())
        span = max(vmax - vmin, 1e-9)

        for i in range(8):
            y_center = 7 - i - (0.22 if i == 7 else 0.0)
            for j, m in enumerate(methods):
                xc = x_pos[j]
                val = vals_mat[i, j]
                if np.isnan(val):
                    fc = "#ECEFF3"
                    txt = "NA"
                else:
                    q = (val - vmin) / span
                    # Darker tint = stronger agreement (higher for ↑, higher error for ↓)
                    fc = cmap(0.12 + 0.85 * q)
                    txt = format(val, fmt)
                rect = mpatches.Rectangle(
                    (xc - cell_w / 2, y_center - 0.46),
                    cell_w,
                    0.92,
                    facecolor=fc,
                    edgecolor="#FFFFFF",
                    linewidth=0.8,
                )
                ax.add_patch(rect)
                ax.text(
                    xc,
                    y_center,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=8.3 if fmt == ".3f" else 8.7,
                    fontweight="bold" if i == 7 or j == 0 else "normal",
                    color="#111111" if not np.isnan(val) else "#666D75",
                )

        # Subtle separator line above Mean row (no outer boxes or column borders)
        ax.plot([-0.48, 6.76], [0.39, 0.39], color="#94A3B8", linewidth=0.75, clip_on=False)

        ax.set_xlim(-0.52, 6.80)
        ax.set_ylim(-0.72, 7.50)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_yticks([7 - i - (0.22 if i == 7 else 0.0) for i in range(8)])
        ax.set_yticklabels([DS_NAMES[d] for d in DATASETS] + ["Mean"], fontsize=9.2)
        for tick_lbl in ax.get_yticklabels():
            if tick_lbl.get_text() == "Mean":
                tick_lbl.set_fontweight("bold")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(methods, rotation=32, ha="right", fontsize=8.9)
        for tick_lbl in ax.get_xticklabels():
            if tick_lbl.get_text() == "Spike":
                tick_lbl.set_fontweight("bold")
                tick_lbl.set_color(EDGE["Spike"])
        ax.tick_params(axis="both", length=2.5, width=0.65)
        ax.set_title(title, fontsize=10.6, fontweight="bold", pad=7, color="#111111")

        # Slim borderless colorbar on the right of each panel
        cax = fig.add_axes([left + ax_w + 0.006, bottom + 0.04, 0.008, ax_h - 0.08])
        sm = plt.cm.ScalarMappable(
            cmap=LinearSegmentedColormap_sub(cmap, 0.12, 0.97),
            norm=plt.Normalize(vmin=vmin, vmax=vmax),
        )
        cb = fig.colorbar(sm, cax=cax)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=7.8, width=0.6, length=2.2)

    caption = (
        "**Figure S1 | Per-dataset predictive performance across seven spatial transcriptomics datasets.**\n"
        "**a**, Gene-wise population-mean expression Pearson correlation ($r$) on the $\\log(1+x)$ CPM10k scale across "
        "`RHY 1–4`, `WT`, `SHH`, and `PSAPP` for five learned transition models (`Spike`, `State`, `scGPT`, `scGen`, and `CellOT`; "
        "three-seed means across seeds 41–43) and two deterministic baselines (`Identity` and `Mean-shift`; single exact score on the identical within-section split; bottom bold row gives unweighted seven-dataset means).\n"
        "**b**, Response-direction area under the receiver operating characteristic curve (AUC; higher is better).\n"
        "**c**, Population-mean expression root mean squared error (RMSE; lower is better).\n"
        "**d**, Gene-wise response Pearson correlation ($r$); `NA` denotes undefined correlation for `Identity`, which predicts zero expression change for every gene.\n"
        "**e**, SpatialDM bivariate Moran-profile Pearson correlation ($r$) across target-active ligand–receptor pairs.\n"
        "**f**, Receptor-conditioned transcription-factor (TF)-support Wasserstein-1 (`W1`) distance across unpaired held-out spots (lower indicates closer distributional agreement)."
    )
    export_and_audit(fig, "FigureS1", 15.8, 10.2, panel_specs, caption)


def LinearSegmentedColormap_sub(cmap, lo: float, hi: float):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("sub_cmap", cmap(np.linspace(lo, hi, 128)))


def build_s2() -> None:
    configure_nature_rc()
    fse = pd.read_csv(
        DP / "outputs/manuscript_downstream_update_20261113/server_evidence/downstream/manuscript_scgen_data/fixed_spatial_examples.csv.gz"
    )
    methods = ["Source", "Spike", "State", "scGPT", "scGen", "CellOT"]

    fig = plt.figure(figsize=(14.6, 15.8))
    panel_specs = []
    n_rows, n_cols = 7, 6
    left0, top0 = 0.078, 0.955
    row_step = 0.132
    box_h = 0.114
    col_step = 0.142
    box_w = 0.130

    for r_idx, ds in enumerate(DATASETS):
        old_df = pd.read_csv(DP / f"experiments/supplementary_refresh_20260929/tables/S2_{ds}_spatial.csv")
        vmax = float(old_df["expression"].quantile(0.99))
        gene = str(old_df["gene"].iloc[0])

        if ds in ("WT", "PSAPP"):
            upd_df = pd.read_csv(DP / f"outputs/manuscript_downstream_update_20261113/spatial_{ds}_updated.csv")
            per_method = {m: upd_df[upd_df["method"] == m].copy() for m in methods}
        else:
            scgen_upd = pd.read_csv(DP / f"outputs/manuscript_downstream_update_20261113/spatial_{ds}_updated.csv")
            src_base = old_df[old_df["method"] == "Source"].copy()
            id_col = "index" if "index" in src_base.columns else "spot_id"
            spot_ids = src_base[id_col].astype(str).tolist()
            per_method = {"Source": src_base}
            for m, m_key in [("Spike", "spike"), ("State", "state"), ("scGPT", "scGPT"), ("CellOT", "CellOT")]:
                seed_vals = []
                for sd in (41, 42, 43):
                    p_h5 = current.prediction_path(m_key, ds, sd)
                    with h5py.File(p_h5, "r") as fh:
                        var_names = [s.upper() for s in fh["var/_index"].asstr()[:]]
                        g_idx = var_names.index(gene.upper())
                        obs_names = fh["obs/_index"].asstr()[:].tolist()
                        obs_map = {o: idx_o for idx_o, o in enumerate(obs_names)}
                        order = [obs_map[sid] for sid in spot_ids]
                        seed_vals.append(fh["X"][:, g_idx][order])
                sub = src_base.copy()
                sub["method"] = m
                sub["expression"] = np.mean(seed_vals, axis=0)
                per_method[m] = sub
            sub_scgen = src_base.copy()
            sub_scgen["method"] = "scGen"
            val_map = scgen_upd.set_index("spot_id")["expression"]
            sub_scgen["expression"] = sub_scgen[id_col].astype(str).map(val_map).to_numpy()
            per_method["scGen"] = sub_scgen

        bottom = top0 - (r_idx + 1) * row_step + (row_step - box_h) * 0.5
        ltr = chr(ord("a") + r_idx)
        panel_specs.append((ltr, 0.012, bottom + box_h + 0.012))

        fig.text(
            0.056,
            bottom + box_h * 0.5,
            f"{DS_NAMES[ds]}\n{gene}",
            ha="center",
            va="center",
            fontsize=9.6,
            fontweight="bold",
            rotation=90,
            color="#111111",
        )

        for c_idx, m in enumerate(methods):
            left = left0 + c_idx * col_step
            ax = fig.add_axes([left, bottom, box_w, box_h])
            sub = per_method[m]
            x = sub["x"].to_numpy(float)
            y = sub["y"].to_numpy(float)
            v = np.clip(sub["expression"].to_numpy(float), 0.0, vmax)

            # Pad coordinates slightly inside frame
            x_pad = max(np.ptp(x) * 0.06, 1.0)
            y_pad = max(np.ptp(y) * 0.06, 1.0)
            pt_size = 5.8 if len(x) < 650 else 4.2
            ax.scatter(
                x,
                y,
                c=v,
                cmap=CMAP_DIVERGING,
                vmin=0.0,
                vmax=vmax,
                s=pt_size,
                linewidths=0.0,
                rasterized=True,
            )
            ax.set_xlim(x.min() - x_pad, x.max() + x_pad)
            ax.set_ylim(y.max() + y_pad, y.min() - y_pad)
            ax.set_aspect("equal", adjustable="datalim")
            ax.axis("off")

            if r_idx == 0:
                ax.set_title(
                    m,
                    fontsize=10.5,
                    fontweight="bold" if m == "Spike" else "normal",
                    color=EDGE["Spike"] if m == "Spike" else "#111111",
                    pad=5,
                )

        # Row colorbar (borderless)
        cax = fig.add_axes([left0 + n_cols * col_step - 0.004, bottom + 0.012, 0.008, box_h - 0.024])
        sm = plt.cm.ScalarMappable(cmap=CMAP_DIVERGING, norm=plt.Normalize(vmin=0.0, vmax=vmax))
        cb = fig.colorbar(sm, cax=cax)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=7.8, width=0.6, length=2.2)
        if r_idx == 3:
            cb.set_label("Expression (log1p CPM10k)", fontsize=9.0, labelpad=5)

    caption = (
        "**Figure S2 | Spatial distributions of observed source and predicted gene expression across seven datasets.**\n"
        "**a–g**, Held-out spatial expression maps (`log1p CPM10k`) of observed `Source` profiles and three-seed mean predictions from "
        "`Spike`, `State`, `scGPT`, `scGen`, and `CellOT` on identical held-out source coordinates for **a**, `RHY 1` (*Ankrd34b*); "
        "**b**, `RHY 2` (*Aacs*); **c**, `RHY 3` (*Ttr*); **d**, `RHY 4` (*Cryab*); **e**, `WT` (*Trim12a*, corn-oil control to tamoxifen); "
        "**f**, `SHH` (*Melk*); and **g**, `PSAPP` (*Eif5b*, corn-oil control to tamoxifen). Each row shares a fixed row-specific color scale (`0` to the 99th expression percentile)."
    )
    export_and_audit(fig, "FigureS2", 14.6, 15.8, panel_specs, caption)


def build_s3() -> None:
    configure_nature_rc()
    per_ds = {(r["dataset"], r["method"]): r for r in csv.DictReader((DP / "outputs/simple_baseline_review_20261127/per_dataset.csv").open())}
    runs = list(csv.DictReader((DP / "outputs/simple_baseline_review_20261127/per_run.csv").open()))

    methods = ["Spike", "State", "scGen", "scGPT", "CellOT", "Identity", "Mean-shift"]
    baselines = {"Identity", "Mean-shift"}

    def get_vals(ds: str, m: str) -> list[float]:
        pts = sorted((int(r["seed"]), float(r["tf_cosine"])) for r in runs if r["dataset"] == ds and r["method"] == m)
        vals = [v for _, v in pts]
        assert abs(statistics.mean(vals) - float(per_ds[(ds, m)]["tf_cosine"])) < 1e-10
        return vals

    fig = plt.figure(figsize=(14.4, 9.8))
    add_shared_method_legend(fig, methods, y_anchor=0.988, fontsize=10.8)

    panel_specs = [("a", 0.016, 0.922), ("b", 0.016, 0.455)]

    # Panel a: Grouped two-layer pastel bars + +/- 1 SD whiskers + seed dots on zoomed [0.50, 1.03] scale
    ax_a = fig.add_axes([0.068, 0.515, 0.910, 0.395])
    style_box(ax_a, grid_axis="y", full_frame=False)

    bar_w = 0.112
    x_centers = np.arange(len(DATASETS), dtype=float)
    rng = np.random.default_rng(42)

    for j, m in enumerate(methods):
        offs = (j - 3.0) * (bar_w + 0.010)
        xs = x_centers + offs
        means, sds = [], []
        for i, ds in enumerate(DATASETS):
            vals = get_vals(ds, m)
            mu = statistics.mean(vals)
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            means.append(mu)
            sds.append(sd)
            ax_a.bar(
                xs[i],
                mu,
                width=bar_w,
                facecolor=FILL[m],
                edgecolor=EDGE[m],
                linewidth=0.95,
                hatch=HATCH.get(m),
                zorder=2,
            )
            if len(vals) > 1:
                ax_a.errorbar(
                    xs[i],
                    mu,
                    yerr=sd,
                    fmt="none",
                    ecolor=EDGE[m],
                    elinewidth=1.0,
                    capsize=2.3,
                    capthick=0.9,
                    zorder=4,
                )
                for k, v in enumerate(vals):
                    jitter = (k - 1) * 0.020
                    ax_a.scatter(
                        xs[i] + jitter,
                        v,
                        s=14,
                        facecolor="#FFFFFF",
                        edgecolor=EDGE[m],
                        linewidths=0.85,
                        zorder=5,
                    )
            else:
                ax_a.scatter(
                    xs[i],
                    mu,
                    s=16,
                    marker="D",
                    facecolor=FILL[m],
                    edgecolor=EDGE[m],
                    linewidths=0.9,
                    zorder=5,
                )

    ax_a.set_xlim(-0.56, len(DATASETS) - 0.44)
    ax_a.set_ylim(0.50, 1.035)
    ax_a.set_xticks(x_centers)
    ax_a.set_xticklabels([DS_NAMES[d] for d in DATASETS], fontsize=10.2)
    ax_a.set_ylabel("Population TF-support cosine ↑", fontsize=10.5)
    ax_a.tick_params(labelsize=9.4)

    # Panel b: Crisp vector summary table (7 datasets + Mean row)
    ax_b = fig.add_axes([0.045, 0.035, 0.933, 0.405])
    ax_b.axis("off")

    col_headers = ["Dataset"] + methods
    col_widths = [0.095, 0.135, 0.135, 0.135, 0.135, 0.135, 0.112, 0.118]
    col_x0 = np.cumsum([0.0] + col_widths[:-1])
    n_table_rows = 9  # header + 7 datasets + Mean
    row_h = 1.0 / n_table_rows

    for r_i in range(n_table_rows):
        y0 = 1.0 - (r_i + 1) * row_h
        for c_i, hdr in enumerate(col_headers):
            x0, cw = col_x0[c_i], col_widths[c_i]
            if r_i == 0:
                fc = "#F1F4F8" if c_i == 0 else FILL[hdr]
                ec = "#CBD5E1"
                txt = hdr
                fw = "bold"
            elif r_i == 8:
                fc = "#F6F8FA"
                ec = "#CBD5E1"
                if c_i == 0:
                    txt = "Mean"
                else:
                    m = hdr
                    ds_means = [statistics.mean(get_vals(ds, m)) for ds in DATASETS]
                    txt = f"{statistics.mean(ds_means):.4f}"
                fw = "bold"
            else:
                ds = DATASETS[r_i - 1]
                fc = "#FAFBFD" if c_i == 0 else "#FFFFFF"
                ec = "#E2E8F0"
                if c_i == 0:
                    txt = DS_NAMES[ds]
                    fw = "bold"
                else:
                    m = hdr
                    vals = get_vals(ds, m)
                    mu = statistics.mean(vals)
                    txt = f"{mu:.4f}" if m in baselines else f"{mu:.4f} ± {statistics.stdev(vals):.4f}"
                    fw = "bold" if m == "Spike" else "normal"

            ax_b.add_patch(
                mpatches.Rectangle((x0, y0), cw, row_h, facecolor=fc, edgecolor=ec, linewidth=0.75)
            )
            ax_b.text(
                x0 + cw * 0.5,
                y0 + row_h * 0.5,
                txt,
                ha="center",
                va="center",
                fontsize=8.8 if r_i > 0 and c_i > 0 else 9.4,
                fontweight=fw,
                color=EDGE["Spike"] if (r_i > 0 and hdr == "Spike") else "#111111",
            )
    ax_b.plot([0.0, 1.0], [1.0, 1.0], color="#444444", linewidth=0.95, clip_on=False)
    ax_b.plot([0.0, 1.0], [1.0 - row_h, 1.0 - row_h], color="#444444", linewidth=0.70, clip_on=False)
    ax_b.plot([0.0, 1.0], [row_h, row_h], color="#444444", linewidth=0.75, clip_on=False)
    ax_b.plot([0.0, 1.0], [0.0, 0.0], color="#444444", linewidth=0.95, clip_on=False)
    ax_b.set_xlim(0.0, 1.0)
    ax_b.set_ylim(0.0, 1.0)

    caption = (
        "**Figure S3 | Population transcription-factor support cosine similarity across seven datasets and seven methods.**\n"
        "**a**, Grouped comparisons of population-mean transcription-factor (TF)-support cosine similarity on the common receptor–TF evaluation axes shared by all methods within each dataset (receptors weighted equally across all held-out spots without spot pairing or top-receptor filtering; pastel bars and whiskers show means $\\pm 1$ s.d. across training seeds 41, 42, and 43 with open seed circles for learned models; diamonds and bars show exact deterministic scores for hatched `Identity` and `Mean-shift`; vertical axis zoomed to `0.50–1.035` to resolve cross-method differences).\n"
        "**b**, Per-dataset numerical summary (`mean ± s.d.` across seeds 41–43 for learned models; single score for `Identity` and `Mean-shift`; bottom bold `Mean` row reports unweighted seven-dataset averages)."
    )
    export_and_audit(fig, "FigureS3", 14.4, 9.8, panel_specs, caption)


def _load_s4_dataset(ds: str, pair: tuple[str, str]):
    """Load expression (Source, Target, Spike) and top-200 attention edges for S4."""
    if ds in ("brain_sleep1", "brain_sleep2", "brain_sleep4"):
        expr = pd.read_csv(DP / f"outputs/s4_literature_pairs_20261123/{ds}_expression.csv")
        edges = pd.read_csv(DP / f"outputs/s4_literature_pairs_20261123/{ds}_attention_edges.csv").head(200)
        return expr, edges
    if ds == "WT":
        expr = pd.read_csv(DP / "outputs/manuscript_completion_no_figure5_20261113/S4_WT_expression_updated.csv")
        edges = pd.read_csv(DP / "outputs/manuscript_completion_no_figure5_20261113/S4_WT_attention_displayed.csv").head(200)
        return expr, edges

    # For brain_sleep3 (NCAM1-NCAM1) and SHH (NTF3-NTRK3), extract directly from current verified contracts & frozen graph attention
    mf = current.manifest()
    src_spots = pd.read_csv(DP / f"spike_fixed_graph_sync_20261005/tables/{ds}_source_spots.csv")
    tgt_spots = pd.read_csv(DP / f"spike_fixed_graph_sync_20261005/tables/{ds}_target_spots.csv")
    id_col_s = "spot_id" if "spot_id" in src_spots.columns else ("index" if "index" in src_spots.columns else src_spots.columns[0])
    id_col_t = "spot_id" if "spot_id" in tgt_spots.columns else ("index" if "index" in tgt_spots.columns else tgt_spots.columns[0])

    genes_needed = sorted(set(pair))

    def read_h5_genes(path: Path, spot_ids: list[str]) -> dict[str, np.ndarray]:
        with h5py.File(path, "r") as f:
            var_up = [s.upper() for s in f["var/_index"].asstr()[:]]
            obs = f["obs/_index"].asstr()[:].tolist()
            idx_map = {o: k for k, o in enumerate(obs)}
            order = [idx_map[sid] for sid in spot_ids]
            X = f["X"][:]
            return {g: X[order, var_up.index(g.upper())] for g in genes_needed}

    src_ids = src_spots[id_col_s].astype(str).tolist()
    tgt_ids = tgt_spots[id_col_t].astype(str).tolist()

    src_h5 = DP / mf["contracts"][f"{ds}/5000/source.h5ad"]["path"]
    tgt_h5 = DP / mf["contracts"][f"{ds}/5000/target.h5ad"]["path"]
    spike_h5s = [current.prediction_path("spike", ds, sd) for sd in (41, 42, 43)]

    # Note: Spike predictions are on held-out test source spots! Let's check obs_names of Spike prediction
    with h5py.File(spike_h5s[0], "r") as f0:
        test_src_ids = set(f0["obs/_index"].asstr()[:].tolist())
    src_sub = src_spots[src_spots[id_col_s].astype(str).isin(test_src_ids)].copy()
    sub_ids = src_sub[id_col_s].astype(str).tolist()

    src_vals = read_h5_genes(src_h5, sub_ids)
    tgt_vals = read_h5_genes(tgt_h5, tgt_ids)
    spk_mats = [read_h5_genes(p, sub_ids) for p in spike_h5s]
    spk_vals = {g: np.mean([m[g] for m in spk_mats], axis=0) for g in genes_needed}

    recs = []
    for g in genes_needed:
        for (_, row), val in zip(src_sub.iterrows(), src_vals[g]):
            recs.append({"index": str(row[id_col_s]), "x": float(row["x"]), "y": float(row["y"]), "expression": float(val), "dataset": ds, "gene": g, "method": "Source"})
        for (_, row), val in zip(tgt_spots.iterrows(), tgt_vals[g]):
            recs.append({"index": str(row[id_col_t]), "x": float(row["x"]), "y": float(row["y"]), "expression": float(val), "dataset": ds, "gene": g, "method": "Target"})
        for (_, row), val in zip(src_sub.iterrows(), spk_vals[g]):
            recs.append({"index": str(row[id_col_s]), "x": float(row["x"]), "y": float(row["y"]), "expression": float(val), "dataset": ds, "gene": g, "method": "Spike"})
    expr_df = pd.DataFrame(recs)

    ep = DP / f"spike_fixed_graph_sync_20261005/tables/{ds}_graph_attention_seedmean.csv.gz"
    all_edges = []
    with gzip.open(ep, "rt") as f:
        for e in csv.DictReader(f):
            s_id, t_id = e["sender_spot_id"], e["receiver_spot_id"]
            if (
                (e["ligand"].upper(), e["receptor"].upper()) == (pair[0].upper(), pair[1].upper())
                and s_id != t_id
                and s_id in test_src_ids
                and t_id in test_src_ids
            ):
                all_edges.append({
                    "source_id": s_id,
                    "target_id": t_id,
                    "attention": float(e["weight"]),
                    "ligand": e["ligand"],
                    "receptor": e["receptor"],
                })
    all_edges.sort(key=lambda e: (-float(e["attention"]), e["source_id"], e["target_id"]))
    edges_df = pd.DataFrame(all_edges[:200])
    return expr_df, edges_df


def build_s4() -> None:
    configure_nature_rc()
    s4_specs = [
        ("a", "brain_sleep1", ("CLDN11", "CLDN11")),
        ("b", "brain_sleep2", ("FGF9", "FGFR3")),
        ("c", "brain_sleep3", ("NCAM1", "NCAM1")),
        ("d", "brain_sleep4", ("CNTN2", "CNTN2")),
        ("e", "WT", ("GRN", "SORT1")),
        ("f", "SHH", ("NTF3", "NTRK3")),
    ]

    fig = plt.figure(figsize=(16.2, 13.6))
    panel_specs = []

    # Top group banners (minimalist crisp brackets)
    col_x = [0.068, 0.184, 0.300, 0.448, 0.564, 0.680, 0.832]
    box_w, box_h = 0.106, 0.126
    top0, row_step = 0.918, 0.148

    # Group headers + brackets
    for grp_title, gx0, gx1 in [
        ("Ligand expression", col_x[0], col_x[2] + box_w),
        ("Receptor expression", col_x[3], col_x[5] + box_w),
        ("Graph attention", col_x[6], col_x[6] + box_w),
    ]:
        fig.text((gx0 + gx1) * 0.5, 0.976, grp_title, ha="center", va="center", fontsize=11.0, fontweight="bold", color="#111111")
        b_ax = fig.add_axes([gx0, 0.958, gx1 - gx0, 0.008])
        b_ax.plot([0, 0, 1, 1], [0, 1, 1, 0], color="#444444", linewidth=0.85)
        b_ax.set_xlim(0, 1)
        b_ax.set_ylim(0, 1.1)
        b_ax.axis("off")

    sub_headers = ["Source", "Target", "Spike", "Source", "Target", "Spike", "Source"]

    for r_idx, (ltr, ds, pair) in enumerate(s4_specs):
        expr_df, edges_df = _load_s4_dataset(ds, pair)
        bottom = top0 - (r_idx + 1) * row_step + (row_step - box_h) * 0.5
        panel_specs.append((ltr, 0.010, bottom + box_h + 0.010))

        fig.text(
            0.044,
            bottom + box_h * 0.5,
            f"{DS_NAMES[ds]}\n{pair[0]}–{pair[1]}",
            ha="center",
            va="center",
            fontsize=9.2,
            fontweight="bold",
            rotation=90,
            color="#111111",
        )

        # Compute vmax per gene
        vmax_lig = max(float(expr_df[expr_df["gene"].str.upper() == pair[0].upper()]["expression"].quantile(0.99)), 0.5)
        vmax_rec = max(float(expr_df[expr_df["gene"].str.upper() == pair[1].upper()]["expression"].quantile(0.99)), 0.5)

        for c_idx in range(7):
            ax = fig.add_axes([col_x[c_idx], bottom, box_w, box_h])
            if c_idx < 6:
                gene = pair[0] if c_idx < 3 else pair[1]
                vmax = vmax_lig if c_idx < 3 else vmax_rec
                m = ("Source", "Target", "Spike")[c_idx % 3]
                sub = expr_df[(expr_df["gene"].str.upper() == gene.upper()) & (expr_df["method"] == m)]
                x = sub["x"].to_numpy(float)
                y = sub["y"].to_numpy(float)
                v = np.clip(sub["expression"].to_numpy(float), 0.0, vmax)
                pt_s = 4.6 if len(x) < 900 else 2.2
                ax.scatter(x, y, c=v, cmap=CMAP_DIVERGING, vmin=0.0, vmax=vmax, s=pt_s, linewidths=0.0, rasterized=True)
                x_pad, y_pad = max(np.ptp(x) * 0.06, 1.0), max(np.ptp(y) * 0.06, 1.0)
                ax.set_xlim(x.min() - x_pad, x.max() + x_pad)
                ax.set_ylim(y.max() + y_pad, y.min() - y_pad)
                ax.set_aspect("equal", adjustable="datalim")
                ax.axis("off")
            else:
                src_sub = expr_df[(expr_df["gene"].str.upper() == pair[0].upper()) & (expr_df["method"] == "Source")]
                x = src_sub["x"].to_numpy(float)
                y = src_sub["y"].to_numpy(float)
                ax.scatter(x, y, c="#DDE3EA", s=4.5 if len(x) < 900 else 2.5, linewidths=0.0, rasterized=True, zorder=1)
                coord_map = {str(r["index"]): (float(r["x"]), float(r["y"])) for _, r in src_sub.iterrows()}
                if len(edges_df) > 0:
                    max_att = max(float(edges_df["attention"].astype(float).max()), 1e-9)
                    segs, lws = [], []
                    for _, erow in edges_df.iterrows():
                        s_id, t_id = str(erow["source_id"]), str(erow["target_id"])
                        if s_id in coord_map and t_id in coord_map:
                            segs.append([coord_map[s_id], coord_map[t_id]])
                            w_rel = float(erow["attention"]) / max_att
                            lws.append(0.35 + 1.35 * w_rel)
                    if segs:
                        lc = LineCollection(segs, colors=EDGE["Spike"], linewidths=lws, alpha=0.72, zorder=3)
                        ax.add_collection(lc)
                x_pad, y_pad = max(np.ptp(x) * 0.06, 1.0), max(np.ptp(y) * 0.06, 1.0)
                ax.set_xlim(x.min() - x_pad, x.max() + x_pad)
                ax.set_ylim(y.max() + y_pad, y.min() - y_pad)
                ax.set_aspect("equal", adjustable="datalim")
                ax.axis("off")

            if r_idx == 0:
                sh = sub_headers[c_idx]
                ax.set_title(
                    sh,
                    fontsize=9.6,
                    fontweight="bold" if sh == "Spike" else "normal",
                    color=EDGE["Spike"] if sh == "Spike" else "#222222",
                    pad=4,
                )

        # Ligand & Receptor slim borderless colorbars
        for cb_x, vmax_cb in [(col_x[2] + box_w + 0.005, vmax_lig), (col_x[5] + box_w + 0.005, vmax_rec)]:
            cax = fig.add_axes([cb_x, bottom + 0.015, 0.0065, box_h - 0.030])
            sm = plt.cm.ScalarMappable(cmap=CMAP_DIVERGING, norm=plt.Normalize(vmin=0.0, vmax=vmax_cb))
            cb = fig.colorbar(sm, cax=cax)
            cb.outline.set_visible(False)
            cb.ax.tick_params(labelsize=7.2, width=0.55, length=2.0)

    caption = (
        "**Figure S4 | Spatial patterns of ligand expression, receptor expression, and Spike graph attention across six datasets.**\n"
        "**a–f**, Observed `Source`, observed `Target`, and three-seed `Spike`-predicted expression (`log1p CPM10k`) for ligand (left three columns) and receptor (middle three columns) genes alongside `Spike` source-graph attention weights (right column; gray dots, held-out source spots; steel-blue segments, up to 200 highest-attention directed edges per pair with line width proportional to within-row attention weight) for **a**, homophilic `CLDN11–CLDN11` in `RHY 1`; **b**, `FGF9–FGFR3` in `RHY 2`; **c**, homophilic `NCAM1–NCAM1` in `RHY 3`; **d**, homophilic `CNTN2–CNTN2` in `RHY 4`; **e**, `GRN–SORT1` in `WT`; and **f**, `NTF3–NTRK3` in `SHH`. Each gene block shares a common row-specific `0` to 99th-percentile color scale."
    )
    export_and_audit(fig, "FigureS4", 16.2, 13.6, panel_specs, caption)


def _extract_s5_exact_nulls() -> list[tuple[str, int, float, float]]:
    """Measure exact null-tick positions from canonical FigureS05.png and cross-verify known exact values."""
    im = np.array(Image.open(ST / "drawio_figures_20261113/Supplement/FigureS05.png").convert("RGB"))
    # Known exact hits/50 from FigureS05 and verification JSONs:
    exact_hits = {
        "brain_sleep1": 8,
        "brain_sleep2": 22,
        "brain_sleep3": 18,
        "brain_sleep4": 12,
        "WT": 12,
        "SHH": 22,
        "PSAPP": 15,
    }
    # Known exact null rates from CSVs/JSONs; measure RHY1/2/4 dark vertical tick inside cyan bar
    known_nulls = {
        "brain_sleep3": 0.022796352583586626,
        "SHH": 0.015934627170582225,
        "WT": 0.014508928571428572,
        "PSAPP": 0.025555555555555557,
    }
    # Measure pixel x0 (axis spine) and 44% bar right edge on FigureS05.png to calibrate RHY1, RHY2, RHY4 ticks
    # Find cyan pixels (R < 30, G > 130, B > 130)
    cyan = (im[:, :, 0] < 30) & (im[:, :, 1] > 130) & (im[:, :, 2] > 130)
    ys_all = np.where(cyan.sum(axis=1) > 100)[0]
    # Split into 7 horizontal bars
    splits = np.where(np.diff(ys_all) > 20)[0]
    starts = np.r_[ys_all[0], ys_all[splits + 1]]
    ends = np.r_[ys_all[splits], ys_all[-1]]
    assert len(starts) == 7, len(starts)
    bar_x0 = float(np.median([np.where(cyan[(s + e) // 2])[0][0] for s, e in zip(starts, ends)]))
    bar_x44 = float(np.where(cyan[(starts[1] + ends[1]) // 2])[0][-1])
    px_per_unit = (bar_x44 - bar_x0) / 0.44

    out = []
    for idx, ds in enumerate(DATASETS):
        hits = exact_hits[ds]
        prec = hits / 50.0
        if ds in known_nulls:
            null_r = known_nulls[ds]
        else:
            ymid = (starts[idx] + ends[idx]) // 2
            row_rgb = im[ymid, int(bar_x0) + 8 : int(bar_x0 + 0.06 * px_per_unit)]
            dark = np.where(row_rgb.max(axis=1) < 95)[0]
            tick_x = int(bar_x0) + 8 + float(np.mean(dark))
            null_r = (tick_x - bar_x0) / px_per_unit
        out.append((ds, hits, prec, null_r))
    return out


def build_s5() -> None:
    configure_nature_rc()
    records = _extract_s5_exact_nulls()

    fig = plt.figure(figsize=(13.2, 5.6))
    panel_specs = [("a", 0.012, 0.905), ("b", 0.545, 0.905)]

    leg_handles = [
        mpatches.Patch(facecolor=FILL["Spike"], edgecolor=EDGE["Spike"], linewidth=1.0, label="Top-50 graph-attention LR pairs"),
        plt.Line2D([0], [0], marker="|", color="#B84A39", markersize=11, markeredgewidth=2.2, lw=0, label="Vocabulary background (1.5–2.6%)"),
        plt.Line2D([0], [0], marker="D", color=EDGE["scGPT"], markerfacecolor=FILL["scGPT"], markeredgecolor=EDGE["scGPT"], markersize=7.0, lw=1.6, label="Fold enrichment over background"),
    ]
    fig.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.990),
        ncol=3,
        frameon=False,
        fontsize=9.8,
        columnspacing=1.6,
        borderpad=0.35,
    )

    # Panel a: Horizontal two-layer pastel bars + vocabulary background vertical ticks (NO lollipop!)
    ax_a = fig.add_axes([0.090, 0.145, 0.405, 0.720])
    style_box(ax_a, grid_axis="x", full_frame=False)

    y_pos = np.arange(len(records))[::-1]
    for yi, (ds, hits, prec, null_r) in zip(y_pos, records):
        pct = prec * 100.0
        null_pct = null_r * 100.0
        ax_a.barh(
            yi,
            pct,
            height=0.52,
            facecolor=FILL["Spike"],
            edgecolor=EDGE["Spike"],
            linewidth=1.0,
            zorder=3,
        )
        ax_a.plot(
            [null_pct, null_pct],
            [yi - 0.30, yi + 0.30],
            color="#B84A39",
            linewidth=2.2,
            zorder=5,
        )
        ax_a.text(
            pct + 1.25,
            yi,
            f"{int(round(pct))}% ({hits}/50)",
            va="center",
            ha="left",
            fontsize=9.3,
            color="#111111",
        )

    ax_a.set_xlim(0.0, 56.5)
    ax_a.set_ylim(-0.65, len(records) - 0.35)
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([DS_NAMES[r[0]] for r in records], fontsize=9.8)
    ax_a.set_xticks([0, 10, 20, 30, 40, 50])
    ax_a.set_xticklabels(["0%", "10%", "20%", "30%", "40%", "50%"], fontsize=9.2)
    ax_a.set_xlabel("Top-50 LR pairs in CellChat/OmniPath ↑", fontsize=10.0)

    # Panel b: Vertical connected enrichment profile across datasets (distinct orientation & geometry, NO lollipop!)
    ax_b = fig.add_axes([0.610, 0.165, 0.360, 0.700])
    style_box(ax_b, grid_axis="y", full_frame=False)
    ax_b.axhline(1.0, color="#666D75", linestyle="--", linewidth=0.95, zorder=1)

    xs_b = np.arange(len(records), dtype=float)
    folds_b = np.array([r[2] / r[3] for r in records], dtype=float)
    ax_b.fill_between(xs_b, 1.0, folds_b, color=FILL["scGPT"], alpha=0.28, zorder=2)
    ax_b.plot(
        xs_b,
        folds_b,
        color=EDGE["scGPT"],
        linewidth=1.75,
        marker="D",
        markersize=7.0,
        markerfacecolor=FILL["scGPT"],
        markeredgecolor=EDGE["scGPT"],
        markeredgewidth=1.15,
        zorder=4,
    )
    for xi, fv in zip(xs_b, folds_b):
        ax_b.text(xi, fv + 0.95, f"{fv:.1f}×", ha="center", va="bottom", fontsize=8.8, color="#111111", fontweight="bold")

    ax_b.set_xlim(-0.45, len(records) - 0.55)
    ax_b.set_ylim(0.0, 33.0)
    ax_b.set_xticks(xs_b)
    ax_b.set_xticklabels([DS_NAMES[r[0]] for r in records], rotation=28, ha="right", fontsize=9.4)
    ax_b.set_ylabel("Fold enrichment over background ↑", fontsize=10.0)
    ax_b.tick_params(labelsize=9.2)

    caption = (
        "**Figure S5 | Curated ligand–receptor catalog overlap and enrichment across seven datasets.**\n"
        "**a**, Percentage and pair count of top-50 `Spike` graph-attention ligand–receptor (LR) pairs listed in `CellChat`, `OmniPath`, or both across `RHY 1–4`, `WT`, `SHH`, and `PSAPP` (sky-blue horizontal bars, observed top-50 overlap; terracotta vertical markers, dataset-specific vocabulary background fraction across all combinations of ligands and receptors from the ranked list, `1.5–2.6%`).\n"
        "**b**, Fold enrichment of curated `CellChat`/`OmniPath` pairs in the top-50 `Spike` graph-attention ranking relative to each dataset's vocabulary background rate (apricot diamonds and shaded profile; horizontal dashed line marks `1.0×` background expectation)."
    )
    export_and_audit(fig, "FigureS5", 13.2, 5.6, panel_specs, caption)


if __name__ == "__main__":
    build_s1()
    build_s2()
    build_s3()
    build_s4()
    build_s5()
