from __future__ import annotations

from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nature_supp_common import (
    CMAP_DIVERGING,
    CMAP_PASTEL_BLUE,
    CMAP_PASTEL_PLUM,
    CMAP_SEQ_PLUM,
    DATASETS,
    DP,
    DS_NAMES,
    EDGE,
    FILL,
    ST,
    configure_nature_rc,
    export_and_audit,
)


def _sub_cmap(cmap, lo: float = 0.12, hi: float = 0.96):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("sub", cmap(np.linspace(lo, hi, 128)))


S15_S16_PANELS = [
    ("a", "SHH", "A_SHH.svg"),
    ("b", "brain_sleep4", "B_RHY4.svg"),
    ("c", "WT", "C_WT.svg"),
    ("d", "brain_sleep1", "D_RHY1.svg"),
    ("e", "brain_sleep2", "E_RHY2.svg"),
    ("f", "brain_sleep3", "F_RHY3.svg"),
    ("g", "PSAPP", "G_PSAPP.svg"),
]


def _load_rt_bubble_map(ds: str) -> dict[tuple[str, str], float]:
    if ds in ("WT", "PSAPP"):
        p = DP / f"outputs/manuscript_downstream_update_20261113/networks/{ds}_Spike_rt_bubble.csv"
    else:
        p = DP / f"DrugPerturb_S17_S18_current_Spike_networks_20261001/tables/NoteS7_{ds}_rt_bubble.csv"
    df = pd.read_csv(p)
    return {(str(r["receptor"]).upper(), str(r["tf"]).upper()): float(r["mean"]) for _, r in df.iterrows()}


def _parse_s15_svg(svg_path: Path):
    root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
    receptors = []
    tfs = []
    rects = []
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

    xs_unique = sorted({round(r[0], 2) for r in rects})
    ys_unique = sorted({round(r[1], 2) for r in rects})
    assert len(xs_unique) == len(tf_names) and len(ys_unique) == len(rec_names)
    shown = np.zeros((len(rec_names), len(tf_names)), dtype=bool)
    for rx, ry, fill in rects:
        ci = xs_unique.index(round(rx, 2))
        ri = ys_unique.index(round(ry, 2))
        shown[ri, ci] = fill != "#ffffff"
    return rec_names, tf_names, shown


def build_s15() -> None:
    configure_nature_rc()
    fig = plt.figure(figsize=(15.4, 11.8))
    panel_specs = []

    col_x = [0.072, 0.398, 0.724]
    row_y = [0.682, 0.356, 0.036]
    ax_w, ax_h = 0.232, 0.210
    s15_dir = DP / "outputs/supplement_consolidation_20261118/drawio_figures/assets/Supplement/FigureS15"

    for idx, (ltr, ds, fname) in enumerate(S15_S16_PANELS):
        r_i, c_i = divmod(idx, 3)
        left, bottom = col_x[c_i], row_y[r_i]
        ax = fig.add_axes([left, bottom, ax_w, ax_h])
        panel_specs.append((ltr, left - 0.048, bottom + ax_h + 0.096))

        rec_names, tf_names, shown = _parse_s15_svg(s15_dir / fname)
        bmap = _load_rt_bubble_map(ds)
        n_r, n_t = len(rec_names), len(tf_names)

        for i, rec in enumerate(rec_names):
            yc = n_r - 1 - i
            for j, tf in enumerate(tf_names):
                if shown[i, j]:
                    val = bmap.get((rec.upper(), tf.upper()), 0.0)
                    q = np.clip(val / 0.55, 0.0, 1.0)
                    fc = CMAP_SEQ_PLUM(0.10 + 0.88 * q)
                    ec = "#FFFFFF"
                else:
                    fc = "#FAFBFD"
                    ec = "#EEF2F6"
                ax.add_patch(
                    mpatches.Rectangle((j - 0.48, yc - 0.48), 0.96, 0.96, facecolor=fc, edgecolor=ec, linewidth=0.75)
                )

        # Crisp L-axis lines on left and top (borderless right/bottom)
        ax.plot([-0.50, n_t - 0.50], [n_r - 0.50, n_r - 0.50], color="#444444", linewidth=0.75, clip_on=False)
        ax.plot([-0.50, -0.50], [-0.50, n_r - 0.50], color="#444444", linewidth=0.75, clip_on=False)

        # Receptor terracotta dots & TF steel-blue dots at uniform physical offset from spine
        x_dot = -0.50 - 0.024 * n_t
        y_dot = n_r - 0.50 + 0.028 * n_r
        for i in range(n_r):
            ax.scatter(x_dot, n_r - 1 - i, s=16, color="#B84A39", clip_on=False, zorder=5)
        for j in range(n_t):
            ax.scatter(j, y_dot, s=16, color=EDGE["Spike"], clip_on=False, zorder=5)

        ax.set_xlim(-0.50, n_t - 0.50)
        ax.set_ylim(-0.50, n_r - 0.50)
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
        ax.text(
            0.50,
            1.38,
            DS_NAMES[ds],
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=10.6,
            fontweight="bold",
            color="#111111",
        )
        ax.text(
            0.50,
            1.27,
            "Transcription factors",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=8.8,
            color=EDGE["Spike"],
        )

    # Shared borderless legend + colorbar in bottom-right space (row 2, cols 1-2)
    cax = fig.add_axes([0.455, 0.165, 0.240, 0.014])
    sm = plt.cm.ScalarMappable(cmap=_sub_cmap(CMAP_SEQ_PLUM, 0.10, 0.98), norm=plt.Normalize(vmin=0.0, vmax=0.55))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.55])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8.6, width=0.6, length=2.2)
    cb.set_label("Mean inferred receptor–TF support", fontsize=9.6, labelpad=4)

    leg_ax = fig.add_axes([0.445, 0.055, 0.360, 0.075])
    leg_ax.axis("off")
    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="none", color="#B84A39", markersize=6.5, label="Receptor"),
        plt.Line2D([0], [0], marker="o", linestyle="none", color=EDGE["Spike"], markersize=6.5, label="Transcription factor"),
        mpatches.Patch(facecolor="#FAFBFD", edgecolor="#DCE1E7", linewidth=0.8, label="Outside top-20 displayed set"),
    ]
    leg_ax.legend(handles=handles, loc="center left", ncol=2, frameon=False, fontsize=9.2, columnspacing=1.4)

    caption = (
        "**Figure S15 | Inferred receptor–transcription factor support matrices across seven datasets.**\n"
        "**a–g**, Mean three-seed inferred receptor-conditioned transcription-factor (TF) support across 20 prioritized receptor–TF pairs on a shared `0–0.55` scale in **a**, `SHH`; **b**, `RHY 4`; **c**, `WT`; **d**, `RHY 1`; **e**, `RHY 2`; **f**, `RHY 3`; and **g**, `PSAPP` (terracotta dots, receptors; steel-blue dots, TFs and associated transcriptional regulators; faint pale cells denote pairs outside the 20-pair display subset within each panel)."
    )
    export_and_audit(fig, "FigureS15", 15.4, 11.8, panel_specs, caption)


def _hex_to_rdbu_scalar(hex_str: str) -> float:
    """Invert original RdBu_r node color (#053061..#f7f7f7..#67001f) to exact [0, 1] node support."""
    hx = hex_str.lstrip("#")
    rgb = np.array([int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)], dtype=float) / 255.0
    grid_t = np.linspace(0.0, 1.0, 512)
    lut = plt.get_cmap("RdBu_r")(grid_t)[:, :3]
    idx = int(np.argmin(np.sum((lut - rgb[None, :]) ** 2, axis=1)))
    return float(grid_t[idx])


def _parse_s16_svg(svg_path: Path):
    root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
    nodes = {0: [], 1: [], 2: []}  # (y_center, height, support_01, label)
    rects_by_col = {0: [], 1: [], 2: []}
    texts_by_col = {0: [], 1: [], 2: []}
    arrows = []  # (x1, y1, x2, y2, is_strong)

    for el in root:
        tag = el.tag.split("}")[-1]
        if tag == "rect":
            rx = round(float(el.attrib["x"]))
            if rx in (170, 410, 775):
                col = {170: 0, 410: 1, 775: 2}[rx]
                ry = float(el.attrib["y"])
                rh = float(el.attrib["height"])
                sup = _hex_to_rdbu_scalar(el.attrib.get("fill", "#f7f7f7"))
                rects_by_col[col].append((ry, rh, sup))
        elif tag == "text":
            txt = (el.text or "").strip()
            tx = round(float(el.attrib["x"]))
            ty = float(el.attrib["y"])
            if tx == 161:
                texts_by_col[0].append((ty, txt))
            elif tx == 455:
                texts_by_col[1].append((ty, txt))
            elif tx == 820:
                texts_by_col[2].append((ty, txt))
        elif tag == "path":
            d_str = el.attrib.get("d", "")
            m = re.match(r"M\s*([0-9.]+)\s+([0-9.]+)\s+L\s*([0-9.]+)\s+([0-9.]+)", d_str)
            if m:
                x1, y1, x2, y2 = map(float, m.groups())
                is_strong = el.attrib.get("stroke", "").lower() == "#a800df"
                arrows.append((x1, y1, x2, y2, is_strong))

    for col in (0, 1, 2):
        rects_by_col[col].sort(key=lambda t: t[0])
        texts_by_col[col].sort(key=lambda t: t[0])
        assert len(rects_by_col[col]) == len(texts_by_col[col])
        for (ry, rh, sup), (_, lbl) in zip(rects_by_col[col], texts_by_col[col]):
            nodes[col].append((ry, rh, sup, lbl))
    return nodes, arrows


def build_s16() -> None:
    configure_nature_rc()
    fig = plt.figure(figsize=(16.0, 11.4))
    panel_specs = []

    col_x = [0.025, 0.355, 0.685]
    row_y = [0.680, 0.355, 0.030]
    ax_w, ax_h = 0.295, 0.265
    s16_dir = DP / "outputs/supplement_consolidation_20261118/drawio_figures/assets/Supplement/FigureS16"

    for idx, (ltr, ds, fname) in enumerate(S15_S16_PANELS):
        r_i, c_i = divmod(idx, 3)
        left, bottom = col_x[c_i], row_y[r_i]
        ax = fig.add_axes([left, bottom, ax_w, ax_h])
        panel_specs.append((ltr, left + 0.002, bottom + ax_h + 0.035))

        nodes, arrows = _parse_s16_svg(s16_dir / fname)

        # Dataset label centered cleanly above each cascade
        ax.text(500.0, 38.0, DS_NAMES[ds], ha="center", va="center", fontsize=10.6, fontweight="bold", color="#111111")
        for hx, h_lbl in [(188.0, "Receptors"), (428.0, "Transcription Factors"), (793.0, "Targets")]:
            ax.text(hx, 84.0, h_lbl, ha="center", va="center", fontsize=8.7, fontweight="bold", color="#334155")

        # Draw secondary arrows first, then strongest outgoing links on top (matching Figure 4e!)
        for is_pass_strong in (False, True):
            for x1, y1, x2, y2, is_strong in arrows:
                if is_strong != is_pass_strong:
                    continue
                col_arr = "#7E5290" if is_strong else "#94A3B8"
                lw_arr = 1.65 if is_strong else 0.90
                z_arr = 4 if is_strong else 2
                ax.annotate(
                    "",
                    xy=(x2, y2),
                    xytext=(x1, y1),
                    arrowprops=dict(
                        arrowstyle="-|>,head_length=0.42,head_width=0.24",
                        color=col_arr,
                        lw=lw_arr,
                        shrinkA=0,
                        shrinkB=0,
                    ),
                    zorder=z_arr,
                )

        # Draw node-support strips in harmonized CMAP_DIVERGING + crisp gene labels
        col_x_svg = {0: 170.0, 1: 410.0, 2: 775.0}
        for c_k in (0, 1, 2):
            bx = col_x_svg[c_k]
            for ry, rh, sup, lbl in nodes[c_k]:
                fc = CMAP_DIVERGING(np.clip(sup, 0.0, 1.0))
                ax.add_patch(
                    mpatches.Rectangle((bx, ry), 34.0, rh, facecolor=fc, edgecolor="#FFFFFF", linewidth=0.75, zorder=5)
                )
                yc = ry + rh * 0.5
                if c_k == 0:
                    ax.text(bx - 10.0, yc, lbl, ha="right", va="center", fontsize=8.6, color="#111111")
                else:
                    ax.text(bx + 44.0, yc, lbl, ha="left", va="center", fontsize=8.6, color="#111111")
            # Thin outer border on vertical node-support bar only so pale white=0.5 nodes remain legible
            if nodes[c_k]:
                y_top = nodes[c_k][0][0]
                y_bot = nodes[c_k][-1][0] + nodes[c_k][-1][1]
                ax.add_patch(
                    mpatches.Rectangle((bx, y_top), 34.0, y_bot - y_top, fill=False, edgecolor="#CBD5E1", linewidth=0.60, zorder=6)
                )

        ax.set_xlim(15.0, 965.0)
        ax.set_ylim(565.0, 20.0)
        ax.axis("off")

    # Shared borderless node-support colorbar + arrow legend in bottom-right space
    cax = fig.add_axes([0.415, 0.195, 0.220, 0.014])
    sm = plt.cm.ScalarMappable(cmap=CMAP_DIVERGING, norm=plt.Normalize(vmin=0.0, vmax=1.0))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[0.0, 0.5, 1.0])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8.6, width=0.6, length=2.2)
    cb.set_label("Node support (within dataset and column)", fontsize=9.3, labelpad=4)

    leg_ax = fig.add_axes([0.405, 0.065, 0.420, 0.090])
    leg_ax.axis("off")
    handles = [
        plt.Line2D([0], [0], color="#7E5290", lw=1.8, label="Strongest outgoing link (among multiple targets)"),
        plt.Line2D([0], [0], color="#94A3B8", lw=1.0, label="Other retained receptor–TF / TF–target links"),
    ]
    leg_ax.legend(handles=handles, loc="center left", ncol=1, frameon=False, fontsize=9.2, labelspacing=0.65)

    caption = (
        "**Figure S16 | Selected receptor–transcription factor–target cascades across seven datasets.**\n"
        "**a–g**, Inferred three-layer signaling cascades connecting up to five receptors, three transcription factors (TFs), and six downstream target genes in **a**, `SHH`; **b**, `RHY 4`; **c**, `WT`; **d**, `RHY 1`; **e**, `RHY 2`; **f**, `RHY 3`; and **g**, `PSAPP`. Vertical node color strips indicate relative node support (defined as the larger of summed incoming and outgoing displayed weights, scaled from `0` to `1` within each column and dataset on a blue-to-terracotta diverging scale); plum arrows mark the highest-weight outgoing link when a node connects to multiple displayed downstream nodes, and slate-gray arrows denote all other retained links."
    )
    export_and_audit(fig, "FigureS16", 16.0, 11.4, panel_specs, caption)


def build_s17() -> None:
    configure_nature_rc()
    df = pd.read_csv(ST / "SupplementaryTables/FigureS17_dataset_means.csv")
    df["setting"] = df["percentile"].astype(str) + "/" + df["k"].astype(str)
    df["edges_k"] = df["edges"].astype(float) / 1000.0
    lookup = {(r["dataset"], r["setting"]): r for _, r in df.iterrows()}

    settings = ["90/20", "95/20", "98/20", "99/20", "98/10", "98/30"]
    default_idx = 2  # 98/20

    panels = [
        ("a", "edges_k", "Training LR edges (x10$^3$)", ".1f"),
        ("b", "isolated_spots_percent", "Zero-in-degree source spots (%)", ".1f"),
        ("c", "expression_r", "Expression Pearson r ↑", ".4f"),
        ("d", "direction_auc", "Response-direction AUC ↑", ".4f"),
        ("e", "expression_rmse", "Expression RMSE ↓", ".4f"),
        ("f", "neighborhood_rmse", "Neighborhood-contrast RMSE ↓", ".4f"),
    ]

    fig = plt.figure(figsize=(14.8, 12.2))
    panel_specs = []
    col_x = [0.068, 0.552]
    row_y = [0.690, 0.380, 0.070]
    ax_w, ax_h = 0.405, 0.235

    for idx, (ltr, col_key, title, fmt) in enumerate(panels):
        r_i, c_i = divmod(idx, 2)
        left, bottom = col_x[c_i], row_y[r_i]
        ax = fig.add_axes([left, bottom, ax_w, ax_h])
        panel_specs.append((ltr, left - 0.045, bottom + ax_h + 0.055))

        mat = np.zeros((8, len(settings)), dtype=float)
        for i, ds in enumerate(DATASETS):
            for j, st in enumerate(settings):
                mat[i, j] = float(lookup[(ds, st)][col_key])
        mat[7, :] = mat[:7, :].mean(axis=0)

        # Row-centered delta relative to 98/20 default, scaled per panel
        diffs = mat - mat[:, [default_idx]]
        max_abs = max(float(np.max(np.abs(diffs[:7, :]))), 1e-9)

        for i in range(8):
            yc = 7 - i - (0.24 if i == 7 else 0.0)
            for j, st in enumerate(settings):
                val = mat[i, j]
                d_val = diffs[i, j]
                if j == default_idx:
                    fc = "#F6F8FA"
                else:
                    # Map [-max_abs, +max_abs] gently onto soft pastel sky-blue <-> apricot/coral
                    u = np.clip(d_val / max_abs, -1.0, 1.0)
                    fc = CMAP_DIVERGING(0.50 + 0.34 * u)
                ax.add_patch(
                    mpatches.Rectangle((j - 0.48, yc - 0.46), 0.96, 0.92, facecolor=fc, edgecolor="#FFFFFF", linewidth=0.9)
                )
                ax.text(
                    j,
                    yc,
                    format(val, fmt),
                    ha="center",
                    va="center",
                    fontsize=8.8,
                    fontweight="bold" if (i == 7 or j == default_idx) else "normal",
                    color="#111111",
                )

        ax.plot([-0.48, 5.48], [0.38, 0.38], color="#94A3B8", linewidth=0.75, clip_on=False)
        ax.set_xlim(-0.50, 5.50)
        ax.set_ylim(-0.74, 7.50)
        for s in ax.spines.values():
            s.set_visible(False)

        ax.set_yticks([7 - i - (0.24 if i == 7 else 0.0) for i in range(8)])
        ax.set_yticklabels([DS_NAMES[d] for d in DATASETS] + ["Mean"], fontsize=9.0)
        for tl in ax.get_yticklabels():
            if tl.get_text() == "Mean":
                tl.set_fontweight("bold")
        ax.xaxis.tick_top()
        ax.set_xticks(range(len(settings)))
        ax.set_xticklabels(settings, fontsize=9.0)
        for tl in ax.get_xticklabels():
            if tl.get_text() == "98/20":
                tl.set_fontweight("bold")
                tl.set_color(EDGE["Spike"])
        ax.tick_params(length=0, pad=3)
        ax.set_title(title, fontsize=10.2, fontweight="bold", pad=18)

    # Bottom borderless legend
    leg_handles = [
        mpatches.Patch(facecolor=CMAP_DIVERGING(0.20), edgecolor="none", label="Below row default (98/20)"),
        mpatches.Patch(facecolor="#F6F8FA", edgecolor="#CBD5E1", linewidth=0.7, label="Default setting (98/20)"),
        mpatches.Patch(facecolor=CMAP_DIVERGING(0.80), edgecolor="none", label="Above row default (98/20)"),
    ]
    fig.legend(
        handles=leg_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.010),
        ncol=3,
        frameon=False,
        fontsize=9.6,
        columnspacing=2.0,
    )

    caption = (
        "**Figure S17 | Sensitivity to input-graph ligand–receptor percentile threshold and spatial neighbor count across seven datasets.**\n"
        "**a–f**, Graph topology statistics and held-out three-seed test performance across six `percentile/k` settings varying the within-spot ligand–receptor (LR) expression percentile (`90`, `95`, `98`, or `99` at $k = 20$) and spatial neighbor count ($k = 10$, `20`, or `30` at the `98th` percentile) one factor at a time: **a**, directed LR edges in the training graph (`x10`$^3$); **b**, percentage of training source spots with zero incoming LR edges prior to self-loops; **c**, population-mean expression Pearson correlation ($r$); **d**, response-direction AUC; **e**, population-mean expression RMSE; and **f**, neighborhood-contrast RMSE. Bold `98/20` column marks the default setting; blue and coral pastel tints indicate values below and above each dataset's `98/20` default, and the bold `Mean` row weights all seven datasets equally."
    )
    export_and_audit(fig, "FigureS17", 14.8, 12.2, panel_specs, caption)


def build_s18() -> None:
    configure_nature_rc()
    df = pd.read_csv(DP / "outputs/key_exp2c_state_unbottlenecked_20261130/combined_7dataset_summary.csv")
    lookup = {(r["dataset"], r["method"]): r for _, r in df.iterrows()}

    methods_raw = [
        ("Spike", "Spike"),
        ("State-Latent8 (Published)", "State\n(8-dim)"),
        ("State-Unbottlenecked-256", "State\n(256-dim)"),
        ("State-Native-2058", "State\n(2,058-dim)"),
        ("State-SetTx-Energy", "State\n(SetTx)"),
        ("Identity", "Identity"),
        ("Mean-shift", "Mean-shift"),
    ]
    panels = [
        ("a", "moran_r", "Spatial Moran-profile r ↑", ".2f", CMAP_PASTEL_BLUE),
        ("b", "tf_w1", "TF-support W1 distance ↓", ".3f", CMAP_PASTEL_PLUM),
        ("c", "tf_cosine", "Population TF-support cosine ↑", ".3f", CMAP_PASTEL_BLUE),
        ("d", "response_auc", "Response-direction AUC ↑", ".2f", CMAP_PASTEL_BLUE),
        ("e", "response_r", "Response Pearson r ↑", ".2f", CMAP_PASTEL_BLUE),
        ("f", "standardized_response_rmse", "Standardized response RMSE ↓", ".3f", CMAP_PASTEL_PLUM),
    ]

    fig = plt.figure(figsize=(16.0, 10.4))
    panel_specs = []
    col_x = [0.055, 0.378, 0.701]
    row_y = [0.550, 0.085]
    ax_w, ax_h = 0.252, 0.380

    x_pos = [0.0, 1.0, 2.0, 3.0, 4.0, 5.28, 6.28]
    cell_w = 0.96

    for idx, (ltr, col_key, title, fmt, cmap) in enumerate(panels):
        r_i, c_i = divmod(idx, 3)
        left, bottom = col_x[c_i], row_y[r_i]
        ax = fig.add_axes([left, bottom, ax_w, ax_h])
        panel_specs.append((ltr, left - 0.038, bottom + ax_h + 0.048))

        mat = np.full((8, len(methods_raw)), np.nan)
        for i, ds in enumerate(DATASETS):
            for j, (m_key, _) in enumerate(methods_raw):
                val = lookup[(ds, m_key)][col_key]
                if pd.notna(val) and str(val) != "NA":
                    mat[i, j] = float(val)
        for j in range(len(methods_raw)):
            col_v = mat[:7, j]
            if not np.all(np.isnan(col_v)):
                mat[7, j] = float(np.nanmean(col_v))

        finite = mat[np.isfinite(mat)]
        vmin, vmax = float(finite.min()), float(finite.max())
        span = max(vmax - vmin, 1e-9)

        for i in range(8):
            yc = 7 - i - (0.22 if i == 7 else 0.0)
            for j in range(len(methods_raw)):
                xc = x_pos[j]
                val = mat[i, j]
                if np.isnan(val):
                    fc = "#ECEFF3"
                    txt = "NA"
                else:
                    q = (val - vmin) / span
                    fc = cmap(0.12 + 0.85 * q)
                    txt = format(val, fmt)
                ax.add_patch(
                    mpatches.Rectangle((xc - cell_w / 2, yc - 0.46), cell_w, 0.92, facecolor=fc, edgecolor="#FFFFFF", linewidth=0.8)
                )
                ax.text(
                    xc,
                    yc,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=8.2 if fmt == ".3f" else 8.6,
                    fontweight="bold" if (i == 7 or j == 0) else "normal",
                    color="#666D75" if np.isnan(val) else "#111111",
                )

        ax.plot([-0.48, 6.76], [0.39, 0.39], color="#94A3B8", linewidth=0.75, clip_on=False)
        ax.set_xlim(-0.52, 6.80)
        ax.set_ylim(-0.72, 7.50)
        for s in ax.spines.values():
            s.set_visible(False)

        ax.set_yticks([7 - i - (0.22 if i == 7 else 0.0) for i in range(8)])
        ax.set_yticklabels([DS_NAMES[d] for d in DATASETS] + ["Mean"], fontsize=9.1)
        for tl in ax.get_yticklabels():
            if tl.get_text() == "Mean":
                tl.set_fontweight("bold")
        ax.set_xticks(x_pos)
        ax.set_xticklabels([lbl for _, lbl in methods_raw], rotation=32, ha="right", fontsize=8.1)
        for tl in ax.get_xticklabels():
            if tl.get_text() == "Spike":
                tl.set_fontweight("bold")
                tl.set_color(EDGE["Spike"])
        ax.tick_params(axis="both", length=2.4, width=0.6)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=7)

        cax = fig.add_axes([left + ax_w + 0.006, bottom + 0.04, 0.008, ax_h - 0.08])
        sm = plt.cm.ScalarMappable(cmap=_sub_cmap(cmap), norm=plt.Normalize(vmin=vmin, vmax=vmax))
        cb = fig.colorbar(sm, cax=cax)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=7.8, width=0.6, length=2.2)

    caption = (
        "**Figure S18 | Comparison of Spike against unbottlenecked State prediction heads across seven datasets.**\n"
        "**a–f**, Evaluation of `Spike` alongside the published eight-dimensional `State` head (`State (8-dim)`), three unbottlenecked `State` heads trained on frozen 2,058-dimensional `se600m_epoch16` embeddings (`State (256-dim)` autoencoder head, `State (2,058-dim)` native-embedding shift decoder, and `State (SetTx)` bidirectional set-Transformer trained with multivariate energy distance), and deterministic `Identity` and `Mean-shift` baselines across `RHY 1–4`, `WT`, `SHH`, and `PSAPP`: **a**, SpatialDM bivariate Moran-profile Pearson correlation ($r$); **b**, receptor-conditioned transcription-factor (TF)-support Wasserstein-1 (`W1`) distance; **c**, population TF-support cosine similarity; **d**, response-direction AUC; **e**, gene-wise response Pearson correlation ($r$; `NA` denotes undefined correlation for `Identity`); and **f**, standardized population-response RMSE. Dataset rows report three-seed means (seeds 41–43) on identical held-out splits; bottom bold `Mean` rows report unweighted seven-dataset averages."
    )
    export_and_audit(fig, "FigureS18", 16.0, 10.4, panel_specs, caption)


if __name__ == "__main__":
    build_s15()
    build_s16()
    build_s17()
    build_s18()
