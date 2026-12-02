#!/usr/bin/env python3
"""Shared Nature-style palette, rcParams, frame helpers, and 4-format + audit exporter
for previewing redesigned Figures 1-5 without modifying existing manuscript files."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_spike")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


DRUG_ROOT = Path(os.environ.get("SPIKE_DATA_ROOT", "./data")).expanduser().resolve()
DRUG_OUT = DRUG_ROOT / "outputs"
SPIKE_ROOT = Path(os.environ.get("SPIKE_MANUSCRIPT_ROOT", "./manuscript")).expanduser().resolve()
ORIG_FIG_DIR = SPIKE_ROOT / "Figures"
PREVIEW_DIR = SPIKE_ROOT / "Figures_preview_v3_20261201"
SKILL_CLI = Path(os.environ.get("NATURE_FIGURE_STYLE_CLI", "figure_style_cli.py"))
SCRATCH_DIR = Path(os.environ.get("SPIKE_WORK_DIR", "./work"))

# Unified two-layer Nature pastel fill + dark hue-matched edge palette across Figures 1-6
METHOD_FILL = {
    "Spike": "#B5D1E6",
    "Full": "#B5D1E6",
    "Full model": "#B5D1E6",
    "State": "#CCE8C6",
    "scGen": "#DBC9E0",
    "Graph-free": "#DBC9E0",
    "Graph-Free": "#DBC9E0",
    "Graph-free model": "#DBC9E0",
    "scGPT": "#FFD7A0",
    "Input-skip": "#FFD7A0",
    "No-Graph": "#FFD7A0",
    "Distance": "#FFD7A0",
    "Observed treated": "#FFD7A0",
    "Treated": "#FFD7A0",
    "CellOT": "#FFDB63",
    "Mean-shift": "#A8CBBC",
    "Mean-shift baseline": "#A8CBBC",
    "Uniform": "#A8CBBC",
    "SpatialDM": "#A8CBBC",
    "COMMOT": "#FFD7A0",
    "stLearn": "#DBC9E0",
    "Identity": "#C7CBD0",
    "Identity baseline": "#C7CBD0",
    "Control": "#C7CBD0",
}

METHOD_EDGE = {
    "Spike": "#3570A4",
    "Full": "#3570A4",
    "Full model": "#3570A4",
    "State": "#3E8E41",
    "scGen": "#7E5290",
    "Graph-free": "#7E5290",
    "Graph-Free": "#7E5290",
    "Graph-free model": "#7E5290",
    "scGPT": "#CC7A22",
    "Input-skip": "#CC7A22",
    "No-Graph": "#CC7A22",
    "Distance": "#CC7A22",
    "Observed treated": "#CC7A22",
    "Treated": "#1D3557",
    "CellOT": "#B8860B",
    "Mean-shift": "#3F7F66",
    "Mean-shift baseline": "#3F7F66",
    "Uniform": "#3F7F66",
    "SpatialDM": "#3F7F66",
    "COMMOT": "#CC7A22",
    "stLearn": "#7E5290",
    "Identity": "#666D75",
    "Identity baseline": "#666D75",
    "Control": "#666D75",
}

# Unified 6 brain cell-type palette shared between Figure 3d and Figure 4a
CELLTYPE_FILL = {
    "Neuron": "#B8DCB2",
    "Astrocyte": "#F2B8A2",
    "Oligodendrocyte": "#DBC9E0",
    "Cajal-Retzius": "#B5D1E6",
    "Cajal–Retzius": "#B5D1E6",
    "Cajal-Retzius Cell": "#B5D1E6",
    "Hypothalamic ependymal": "#FFD7A0",
    "Hypothalamic Ependymal": "#FFD7A0",
    "Hypothalamic Ependymal Cell": "#FFD7A0",
    "Schwann cell": "#FFDB63",
    "Schwann Cell": "#FFDB63",
    "Pericyte": "#C7CBD0",
    "Microglia": "#A8CBBC",
    "Microglial Cell": "#A8CBBC",
    "Endothelial": "#E4D5C7",
}

CELLTYPE_EDGE = {
    "Neuron": "#43853B",
    "Astrocyte": "#B84A39",
    "Oligodendrocyte": "#7E5290",
    "Cajal-Retzius": "#3570A4",
    "Cajal–Retzius": "#3570A4",
    "Cajal-Retzius Cell": "#3570A4",
    "Hypothalamic ependymal": "#CC7A22",
    "Hypothalamic Ependymal": "#CC7A22",
    "Hypothalamic Ependymal Cell": "#CC7A22",
    "Schwann cell": "#B8860B",
    "Schwann Cell": "#B8860B",
    "Pericyte": "#666D75",
    "Microglia": "#3F7F66",
    "Microglial Cell": "#3F7F66",
    "Endothelial": "#7D6B5D",
}

SIGNED_POS_FILL = "#F2B8A2"
SIGNED_POS_EDGE = "#A93529"
SIGNED_NEG_FILL = "#B5D1E6"
SIGNED_NEG_EDGE = "#2B6296"

CMAP_DIV = LinearSegmentedColormap.from_list(
    "nature_div", ["#2B6296", "#7FB0D6", "#F6F7F8", "#E39576", "#A93529"]
)
CMAP_SEQ_BLUE = LinearSegmentedColormap.from_list(
    "nature_seq_blue", ["#EEF6FA", "#B5D1E6", "#5F97B4", "#296E8D", "#153E5C"]
)
CMAP_SEQ_PLUM = LinearSegmentedColormap.from_list(
    "nature_seq_plum", ["#F6F1F8", "#DBC9E0", "#B486C2", "#844898", "#4A1C60"]
)

DATASET_ORDER = ["brain_sleep1", "brain_sleep2", "brain_sleep3", "brain_sleep4", "WT", "SHH", "PSAPP"]
DATASET_LABELS = {
    "brain_sleep1": "RHY 1",
    "brain_sleep2": "RHY 2",
    "brain_sleep3": "RHY 3",
    "brain_sleep4": "RHY 4",
    "WT": "WT",
    "SHH": "SHH",
    "PSAPP": "PSAPP",
}


def configure_nature_rc() -> None:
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
        "mathtext.default": "regular",
    })


def style_box(ax: plt.Axes, grid_axis: str | None = "both", full_frame: bool = False) -> None:
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(full_frame or side in ("bottom", "left"))
        ax.spines[side].set_color("#444444")
        ax.spines[side].set_linewidth(0.68)
    if grid_axis is not None:
        ax.grid(True, axis=grid_axis, color="#F0F2F5", linewidth=0.50, linestyle="-", zorder=0)
        ax.set_axisbelow(True)
    else:
        ax.grid(False)


def add_spatial_zoom_inset(
    fig: plt.Figure,
    ax_parent: plt.Axes,
    xs: "object",
    ys: "object",
    vals_or_colors: "object",
    roi_bounds: tuple[float, float, float, float],
    inset_frac: tuple[float, float, float, float] = (0.61, 0.03, 0.36, 0.36),
    cmap: "object" = None,
    vmin: float | None = None,
    vmax: float | None = None,
    s_zoom: float = 16.0,
    invert_y: bool = True,
) -> plt.Axes:
    """Draw a Figure 6e/f-style black ROI box on ax_parent + magnified corner inset."""
    import matplotlib.patches as mpatches
    import numpy as np

    x_arr = np.asarray(xs, dtype=float)
    y_arr = np.asarray(ys, dtype=float)
    zx0, zx1, zy0, zy1 = roi_bounds

    ax_parent.add_patch(
        mpatches.Rectangle(
            (zx0, zy0),
            zx1 - zx0,
            zy1 - zy0,
            fill=False,
            edgecolor="#111111",
            linewidth=0.95,
            zorder=7,
        )
    )

    pbox = ax_parent.get_position()
    ix = pbox.x0 + inset_frac[0] * pbox.width
    iy = pbox.y0 + inset_frac[1] * pbox.height
    iw = inset_frac[2] * pbox.width
    ih = inset_frac[3] * pbox.height
    ax_ins = fig.add_axes([ix, iy, iw, ih])
    ax_ins.set_facecolor("#FFFFFF")
    for sp in ax_ins.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.95)
        sp.set_color("#111111")

    zmask = (x_arr >= zx0) & (x_arr <= zx1) & (y_arr >= zy0) & (y_arr <= zy1)
    if np.any(zmask):
        c_sub = np.asarray(vals_or_colors)[zmask]
        if cmap is not None:
            ax_ins.scatter(
                x_arr[zmask],
                y_arr[zmask],
                c=c_sub,
                s=s_zoom,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                edgecolors="#222222",
                linewidths=0.25,
                zorder=4,
            )
        else:
            ax_ins.scatter(
                x_arr[zmask],
                y_arr[zmask],
                c=c_sub,
                s=s_zoom,
                edgecolors="#222222",
                linewidths=0.25,
                zorder=4,
            )
    ax_ins.set_xlim(zx0, zx1)
    if invert_y:
        ax_ins.set_ylim(zy1, zy0)
    else:
        ax_ins.set_ylim(zy0, zy1)
    ax_ins.set_xticks([])
    ax_ins.set_yticks([])
    return ax_ins


def draw_bezier_curve(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str,
    lw: float = 1.4,
    alpha: float = 0.78,
    zorder: int = 3,
) -> None:
    """Draw a smooth horizontal cubic Bezier flow link (Sankey/alluvial style)."""
    import matplotlib.patches as mpatches
    from matplotlib.path import Path as MplPath

    xm = 0.5 * (x1 + x2)
    verts = [(x1, y1), (xm, y1), (xm, y2), (x2, y2)]
    codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]
    patch = mpatches.PathPatch(
        MplPath(verts, codes),
        facecolor="none",
        edgecolor=color,
        linewidth=lw,
        alpha=alpha,
        capstyle="round",
        zorder=zorder,
    )
    ax.add_patch(patch)


def export_and_audit_figure(
    fig: plt.Figure,
    fig_w: float,
    fig_h: float,
    stem_name: str,
    diagram_id: str,
    diagram_title: str,
    label_specs: list[tuple[str, float, float]],
    caption_markdown: str,
    label_fontsize: float = 20.0,
) -> Path:
    """Dual-pass export (.drawio via compose-drawio, then .pdf/.svg/.png with bare a-z labels)
    plus standalone English caption and mandatory audit-figure verification."""
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

    stem_path = PREVIEW_DIR / stem_name
    tmp_nolabel_svg = SCRATCH_DIR / f"{stem_name}_nolabels.svg"
    panels_json_path = SCRATCH_DIR / f"{stem_name}_panels.json"
    caption_path = PREVIEW_DIR / f"{stem_name}_caption.md"
    audit_json_path = PREVIEW_DIR / f"{stem_name}_audit.json"

    # Pass 1: Save label-free vector SVG and compose editable .drawio via installed skill CLI
    fig.savefig(tmp_nolabel_svg, format="svg")
    panels_payload = [
        {"label": ltr, "x_norm": fx, "y_norm": fy}
        for ltr, fx, fy in label_specs
    ]
    panels_json_path.write_text(json.dumps(panels_payload, indent=2) + "\n", encoding="utf-8")

    subprocess.run(
        [
            sys.executable,
            str(SKILL_CLI),
            "compose-drawio",
            "--base-svg",
            str(tmp_nolabel_svg),
            "--width-in",
            str(fig_w),
            "--height-in",
            str(fig_h),
            "--panels-json",
            str(panels_json_path),
            "--diagram-id",
            diagram_id,
            "--diagram-name",
            diagram_title,
            "--output",
            str(stem_path.with_suffix(".drawio")),
        ],
        check=True,
    )

    # Pass 2: Add bare bold lowercase Arial panel letters and export PDF, SVG, and 350 DPI PNG
    for ltr, fx, fy in label_specs:
        fig.text(fx, fy, ltr, fontsize=label_fontsize, fontweight="bold", ha="left", va="top", color="#000000")

    fig.savefig(stem_path.with_suffix(".pdf"))
    fig.savefig(stem_path.with_suffix(".svg"))
    fig.savefig(stem_path.with_suffix(".png"), dpi=350)
    plt.close(fig)

    if tmp_nolabel_svg.exists():
        tmp_nolabel_svg.unlink()

    caption_path.write_text(caption_markdown.strip() + "\n", encoding="utf-8")

    # Run installed skill CLI audit-figure to guarantee zero glyph/badge/DPI/caption issues
    subprocess.run(
        [
            sys.executable,
            str(SKILL_CLI),
            "audit-figure",
            "--stem",
            str(stem_path),
            "--caption",
            str(caption_path),
            "--min-dpi",
            "350",
            "--width-in",
            str(fig_w),
            "--output",
            str(audit_json_path),
        ],
        check=True,
    )
    return audit_json_path
