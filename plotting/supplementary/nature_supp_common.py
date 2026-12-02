from __future__ import annotations
import os

import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

DP = Path(os.environ.get("SPIKE_DATA_ROOT", "./data")).expanduser().resolve()
ST = Path(os.environ.get("SPIKE_MANUSCRIPT_ROOT", "./manuscript")).expanduser().resolve()
OUT_DIR = ST / "SupplementaryFigures_preview_nature_style_20261201"
SCRATCH_DIR = Path(os.environ.get("SPIKE_WORK_DIR", "./work"))
CLI_SCRIPT = Path(os.environ.get("NATURE_FIGURE_STYLE_CLI", "figure_style_cli.py"))

OUT_DIR.mkdir(parents=True, exist_ok=True)
SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = ["brain_sleep1", "brain_sleep2", "brain_sleep3", "brain_sleep4", "WT", "SHH", "PSAPP"]
DS_NAMES = {
    "brain_sleep1": "RHY 1",
    "brain_sleep2": "RHY 2",
    "brain_sleep3": "RHY 3",
    "brain_sleep4": "RHY 4",
    "WT": "WT",
    "SHH": "SHH",
    "PSAPP": "PSAPP",
}

# Exact harmonized two-layer pastel palette extracted from Figures 2-6
FILL = {
    "Spike": "#B5D1E6",
    "Full": "#B5D1E6",
    "Graph residual": "#B5D1E6",
    "Graph + contrast": "#B5D1E6",
    "State": "#CCE8C6",
    "State (8-dim)": "#CCE8C6",
    "State (256-dim)": "#B8DFD8",
    "State (2,058-dim)": "#D9ECC7",
    "State (SetTx)": "#A8CBBC",
    "scGen": "#DBC9E0",
    "Graph-free": "#DBC9E0",
    "Neither": "#DBC9E0",
    "scGPT": "#FFD7A0",
    "Expression only": "#FFD7A0",
    "Expression-only": "#FFD7A0",
    "No-graph": "#FFD7A0",
    "Contrast only": "#FFD7A0",
    "Observed treated": "#FFD7A0",
    "CellOT": "#FFDB63",
    "Graph only": "#F2B8A2",
    "Coral": "#F2B8A2",
    "Mean-shift": "#A8CBBC",
    "Global shift": "#A8CBBC",
    "Identity": "#C7CBD0",
    "Zero": "#C7CBD0",
    "Control": "#C7CBD0",
    "Source": "#D5DDE5",
    "Target": "#F2B8A2",
}

EDGE = {
    "Spike": "#3570A4",
    "Full": "#3570A4",
    "Graph residual": "#3570A4",
    "Graph + contrast": "#3570A4",
    "State": "#3E8E41",
    "State (8-dim)": "#3E8E41",
    "State (256-dim)": "#2E7D73",
    "State (2,058-dim)": "#558B2F",
    "State (SetTx)": "#3F7F66",
    "scGen": "#7E5290",
    "Graph-free": "#7E5290",
    "Neither": "#7E5290",
    "scGPT": "#CC7A22",
    "Expression only": "#CC7A22",
    "Expression-only": "#CC7A22",
    "No-graph": "#CC7A22",
    "Contrast only": "#CC7A22",
    "Observed treated": "#CC7A22",
    "CellOT": "#B8860B",
    "Graph only": "#B84A39",
    "Coral": "#B84A39",
    "Mean-shift": "#3F7F66",
    "Global shift": "#3F7F66",
    "Identity": "#666D75",
    "Zero": "#666D75",
    "Control": "#666D75",
    "Source": "#5A6B7C",
    "Target": "#B84A39",
}

HATCH = {
    "Identity": "///",
    "Zero": "///",
}

# Dataset curve palette (soft dark strokes + pastel fills)
DS_COLORS = {
    "brain_sleep1": ("#B5D1E6", "#3570A4"),
    "brain_sleep2": ("#FFD7A0", "#CC7A22"),
    "brain_sleep3": ("#A8CBBC", "#2E7D67"),
    "brain_sleep4": ("#F2B8A2", "#B84A39"),
    "WT": ("#DBC9E0", "#7E5290"),
    "SHH": ("#FFDB63", "#9E740A"),
    "PSAPP": ("#C2D4E8", "#2B4C7E"),
}

CMAP_DIVERGING = LinearSegmentedColormap.from_list(
    "nature_div", ["#2B6296", "#7FB0D6", "#F6F7F8", "#E39576", "#A93529"]
)
CMAP_SEQ_BLUE = LinearSegmentedColormap.from_list(
    "nature_seq_blue", ["#F4F9FC", "#D4E6F3", "#9BC4DF", "#5A94BC", "#2B6296"]
)
CMAP_SEQ_PLUM = LinearSegmentedColormap.from_list(
    "nature_seq_plum", ["#F9F5FB", "#E7D9EE", "#C7A6D6", "#9A6BB2", "#683582"]
)
CMAP_SEQ_TEAL = LinearSegmentedColormap.from_list(
    "nature_seq_teal", ["#F3F9F7", "#CFE7DF", "#96C7B7", "#589A86", "#2B6A58"]
)
CMAP_PASTEL_BLUE = LinearSegmentedColormap.from_list(
    "nature_pastel_blue", ["#F8FAFC", "#E5F0F8", "#C2DCEE", "#8FBAD9"]
)
CMAP_PASTEL_PLUM = LinearSegmentedColormap.from_list(
    "nature_pastel_plum", ["#FAF8FC", "#EFE5F4", "#DAC4E5", "#BA99CC"]
)
CMAP_PASTEL_TEAL = LinearSegmentedColormap.from_list(
    "nature_pastel_teal", ["#F7FBF9", "#E2F1EC", "#BDDDD2", "#8EC0B0"]
)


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
    })


def style_box(ax: plt.Axes, grid_axis: str | None = "both", full_frame: bool = False) -> None:
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(full_frame or side in ("bottom", "left"))
        ax.spines[side].set_color("#444444")
        ax.spines[side].set_linewidth(0.70)
    if grid_axis is not None:
        ax.grid(True, axis=grid_axis, color="#ECEFF3", linewidth=0.55, linestyle="-", zorder=0)
        ax.set_axisbelow(True)
    else:
        ax.grid(False)


def add_shared_method_legend(
    fig: plt.Figure,
    methods: list[str],
    display_map: dict[str, str] | None = None,
    y_anchor: float = 0.992,
    fontsize: float = 11.2,
    ncol: int | None = None,
    frameon: bool = False,
):
    handles = [
        mpatches.Patch(
            facecolor=FILL[m],
            edgecolor=EDGE[m],
            linewidth=1.05,
            hatch=HATCH.get(m),
            label=(display_map or {}).get(m, m),
        )
        for m in methods
    ]
    return fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.50, y_anchor),
        ncol=ncol or len(methods),
        frameon=frameon,
        facecolor="#FAFBFD",
        edgecolor="none",
        fontsize=fontsize,
        handlelength=1.55,
        handleheight=0.92,
        columnspacing=1.6,
        borderpad=0.35,
    )


def export_and_audit(
    fig: plt.Figure,
    stem_name: str,
    width_in: float,
    height_in: float,
    panel_specs: list[tuple[str, float, float]],
    caption_md: str,
) -> None:
    """Dual-pass 4-format export (.drawio, .pdf, .svg, .png) + standalone caption + CLI audit."""
    fig.set_size_inches(width_in, height_in)
    stem = OUT_DIR / stem_name
    nolabels_svg = SCRATCH_DIR / f"{stem_name}_nolabels.svg"
    panels_json = SCRATCH_DIR / f"{stem_name}_panels.json"

    # Pass 1: Save label-free vector SVG and compose .drawio
    fig.savefig(nolabels_svg, format="svg", facecolor="#FFFFFF")
    panels_payload = [
        {"label": ltr, "x_norm": float(fx), "y_norm": float(fy)}
        for ltr, fx, fy in panel_specs
    ]
    panels_json.write_text(json.dumps(panels_payload, indent=2) + "\n", encoding="utf-8")

    subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "compose-drawio",
            "--base-svg",
            str(nolabels_svg),
            "--width-in",
            str(width_in),
            "--height-in",
            str(height_in),
            "--panels-json",
            str(panels_json),
            "--diagram-id",
            stem_name.lower(),
            "--diagram-name",
            stem_name,
            "--output",
            str(stem.with_suffix(".drawio")),
        ],
        check=True,
    )

    # Pass 2: Add bare bold lowercase panel letters and export PDF, SVG, PNG (350 DPI)
    for ltr, fx, fy in panel_specs:
        fig.text(
            fx,
            fy,
            ltr,
            fontsize=20.0,
            fontweight="bold",
            ha="left",
            va="top",
            color="#000000",
        )
    fig.savefig(stem.with_suffix(".pdf"), format="pdf", facecolor="#FFFFFF")
    fig.savefig(stem.with_suffix(".svg"), format="svg", facecolor="#FFFFFF")
    fig.savefig(stem.with_suffix(".png"), format="png", dpi=350, facecolor="#FFFFFF")
    plt.close(fig)

    nolabels_svg.unlink(missing_ok=True)
    panels_json.unlink(missing_ok=True)

    cap_path = OUT_DIR / f"{stem_name}_caption.md"
    cap_path.write_text(caption_md.strip() + "\n", encoding="utf-8")

    audit_path = OUT_DIR / f"{stem_name}_audit.json"
    subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "audit-figure",
            "--stem",
            str(stem),
            "--caption",
            str(cap_path),
            "--min-dpi",
            "350",
            "--width-in",
            str(width_in),
            "--expected-panels",
            *[ltr for ltr, _, _ in panel_specs],
            "--output",
            str(audit_path),
        ],
        check=True,
    )
    audit_res = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit_res["status"] == "PASS" and audit_res["warning_count"] == 0, audit_res
    print(f"[PASS] {stem_name} exported & audited cleanly ({len(panel_specs)} panels).")
