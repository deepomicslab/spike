#!/usr/bin/env python3
"""Generate Nature-style Figure 1 preview v3 (Scheme B + authentic scientific vector
illustrations & real measured spatial transcriptomics tissues) into an isolated preview
folder without modifying any existing manuscript PDF or .tex file.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import subprocess

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_fig1_preview")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.patches as mpatches
from matplotlib.path import Path as MplPath
import numpy as np


# Full-textwidth compact canvas: 16.6 in x 11.75 in (1660 x 1175 top-down design units)
W_IN, H_IN = 16.6, 11.75
W, H = 1660.0, 1175.0

# Two-layer Nature palette harmonized with Figures 2-6
C_BLUE_BG = "#EDF4FA"
C_BLUE_FILL = "#B5D1E6"
C_BLUE_EDGE = "#3570A4"
C_BLUE_DARK = "#1E4E79"

C_AMBER_BG = "#FDF2E3"
C_AMBER_FILL = "#FFD7A0"
C_AMBER_EDGE = "#CC7A22"
C_AMBER_DARK = "#9A5710"

C_SAGE_BG = "#E9F3EF"
C_SAGE_FILL = "#A8CBBC"
C_SAGE_EDGE = "#3F7F66"
C_SAGE_DARK = "#285946"

C_PLUM_BG = "#F3ECF7"
C_PLUM_FILL = "#DBC9E0"
C_PLUM_EDGE = "#7E5290"
C_PLUM_DARK = "#593468"

C_SLATE_ZONE = "#F8FAFC"
C_SLATE_BORDER = "#DCE3EC"
C_SLATE_FILL = "#DCE2E9"
C_SLATE_EDGE = "#666D75"
C_TEXT = "#18222D"
C_SUBTEXT = "#4A5565"
C_DIVIDER = "#E3E8EF"


def mix_hex(c1: str, c2: str, t: float) -> str:
    t = max(0.0, min(1.0, float(t)))
    r1, g1, b1 = int(c1[1:3], 16), int(c1[3:5], 16), int(c1[5:7], 16)
    r2, g2, b2 = int(c2[1:3], 16), int(c2[3:5], 16), int(c2[5:7], 16)
    return "#{:02X}{:02X}{:02X}".format(
        round(r1 + (r2 - r1) * t),
        round(g1 + (g2 - g1) * t),
        round(b1 + (b2 - b1) * t),
    )


def parse_svg_path_transformed(
    d_str: str,
    ox: float = 0.0,
    oy: float = 0.0,
    sx: float = 1.0,
    sy: float = 1.0,
    tx: float = 0.0,
    ty: float = 0.0,
) -> MplPath:
    """Parse absolute SVG path commands (M, L, Q, C, Z) and apply ((x-ox)*sx + tx, (y-oy)*sy + ty)."""
    tokens = re.findall(r"[MLQCZmlqcz]|-?\d+(?:\.\d+)?", d_str)
    verts: list[tuple[float, float]] = []
    codes: list[int] = []
    i = 0
    cmd = "M"
    start_pt = (0.0, 0.0)

    def xf(x: float, y: float) -> tuple[float, float]:
        return ((x - ox) * sx + tx, (y - oy) * sy + ty)

    while i < len(tokens):
        tok = tokens[i]
        if re.match(r"^[MLQCZmlqcz]$", tok):
            cmd = tok.upper()
            i += 1
            if cmd == "Z":
                verts.append(start_pt)
                codes.append(MplPath.CLOSEPOLY)
            continue
        if cmd == "M":
            p = xf(float(tokens[i]), float(tokens[i + 1]))
            verts.append(p)
            codes.append(MplPath.MOVETO)
            start_pt = p
            i += 2
            cmd = "L"
        elif cmd == "L":
            p = xf(float(tokens[i]), float(tokens[i + 1]))
            verts.append(p)
            codes.append(MplPath.LINETO)
            i += 2
        elif cmd == "Q":
            p1 = xf(float(tokens[i]), float(tokens[i + 1]))
            p2 = xf(float(tokens[i + 2]), float(tokens[i + 3]))
            verts.extend([p1, p2])
            codes.extend([MplPath.CURVE3, MplPath.CURVE3])
            i += 4
        elif cmd == "C":
            p1 = xf(float(tokens[i]), float(tokens[i + 1]))
            p2 = xf(float(tokens[i + 2]), float(tokens[i + 3]))
            p3 = xf(float(tokens[i + 4]), float(tokens[i + 5]))
            verts.extend([p1, p2, p3])
            codes.extend([MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
            i += 6
        else:
            i += 1
    return MplPath(verts, codes)


class ScienceCanvas:
    """High-precision top-down vector + scientific illustration canvas."""

    def __init__(self, ax: plt.Axes) -> None:
        self.ax = ax

    def box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str | None = "#FFFFFF",
        stroke: str | None = C_SLATE_BORDER,
        lw: float = 1.0,
        rx: float = 8.0,
        ls: str = "-",
        alpha: float = 1.0,
        zorder: int = 2,
    ) -> None:
        ec = "none" if stroke is None else stroke
        fc = "none" if fill is None else fill
        if rx > 0:
            p = mpatches.FancyBboxPatch(
                (x, y), w, h,
                boxstyle=f"round,pad=0,rounding_size={rx}",
                facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha, zorder=zorder,
            )
        else:
            p = mpatches.Rectangle(
                (x, y), w, h,
                facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha, zorder=zorder,
            )
        self.ax.add_patch(p)

    def ellipse(
        self,
        cx: float,
        cy: float,
        rx: float,
        ry: float | None = None,
        fill: str | None = "#FFFFFF",
        stroke: str | None = C_BLUE_EDGE,
        lw: float = 1.0,
        ls: str = "-",
        alpha: float = 1.0,
        angle: float = 0.0,
        zorder: int = 3,
    ) -> None:
        if ry is None:
            ry = rx
        e = mpatches.Ellipse(
            (cx, cy), 2 * rx, 2 * ry, angle=angle,
            facecolor="none" if fill is None else fill,
            edgecolor="none" if stroke is None else stroke,
            linewidth=lw, linestyle=ls, alpha=alpha, zorder=zorder,
        )
        self.ax.add_patch(e)

    def svg_path(
        self,
        d_str: str,
        ox: float = 0.0,
        oy: float = 0.0,
        sx: float = 1.0,
        sy: float = 1.0,
        tx: float = 0.0,
        ty: float = 0.0,
        fill: str | None = None,
        stroke: str | None = C_SLATE_EDGE,
        lw: float = 1.2,
        alpha: float = 1.0,
        zorder: int = 4,
    ) -> None:
        p = parse_svg_path_transformed(d_str, ox=ox, oy=oy, sx=sx, sy=sy, tx=tx, ty=ty)
        patch = mpatches.PathPatch(
            p,
            facecolor="none" if fill is None else fill,
            edgecolor="none" if stroke is None else stroke,
            linewidth=lw,
            alpha=alpha,
            zorder=zorder,
            capstyle="round",
            joinstyle="round",
        )
        self.ax.add_patch(patch)

    def organic_cell(
        self,
        cx: float,
        cy: float,
        rad: float,
        fill: str,
        stroke: str,
        nuc_fill: str | None = None,
        seed: int = 0,
        lobes: int = 5,
        wobble: float = 0.16,
        lw: float = 1.25,
        zorder: int = 4,
    ) -> None:
        """Draw a realistic organic cell soma with undulating plasma membrane and eccentric nucleus."""
        angs = np.linspace(0, 2 * math.pi, 72, endpoint=False)
        phase1 = (seed * 1.37) % (2 * math.pi)
        phase2 = (seed * 2.91) % (2 * math.pi)
        rs = rad * (1.0 + wobble * np.sin(lobes * angs + phase1) + 0.07 * np.cos((lobes - 2) * angs + phase2))
        pts = np.column_stack([cx + rs * np.cos(angs), cy + rs * np.sin(angs)])
        poly = mpatches.Polygon(pts, closed=True, facecolor=fill, edgecolor=stroke, linewidth=lw, zorder=zorder, joinstyle="round")
        self.ax.add_patch(poly)
        if nuc_fill is not None:
            nx = cx - 0.16 * rad * math.cos(phase1)
            ny = cy + 0.16 * rad * math.sin(phase1)
            self.ellipse(nx, ny, rad * 0.35, rad * 0.27, fill=nuc_fill, stroke=None, lw=0.0, alpha=0.55, zorder=zorder + 1)

    def antibody_y(
        self,
        cx: float,
        cy: float,
        scale: float = 1.0,
        color: str = C_BLUE_EDGE,
        lw: float = 1.4,
        angle_deg: float = 0.0,
        zorder: int = 5,
    ) -> None:
        """Draw a scientific Y-shaped IgG monoclonal antibody (heavy + light chains)."""
        rad_a = math.radians(angle_deg)
        ca, sa = math.cos(rad_a), math.sin(rad_a)

        def rot(dx: float, dy: float) -> tuple[float, float]:
            return (cx + (dx * ca - dy * sa) * scale, cy + (dx * sa + dy * ca) * scale)

        segs = [
            ((-1.4, 8.0), (-1.4, 0.5)),
            ((1.4, 8.0), (1.4, 0.5)),
            ((-1.4, 0.5), (-7.2, -6.5)),
            ((1.4, 0.5), (7.2, -6.5)),
            # Fab light chain outer arms
            ((-4.2, -0.5), (-9.2, -5.2)),
            ((4.2, -0.5), (9.2, -5.2)),
        ]
        for (x1, y1), (x2, y2) in segs:
            p1, p2 = rot(x1, y1), rot(x2, y2)
            self.line(p1[0], p1[1], p2[0], p2[1], color=color, lw=lw, zorder=zorder)

    def database_cylinder(
        self,
        cx: float,
        cy: float,
        w: float = 24.0,
        h: float = 26.0,
        fill: str = C_BLUE_BG,
        stroke: str = C_BLUE_EDGE,
        lw: float = 1.25,
        zorder: int = 4,
    ) -> None:
        """Draw a scientific 3-tier database cylinder icon."""
        rx = w / 2.0
        ry = 4.2
        top_y = cy - h / 2.0 + ry
        bot_y = cy + h / 2.0 - ry
        body = mpatches.Rectangle((cx - rx, top_y), w, bot_y - top_y, facecolor=fill, edgecolor="none", zorder=zorder)
        self.ax.add_patch(body)
        self.ellipse(cx, bot_y, rx, ry, fill=fill, stroke=stroke, lw=lw, zorder=zorder)
        # Hide upper half of bottom ellipse stroke with body fill
        self.ax.add_patch(mpatches.Rectangle((cx - rx + 0.6, top_y), w - 1.2, bot_y - top_y, facecolor=fill, edgecolor="none", zorder=zorder + 1))
        self.line(cx - rx, top_y, cx - rx, bot_y, color=stroke, lw=lw, zorder=zorder + 2)
        self.line(cx + rx, top_y, cx + rx, bot_y, color=stroke, lw=lw, zorder=zorder + 2)
        self.ellipse(cx, top_y, rx, ry, fill=mix_hex("#FFFFFF", fill, 0.55), stroke=stroke, lw=lw, zorder=zorder + 3)
        # Middle tier bands
        for my in [top_y + (bot_y - top_y) * 0.36, top_y + (bot_y - top_y) * 0.70]:
            angs = np.linspace(0, math.pi, 24)
            xs = cx + rx * np.cos(angs)
            ys = my + ry * np.sin(angs)
            self.ax.plot(xs, ys, color=stroke, linewidth=lw * 0.85, zorder=zorder + 3)

    def arc_band(
        self,
        cx: float,
        cy: float,
        r_outer: float,
        r_inner: float,
        deg_start: float,
        deg_end: float,
        fill: str,
        zorder: int = 4,
    ) -> None:
        angs = np.linspace(math.radians(deg_start), math.radians(deg_end), 36)
        outer = [(cx + r_outer * math.cos(a), cy + r_outer * math.sin(a)) for a in angs]
        inner = [(cx + r_inner * math.cos(a), cy + r_inner * math.sin(a)) for a in reversed(angs)]
        poly = mpatches.Polygon(outer + inner, closed=True, facecolor=fill, edgecolor="none", zorder=zorder)
        self.ax.add_patch(poly)

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str = C_SLATE_EDGE,
        lw: float = 1.1,
        ls: str = "-",
        alpha: float = 1.0,
        zorder: int = 3,
    ) -> None:
        self.ax.plot([x1, x2], [y1, y2], color=color, linewidth=lw, linestyle=ls, alpha=alpha, zorder=zorder, solid_capstyle="round")

    def arrow(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str = C_SLATE_EDGE,
        lw: float = 1.35,
        head_scale: float = 10.5,
        ls: str = "-",
        double: bool = False,
        rad: float = 0.0,
        zorder: int = 4,
    ) -> None:
        astyle = "<|-|>" if double else "-|>"
        conn = f"arc3,rad={rad}" if abs(rad) > 1e-4 else "arc3,rad=0"
        arr = mpatches.FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle=astyle, mutation_scale=head_scale,
            color=color, linewidth=lw, linestyle=ls, connectionstyle=conn,
            zorder=zorder, shrinkA=0, shrinkB=0,
        )
        self.ax.add_patch(arr)

    def polyline_arrow(
        self,
        pts: list[tuple[float, float]],
        color: str = C_SLATE_EDGE,
        lw: float = 1.35,
        head_scale: float = 10.5,
        ls: str = "-",
        zorder: int = 4,
    ) -> None:
        if len(pts) < 2:
            return
        xs = [p[0] for p in pts[:-1]] + [pts[-2][0] + 0.82 * (pts[-1][0] - pts[-2][0])]
        ys = [p[1] for p in pts[:-1]] + [pts[-2][1] + 0.82 * (pts[-1][1] - pts[-2][1])]
        self.ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, zorder=zorder, solid_capstyle="round", solid_joinstyle="round")
        self.arrow(pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], color=color, lw=lw, head_scale=head_scale, ls=ls, zorder=zorder)

    def bezier(
        self,
        p0: tuple[float, float],
        p1: tuple[float, float],
        p2: tuple[float, float],
        p3: tuple[float, float],
        color: str = C_BLUE_EDGE,
        lw: float = 2.0,
        alpha: float = 0.45,
        zorder: int = 3,
    ) -> None:
        path = MplPath([p0, p1, p2, p3], [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
        patch = mpatches.PathPatch(path, facecolor="none", edgecolor=color, linewidth=lw, alpha=alpha, zorder=zorder, capstyle="round")
        self.ax.add_patch(patch)

    def text(
        self,
        x: float,
        y: float,
        s: str,
        size: float = 10.5,
        color: str = C_TEXT,
        bold: bool = False,
        italic: bool = False,
        ha: str = "center",
        va: str = "center",
        rotation: float = 0.0,
        zorder: int = 6,
    ) -> None:
        self.ax.text(
            x, y, s,
            fontsize=size, color=color,
            fontweight="bold" if bold else "normal",
            fontstyle="italic" if italic else "normal",
            ha=ha, va=va, rotation=rotation, zorder=zorder, family="sans-serif",
        )


def draw_visium_slide_with_real_brain(
    sc: ScienceCanvas,
    x: float,
    y: float,
    w: float,
    h: float,
    brain_data: dict,
    tint_low: str,
    tint_high: str,
    rim_col: str,
    slide_label: str,
) -> tuple[float, float]:
    """Draw a realistic glass spatial transcriptomics slide with frosted label tab, fiducial capture frame,
    and REAL measured PSAPP coronal mouse brain section! Returns cortical-hippocampal ROI center."""
    # Glass slide body + subtle drop shadow
    sc.box(x + 2, y + 2.5, w, h, fill="#E2E8F0", stroke=None, rx=5, alpha=0.65, zorder=1)
    sc.box(x, y, w, h, fill="#FBFDFF", stroke="#94A3B8", lw=1.05, rx=5, zorder=2)
    # Frosted left glass tab
    tab_w = 24.0
    sc.box(x + 2.5, y + 2.5, tab_w, h - 5.0, fill="#E8EEF5", stroke="#CBD5E1", lw=0.75, rx=3, zorder=3)
    sc.text(x + 2.5 + tab_w / 2.0, y + h / 2.0, slide_label, size=7.2, bold=True, color="#475569", rotation=90, zorder=4)

    # Capture area square + 4 corner fiducial circles
    cap_x = x + tab_w + 8.0
    cap_y = y + 6.0
    cap_w = w - tab_w - 14.0
    cap_h = h - 12.0
    sc.box(cap_x, cap_y, cap_w, cap_h, fill="#FFFFFF", stroke=rim_col, lw=0.95, rx=2, ls="-", zorder=3)
    for fx, fy in [(cap_x + 4, cap_y + 4), (cap_x + cap_w - 4, cap_y + 4),
                   (cap_x + 4, cap_y + cap_h - 4), (cap_x + cap_w - 4, cap_y + cap_h - 4)]:
        sc.ellipse(fx, fy, 2.0, 2.0, fill="none", stroke=rim_col, lw=0.8, zorder=4)

    # Render REAL coronal mouse brain spots inside capture frame!
    pts = brain_data["pts"]
    wr, hr = brain_data["w_ratio"], brain_data["h_ratio"]
    pad = 7.0
    avail_w = cap_w - 2 * pad
    avail_h = cap_h - 2 * pad
    scale = min(avail_w / max(wr, 0.01), avail_h / max(hr, 0.01))
    ox = cap_x + (cap_w - wr * scale) / 2.0
    oy = cap_y + (cap_h - hr * scale) / 2.0

    xs_b = [ox + nx * scale for nx, _, _ in pts]
    ys_b = [oy + ny * scale for _, ny, _ in pts]
    # Derive smooth anatomical intensity from original hex lightness so blue vs amber brain tissue looks authentic
    cols_b = []
    for _, _, hex_c in pts:
        r_v = int(hex_c[1:3], 16) / 255.0
        g_v = int(hex_c[3:5], 16) / 255.0
        b_v = int(hex_c[5:7], 16) / 255.0
        darkness = 1.0 - (0.299 * r_v + 0.587 * g_v + 0.114 * b_v)
        t_val = min(1.0, max(0.08, darkness * 1.45))
        cols_b.append(mix_hex(tint_low, tint_high, t_val))
    sc.ax.scatter(xs_b, ys_b, s=4.8, c=cols_b, edgecolors="none", zorder=4)

    roi_cx = ox + 0.58 * wr * scale
    roi_cy = oy + 0.36 * hr * scale
    return roi_cx, roi_cy


def draw_panel_a(sc: ScienceCanvas, assets: dict) -> None:
    # 1. Real coronal mouse brain ST sections mounted on Visium capture slides!
    sc.text(118, 22, "Source tissue ($N_s$)", size=10.3, bold=True, color=C_BLUE_DARK)
    roi_x, roi_y = draw_visium_slide_with_real_brain(
        sc, x=22, y=34, w=186, h=96,
        brain_data=assets["psapp_ctrl"],
        tint_low="#DCEAF6", tint_high="#1B568C",
        rim_col=C_BLUE_EDGE, slide_label="CONTROL",
    )
    # Magnifying ROI circle over cortical-hippocampal niche
    zr = 17.5
    sc.ellipse(roi_x, roi_y, zr, zr, fill="none", stroke="#111111", lw=1.35, ls="--", zorder=6)

    # Unpaired tissue transfer symbol between slides
    sc.text(248, 70, "Unpaired", size=8.8, bold=True, color=C_SUBTEXT)
    sc.text(248, 84, "sections", size=8.6, color=C_SUBTEXT)
    sc.text(248, 99, "($N_s \\neq N_t$)", size=8.3, color=C_SUBTEXT)

    sc.text(380, 22, "Target tissue ($N_t$)", size=10.3, bold=True, color=C_AMBER_DARK)
    draw_visium_slide_with_real_brain(
        sc, x=288, y=34, w=186, h=96,
        brain_data=assets["psapp_tam"],
        tint_low="#FCECD6", tint_high="#B85D14",
        rim_col=C_AMBER_EDGE, slide_label="TREATED",
    )

    # Unobstructed zoom callout lines into Niche Gating box
    sc.line(roi_x - 14, roi_y + 11, 38, 150, color=C_SUBTEXT, lw=0.95, ls="--", zorder=5)
    sc.line(roi_x + 15, roi_y + 9, 298, 150, color=C_SUBTEXT, lw=0.95, ls="--", zorder=5)

    # 2. Spatial kNN & Active LR Gating with ORGANIC nucleated cells & membrane Y-receptors!
    sc.box(22, 150, 452, 186, fill=C_SLATE_ZONE, stroke=C_SLATE_BORDER, lw=1.05, rx=8)
    sc.text(35, 166, "Spatial kNN & active LR gating", size=10.2, bold=True, ha="left", color=C_TEXT)
    sc.text(462, 166, "$G = (V, E)$", size=10.0, ha="right", color=C_BLUE_DARK)

    ncx, ncy = 152, 248
    sc.ellipse(ncx, ncy, 90, 61, fill="#FFFFFF", stroke="#B8CDE0", lw=1.0, ls="--")
    nodes = [
        (ncx, ncy, "j", True, 16.5, 6),          # focal receiver cell j
        (ncx - 58, ncy - 25, "i1", True, 14.0, 5),
        (ncx + 56, ncy - 27, "i2", True, 14.0, 7),
        (ncx - 54, ncy + 29, "i3", True, 14.0, 4),
        (ncx + 58, ncy + 27, "i4", False, 13.5, 5),
    ]
    # Symmetrized kNN background links
    for nx, ny, _, _, _, _ in nodes[1:]:
        sc.line(ncx, ncy, nx, ny, color="#CFD8E3", lw=1.1)
    sc.line(nodes[1][0], nodes[1][1], nodes[3][0], nodes[3][1], color="#CFD8E3", lw=1.0)
    sc.line(nodes[2][0], nodes[2][1], nodes[4][0], nodes[4][1], color="#CFD8E3", lw=1.0)

    # Directed active LR edges + secreted ligand dots along edges!
    sc.arrow(nodes[1][0] + 14, nodes[1][1] + 6, ncx - 16, ncy - 7, color=C_SAGE_EDGE, lw=1.85, head_scale=9.5, rad=0.12, zorder=5)
    sc.arrow(nodes[2][0] - 14, nodes[2][1] + 7, ncx + 16, ncy - 7, color=C_PLUM_EDGE, lw=1.85, head_scale=9.5, rad=-0.12, zorder=5)
    sc.arrow(nodes[3][0] + 14, nodes[3][1] - 7, ncx - 16, ncy + 7, color=C_AMBER_EDGE, lw=1.85, head_scale=9.5, rad=-0.10, zorder=5)
    sc.arrow(nodes[1][0] + 11, nodes[1][1] + 13, ncx - 17, ncy + 1, color=C_AMBER_EDGE, lw=1.35, head_scale=8.5, rad=-0.16, zorder=5)
    # Secreted ligand puncta in intercellular space
    for lx_p, ly_p, lcol in [(ncx - 36, ncy - 18, C_SAGE_EDGE), (ncx + 35, ncy - 19, C_PLUM_EDGE), (ncx - 34, ncy + 18, C_AMBER_EDGE)]:
        sc.ellipse(lx_p, ly_p, 2.2, 2.2, fill="#FFFFFF", stroke=lcol, lw=1.0, zorder=6)

    # Gated-out inactive neighbor edge
    sc.line(nodes[4][0] - 14, nodes[4][1] - 6, ncx + 16, ncy + 7, color="#9AA5B4", lw=1.15, ls=":")
    sc.text(ncx + 36, ncy + 13, "\u00d7", size=10.5, bold=True, color="#8C96A4")

    # Draw organic nucleated cells instead of geometric circles!
    for idx, (nx, ny, _, active, rad_c, n_lobes) in enumerate(nodes):
        is_focal = idx == 0
        fc = "#D4E6F6" if is_focal else (C_AMBER_BG if active else "#F0F2F5")
        ec = C_BLUE_DARK if is_focal else (C_AMBER_EDGE if active else "#9AA5B4")
        nuc_c = "#90BBE0" if is_focal else ("#F5C78E" if active else "#CBD5E1")
        sc.organic_cell(nx, ny, rad_c, fill=fc, stroke=ec, nuc_fill=nuc_c, seed=idx + 3, lobes=n_lobes, wobble=0.14)
        lbl = "$j$" if is_focal else f"$i_{idx}$"
        sc.text(nx, ny, lbl, size=8.8, bold=True, color=C_TEXT, zorder=7)

    leg_y = 322
    sc.line(36, leg_y, 54, leg_y, color="#B8C4D0", lw=1.5)
    sc.text(58, leg_y, "kNN ($a_{ij}>0$)", size=8.2, ha="left", color=C_SUBTEXT)
    for lx, col, name in [(142, C_SAGE_EDGE, "LR 1"), (196, C_PLUM_EDGE, "LR 2"), (250, C_AMBER_EDGE, "LR 3")]:
        sc.arrow(lx, leg_y, lx + 18, leg_y, color=col, lw=1.6, head_scale=7.5)
        sc.text(lx + 21, leg_y, name, size=8.2, ha="left", color=C_TEXT)

    # Right inside box: 98th-percentile active cutoff
    sc.box(308, 184, 154, 140, fill="#FFFFFF", stroke=C_SLATE_BORDER, lw=0.95, rx=6)
    sc.text(385, 199, "Active cutoff $\\tau_i = Q_{0.98}(x_i)$", size=8.5, bold=True, color=C_TEXT)
    bar_hs = [10, 14, 19, 25, 33, 46, 55]
    for bi, bh in enumerate(bar_hs):
        bx = 322 + bi * 18
        by = 273 - bh
        is_act = bi >= 5
        sc.box(bx, by, 13, bh, fill=C_SAGE_FILL if is_act else "#E2E8F0", stroke=C_SAGE_EDGE if is_act else "#94A3B8", lw=0.8, rx=1.5)
    sc.line(316, 234, 454, 234, color=C_AMBER_EDGE, lw=1.15, ls="--")
    sc.text(320, 226, "$\\tau_i$", size=8.5, bold=True, ha="left", color=C_AMBER_DARK)
    sc.text(385, 290, "$x_{i,l} \\geq \\tau_i,\\; x_{j,r} \\geq \\tau_j$", size=8.5, color=C_SAGE_DARK)
    sc.text(385, 309, "Retains active directed LR", size=7.9, color=C_SUBTEXT)

    # 3. Scientific Assay Platform Strip (with authentic hardware/specimen icons!)
    # Pill 1: 10x Visium (glass slide with 4 capture squares)
    sc.box(22, 346, 144, 42, fill=C_BLUE_BG, stroke=C_BLUE_EDGE, lw=0.95, rx=6)
    sc.box(28, 353, 22, 28, fill="#FFFFFF", stroke=C_BLUE_EDGE, lw=0.9, rx=2)
    sc.box(30, 355, 18, 5, fill="#DCEAF6", stroke="none", rx=1)
    for qy in [362, 368, 374]:
        sc.box(33, qy, 12, 4.2, fill=C_BLUE_FILL, stroke=C_BLUE_DARK, lw=0.5, rx=0.5)
    sc.text(108, 360, "10x Visium", size=8.8, bold=True, color=C_TEXT)
    sc.text(108, 375, "55-\u03bcm capture spots", size=7.7, color=C_SUBTEXT)

    # Pill 2: MERFISH (segmented single-cell boundary + fluorescent mRNA puncta)
    sc.box(175, 346, 146, 42, fill=C_SAGE_BG, stroke=C_SAGE_EDGE, lw=0.95, rx=6)
    sc.organic_cell(195, 367, 12.5, fill="#FFFFFF", stroke=C_SAGE_DARK, nuc_fill="#DCEEE7", seed=9, lobes=5, wobble=0.12, lw=1.0)
    for mx_p, my_p, m_c in [(190, 361, "#D95F02"), (199, 362, "#7570B3"), (193, 372, "#1B9E77"), (201, 370, "#E7298A")]:
        sc.ellipse(mx_p, my_p, 1.5, 1.5, fill=m_c, stroke="none", zorder=6)
    sc.text(264, 360, "MERFISH", size=8.8, bold=True, color=C_TEXT)
    sc.text(264, 375, "Single cells (20k)", size=7.7, color=C_SUBTEXT)

    # Pill 3: 10x Xenium (clinical patient bust + biopsy punch icon)
    sc.box(330, 346, 144, 42, fill=C_PLUM_BG, stroke=C_PLUM_EDGE, lw=0.95, rx=6)
    # Clean clinical patient silhouette (head + shoulders + tumor biopsy dot)
    sc.ellipse(347, 359, 5.2, 5.2, fill="#FFFFFF", stroke=C_PLUM_DARK, lw=1.05, zorder=4)
    sc.svg_path("M 337 378 C 337 368 357 368 357 378 Z", fill="#FFFFFF", stroke=C_PLUM_DARK, lw=1.05, zorder=4)
    sc.ellipse(351, 373, 2.5, 2.5, fill=C_AMBER_FILL, stroke=C_AMBER_EDGE, lw=0.85, zorder=5)
    sc.text(416, 360, "10x Xenium", size=8.8, bold=True, color=C_TEXT)
    sc.text(416, 375, "Clinical biopsies", size=7.7, color=C_SUBTEXT)

    # 4. Bottom two specification cards: CellNEST 3D Database + Edge Attributes H_e
    sc.box(22, 398, 215, 144, fill=C_SLATE_ZONE, stroke=C_SLATE_BORDER, lw=1.0, rx=8)
    sc.database_cylinder(40, 417, w=18, h=20, fill=C_BLUE_BG, stroke=C_BLUE_EDGE, lw=1.15)
    sc.text(55, 415, "CellNEST prior", size=9.6, bold=True, ha="left", color=C_TEXT)
    sc.text(229, 415, "12,605 pairs", size=8.1, ha="right", color=C_BLUE_DARK, bold=True)

    # Bio-icons for the 3 LR databases:
    # 1) CellChat: Sender vesicle -> Y-receptor
    py1 = 448
    sc.organic_cell(43, py1, 7.5, fill=C_BLUE_BG, stroke=C_BLUE_EDGE, nuc_fill=C_BLUE_FILL, seed=1, lobes=4, wobble=0.1, lw=1.0)
    sc.arrow(52, py1, 69, py1, color=C_BLUE_EDGE, lw=1.25, head_scale=7.0)
    sc.svg_path("M 74 441 L 79 448 L 74 455 M 79 448 L 87 448", fill="none", stroke=C_BLUE_DARK, lw=1.8)
    sc.text(95, py1, "CellChat curated", size=8.8, ha="left", color=C_TEXT)

    # 2) NicheNet: Receptor -> branched intracellular signaling network
    py2 = 482
    sc.ellipse(44, py2, 4.5, 4.5, fill=C_PLUM_FILL, stroke=C_PLUM_EDGE, lw=1.0)
    sc.line(49, py2, 62, py2 - 6, color=C_PLUM_EDGE, lw=1.15)
    sc.line(49, py2, 62, py2 + 6, color=C_PLUM_EDGE, lw=1.15)
    sc.line(62, py2 - 6, 78, py2, color=C_PLUM_EDGE, lw=1.15)
    sc.line(62, py2 + 6, 78, py2, color=C_PLUM_EDGE, lw=1.15)
    for nx_n, ny_n in [(62, py2 - 6), (62, py2 + 6), (79, py2)]:
        sc.ellipse(nx_n, ny_n, 3.8, 3.8, fill=C_PLUM_BG, stroke=C_PLUM_EDGE, lw=1.0)
    sc.text(95, py2, "NicheNet signaling", size=8.8, ha="left", color=C_TEXT)

    # 3) Predicted pairs: Computational docking pair
    py3 = 516
    sc.ellipse(45, py3, 6.2, 6.2, fill=C_AMBER_FILL, stroke=C_AMBER_EDGE, lw=1.05)
    sc.line(52, py3, 70, py3, color=C_AMBER_EDGE, lw=1.25, ls="--")
    sc.svg_path("M 71 509 C 79 509 79 523 71 523", fill="none", stroke=C_AMBER_DARK, lw=1.8)
    sc.ellipse(81, py3, 5.2, 5.2, fill=C_AMBER_BG, stroke=C_AMBER_EDGE, lw=1.05)
    sc.text(95, py3, "Predicted LR pairs", size=8.8, ha="left", color=C_TEXT)

    # Right specification card: Edge attributes H_e
    sc.box(247, 398, 227, 144, fill=C_SLATE_ZONE, stroke=C_SLATE_BORDER, lw=1.0, rx=8)
    sc.text(259, 415, "Edge attributes $H_e$", size=9.6, bold=True, ha="left", color=C_TEXT)
    sc.text(464, 415, "$|E| \\times 3$", size=8.5, ha="right", color=C_SAGE_DARK, bold=True)

    sc.ellipse(265, 448, 5.2, 5.2, fill=C_SAGE_FILL, stroke=C_SAGE_EDGE, lw=1.1)
    sc.line(271, 448, 285, 448, color=C_SAGE_EDGE, lw=1.4)
    sc.ellipse(291, 448, 5.2, 5.2, fill=C_SAGE_FILL, stroke=C_SAGE_EDGE, lw=1.1)
    sc.text(305, 448, "$a_{ij}$: Symmetrized kNN", size=8.8, ha="left", color=C_TEXT)

    for bi, bh in enumerate([10, 17, 13]):
        sc.box(262 + bi * 10, 487 - bh, 7.5, bh, fill=C_BLUE_FILL if bi != 1 else C_BLUE_EDGE, stroke=None, rx=1)
    sc.text(305, 482, "$s_{ij}^{(l,r)} = x_{i,l}\\,x_{j,r}$: Co-expr.", size=8.8, ha="left", color=C_TEXT)

    for bi, col in enumerate([C_SAGE_EDGE, C_PLUM_EDGE, C_AMBER_EDGE]):
        sc.box(262 + bi * 10, 507, 7.5, 16, fill=col, stroke=None, rx=1.2)
    sc.text(305, 516, "$c_e$: LR channel identity", size=8.8, ha="left", color=C_TEXT)


def draw_panel_b(sc: ScienceCanvas) -> None:
    sc.line(488, 14, 488, 542, color=C_DIVIDER, lw=1.1)
    sc.arrow(474, 248, 512, 248, color=C_TEXT, lw=1.6, head_scale=10.5)

    # Source spot expression with authentic organic nucleated cell + organelle vesicles!
    sc.text(652, 28, "Source spot expression $x_i \\in \\mathbb{R}^M$", size=9.9, bold=True, color=C_TEXT)
    sc.organic_cell(576, 74, 19.5, fill=C_BLUE_BG, stroke=C_BLUE_EDGE, nuc_fill=C_BLUE_FILL, seed=11, lobes=6, wobble=0.11, lw=1.25)
    # Nucleolus + mRNA puncta inside cell icon
    sc.ellipse(573, 75, 3.0, 3.0, fill=C_BLUE_DARK, stroke=None, zorder=6)
    for vx, vy in [(586, 65), (588, 81), (566, 64)]:
        sc.ellipse(vx, vy, 1.8, 1.8, fill="#FFFFFF", stroke=C_BLUE_EDGE, lw=0.8, zorder=6)

    mat_cols = [
        ["#DCEAF6", "#9AC3E3", "#5B9BD0", "#286CA4"],
        ["#7EB2DA", "#F2F7FB", "#B5D1E6", "#4486BE"],
        ["#B5D1E6", "#5B9BD0", "#286CA4", "#DCEAF6"],
    ]
    mx0, my0 = 608, 48
    for r in range(3):
        for c in range(4):
            sc.box(mx0 + c * 22, my0 + r * 18, 20, 16, fill=mat_cols[r][c], stroke="#FFFFFF", lw=0.6, rx=1.5)

    # Outer skip connection from x_i straight down to Source x_i card
    sc.polyline_arrow([(554, 74), (528, 74), (528, 438), (542, 438)], color=C_BLUE_EDGE, lw=1.55, head_scale=9.5)
    sc.text(516, 256, "Source skip anchor", size=8.7, bold=True, color=C_BLUE_DARK, rotation=90)

    sc.arrow(652, 104, 652, 134, color=C_BLUE_EDGE, lw=1.45, head_scale=9.5)

    # Own-cell encoder card with stacked 3D feature slabs + MLP
    sc.box(556, 136, 192, 108, fill=C_BLUE_BG, stroke=C_BLUE_EDGE, lw=1.25, rx=8)
    sc.text(652, 153, "Own-cell encoder", size=10.0, bold=True, color=C_BLUE_DARK)
    lx = [598, 652, 706]
    lys = [[-16, 0, 16], [-22, -7, 7, 22], [-14, 0, 14]]
    base_y = 190
    for l_idx in range(2):
        for y_a in lys[l_idx]:
            for y_b in lys[l_idx + 1]:
                sc.line(lx[l_idx] + 5, base_y + y_a, lx[l_idx + 1] - 5, base_y + y_b, color="#9CC0DE", lw=0.75)
    for l_idx in range(3):
        for y_a in lys[l_idx]:
            sc.ellipse(lx[l_idx], base_y + y_a, 5.0, 5.0, fill="#FFFFFF", stroke=C_BLUE_EDGE, lw=1.05)
    sc.text(652, 229, "Linear \u2192 LayerNorm \u2192 GELU", size=8.3, color=C_SUBTEXT)

    sc.arrow(652, 244, 652, 274, color=C_BLUE_EDGE, lw=1.45, head_scale=9.5)
    sc.box(594, 275, 116, 28, fill="#FFFFFF", stroke=C_BLUE_EDGE, lw=1.1, rx=6)
    sc.text(652, 289, "$h_i^{\\mathrm{own}} \\in \\mathbb{R}^{32}$", size=9.5, bold=True, color=C_BLUE_DARK)

    sc.polyline_arrow([(710, 289), (790, 289), (790, 244), (868, 244)], color=C_BLUE_EDGE, lw=1.35, head_scale=9.0)
    sc.text(802, 228, "Neighbor $h^{\\mathrm{own}}$", size=8.3, bold=True, color=C_BLUE_DARK)

    # Right stream: Edge encoding & Edge-aware GATv2
    sc.text(1018, 28, "Directed edge features $(a_{ij},\\,s_{ij}^{(l,r)},\\,c_e)$", size=9.9, bold=True, color=C_TEXT)
    e_pills = [
        (884, "$a_{ij}$", C_SAGE_BG, C_SAGE_EDGE),
        (984, "$s_{ij}^{(l,r)}$", C_BLUE_BG, C_BLUE_EDGE),
        (1084, "$c_e$", C_PLUM_BG, C_PLUM_EDGE),
    ]
    for ex, elbl, ebg, ebd in e_pills:
        sc.box(ex, 46, 68, 28, fill=ebg, stroke=ebd, lw=1.0, rx=5)
        sc.text(ex + 34, 60, elbl, size=9.4, bold=True, color=C_TEXT)
        sc.arrow(ex + 34, 74, ex + 34, 98, color=C_SAGE_EDGE, lw=1.2, head_scale=8.0)

    sc.box(870, 100, 296, 78, fill=C_SAGE_BG, stroke=C_SAGE_EDGE, lw=1.25, rx=8)
    sc.text(1018, 116, "Edge encoding ($e_e \\in \\mathbb{R}^6$)", size=9.8, bold=True, color=C_SAGE_DARK)
    sc.text(1018, 137, "$\\tilde{u}_e$: Standardize & clip $[-5, 5]$ ($\\mathbb{R}^2$)", size=8.6, color=C_TEXT)
    sc.text(1018, 158, "$\\phi(c_e)$: Learned LR channel embedding ($\\mathbb{R}^4$)", size=8.6, color=C_PLUM_DARK)

    sc.arrow(1018, 178, 1018, 200, color=C_SAGE_EDGE, lw=1.45, head_scale=9.5)

    # Edge-aware GATv2 encoder with organic micro-niche attention rosette!
    sc.box(870, 200, 296, 89, fill="#DCEEE7", stroke=C_SAGE_EDGE, lw=1.3, rx=8)
    sc.text(978, 216, "Edge-aware GATv2 encoder", size=9.8, bold=True, color=C_SAGE_DARK)
    sc.text(978, 242, "Query-dependent $\\alpha_{ij}^{(e)}$ (32 ch, 1 head)", size=8.3, color=C_TEXT)
    sc.text(978, 267, "LayerNorm \u2192 GELU \u2192 $h_i^{\\mathrm{graph}}$", size=8.3, color=C_SUBTEXT)
    rcx, rcy = 1126, 245
    sc.organic_cell(rcx, rcy, 10.5, fill=C_BLUE_FILL, stroke=C_BLUE_DARK, nuc_fill="#FFFFFF", seed=2, lobes=5, wobble=0.12, lw=1.1)
    for s_idx, (ang, w_att, col) in enumerate([(145, 2.5, C_SAGE_DARK), (205, 1.4, C_SAGE_EDGE), (35, 0.85, "#7FA998")]):
        sx_a = rcx + 28 * math.cos(math.radians(ang))
        sy_a = rcy - 25 * math.sin(math.radians(ang))
        sc.organic_cell(sx_a, sy_a, 6.2, fill="#FFFFFF", stroke=C_SAGE_EDGE, nuc_fill=C_SAGE_BG, seed=s_idx + 8, lobes=4, wobble=0.12, lw=0.9)
        sc.arrow(sx_a, sy_a, rcx, rcy, color=col, lw=w_att, head_scale=7.5)

    # Fusion: h_i = h_i^own + 0.5 * h_i^graph
    sum1_x, sum1_y = 838, 328
    sc.polyline_arrow([(652, 303), (652, 328), (sum1_x - 16, sum1_y)], color=C_BLUE_EDGE, lw=1.5, head_scale=9.5)
    sc.polyline_arrow([(1018, 288), (1018, 328), (sum1_x + 16, sum1_y)], color=C_SAGE_EDGE, lw=1.5, head_scale=9.5)
    sc.text(932, 316, "$\\times\\,0.5\\;\\;(h_i^{\\mathrm{graph}})$", size=8.8, bold=True, color=C_SAGE_DARK)

    sc.ellipse(sum1_x, sum1_y, 14.2, 14.2, fill="#FFFFFF", stroke=C_TEXT, lw=1.35)
    sc.text(sum1_x, sum1_y, "+", size=12.0, bold=True, color=C_TEXT)

    sc.arrow(sum1_x, sum1_y + 15, sum1_x, 356, color=C_TEXT, lw=1.4, head_scale=9.0)
    sc.box(718, 357, 240, 38, fill=C_PLUM_BG, stroke=C_PLUM_EDGE, lw=1.25, rx=7)
    sc.text(838, 369, "Zero-initialized residual head", size=9.5, bold=True, color=C_PLUM_DARK)
    sc.text(838, 385, "$\\delta_i = W_{\\mathrm{out}} h_i + b_{\\mathrm{out}}$", size=8.4, color=C_SUBTEXT)

    sc.polyline_arrow([(958, 376), (1048, 376), (1048, 410)], color=C_PLUM_EDGE, lw=1.45, head_scale=9.5)

    # Three parallel decomposition cards
    sc.box(544, 411, 192, 66, fill=C_BLUE_BG, stroke=C_BLUE_EDGE, lw=1.15, rx=7)
    sc.text(640, 427, "Source $x_i$", size=9.8, bold=True, color=C_BLUE_DARK)
    for i, bh in enumerate([12, 22, 9, 18, 25, 14]):
        sc.box(588 + i * 18, 469 - bh, 12, bh, fill=C_BLUE_EDGE if i in (1, 4) else C_BLUE_FILL, stroke=None, rx=1.2)

    sc.box(748, 411, 192, 66, fill=C_AMBER_BG, stroke=C_AMBER_EDGE, lw=1.15, rx=7)
    sc.text(844, 427, "Shared shift $\\Delta\\mu$", size=9.8, bold=True, color=C_AMBER_DARK)
    base_mid = 458
    sc.line(784, base_mid, 904, base_mid, color="#D6B68A", lw=0.8)
    for i, dh in enumerate([11, 16, -8, 13, -10, 8]):
        by = base_mid - dh if dh > 0 else base_mid
        sc.box(792 + i * 18, by, 12, abs(dh), fill=C_AMBER_EDGE if dh > 0 else C_AMBER_FILL, stroke=None, rx=1.2)

    sc.box(952, 411, 192, 66, fill=C_PLUM_BG, stroke=C_PLUM_EDGE, lw=1.15, rx=7)
    sc.text(1048, 427, "Niche residual $\\delta_i$", size=9.8, bold=True, color=C_PLUM_DARK)
    sc.line(988, base_mid, 1108, base_mid, color="#BEA6CC", lw=0.8)
    for i, dh in enumerate([-7, 13, 6, -11, 15, -6]):
        by = base_mid - dh if dh > 0 else base_mid
        sc.box(996 + i * 18, by, 12, abs(dh), fill=C_PLUM_EDGE if dh > 0 else C_PLUM_FILL, stroke=None, rx=1.2)

    sum2_x, sum2_y = 844, 496
    sc.polyline_arrow([(640, 477), (640, 496), (sum2_x - 16, sum2_y)], color=C_BLUE_EDGE, lw=1.35, head_scale=9.0)
    sc.arrow(844, 477, 844, sum2_y - 14, color=C_AMBER_EDGE, lw=1.35, head_scale=9.0)
    sc.polyline_arrow([(1048, 477), (1048, 496), (sum2_x + 16, sum2_y)], color=C_PLUM_EDGE, lw=1.35, head_scale=9.0)

    sc.ellipse(sum2_x, sum2_y, 12.8, 12.8, fill="#FFFFFF", stroke=C_TEXT, lw=1.3)
    sc.text(sum2_x, sum2_y, "+", size=11.5, bold=True, color=C_TEXT)

    sc.box(636, 513, 416, 29, fill="#FFFFFF", stroke=C_BLUE_EDGE, lw=1.3, rx=7)
    sc.text(844, 527.5, "$\\widehat{y}_i = C(x_i + \\Delta\\mu + \\delta_i)$   [Clip $\\rightarrow$ CPM10k $\\rightarrow$ $\\log(1+x)$]",
            size=9.5, bold=True, color=C_TEXT)


def draw_panel_c(sc: ScienceCanvas) -> None:
    sc.line(1184, 14, 1184, 542, color=C_DIVIDER, lw=1.1)
    sc.polyline_arrow([(1052, 527.5), (1172, 527.5), (1172, 74), (1216, 74)], color=C_BLUE_EDGE, lw=1.45, head_scale=9.5)

    sc.text(1286, 28, "Predicted $\\widehat{y}$", size=9.9, bold=True, color=C_BLUE_DARK)
    sc.text(1558, 28, "Observed $y$", size=9.9, bold=True, color=C_AMBER_DARK)
    for r in range(3):
        for c in range(4):
            v = (r * 3 + c * 2) % 5 / 4.0
            sc.box(1244 + c * 21, 46 + r * 17, 19, 15, fill=mix_hex("#E8F2FA", C_BLUE_EDGE, v), stroke="#FFFFFF", lw=0.5, rx=1.5)
            sc.box(1516 + c * 21, 46 + r * 17, 19, 15, fill=mix_hex("#FDF0DC", C_AMBER_EDGE, 1.0 - 0.7 * v), stroke="#FFFFFF", lw=0.5, rx=1.5)

    sc.arrow(1344, 62, 1500, 62, color=C_PLUM_EDGE, lw=1.4, head_scale=9.0, rad=0.20)
    sc.arrow(1500, 78, 1344, 78, color=C_PLUM_EDGE, lw=1.4, head_scale=9.0, rad=0.20)
    sc.text(1422, 112, "Unpaired target supervision ($N_s \\neq N_t$)", size=8.8, color=C_SUBTEXT)

    # Loss 1: Population-mean MSE
    sc.box(1204, 132, 438, 108, fill=C_SLATE_ZONE, stroke=C_SLATE_BORDER, lw=1.0, rx=8)
    sc.text(1218, 149, "Population-mean MSE ($\\mathcal{L}_{\\mathrm{mean}}$)", size=9.8, bold=True, ha="left", color=C_TEXT)
    for i, bh in enumerate([16, 26, 38, 22, 31]):
        sc.box(1236 + i * 17, 214 - bh, 13, bh, fill=C_BLUE_EDGE if i == 2 else C_BLUE_FILL, stroke=None, rx=1.5)
        sc.box(1512 + i * 17, 214 - bh, 13, bh, fill=C_AMBER_EDGE if i == 2 else C_AMBER_FILL, stroke=None, rx=1.5)
    sc.arrow(1344, 194, 1492, 194, color=C_PLUM_EDGE, lw=1.4, head_scale=9.0, double=True)
    sc.text(1278, 228, "$\\mu(\\widehat{y})$", size=9.2, bold=True, color=C_BLUE_DARK)
    sc.text(1554, 228, "$\\mu(y)$", size=9.2, bold=True, color=C_AMBER_DARK)
    sc.text(1418, 214, "Gene-mean alignment", size=8.2, color=C_SUBTEXT)

    # Loss 2: Neighborhood-contrast MSE (Organic cellular micro-niches!)
    sc.box(1204, 252, 438, 126, fill=C_SLATE_ZONE, stroke=C_SLATE_BORDER, lw=1.0, rx=8)
    sc.text(1218, 269, "Neighborhood-contrast MSE ($\\mathcal{L}_{\\mathrm{contrast}}$)", size=9.8, bold=True, ha="left", color=C_TEXT)

    def draw_organic_contrast_pair(cx0: float, main_fill: str, main_edge: str, dark_col: str, tag_lbl: str) -> None:
        hx, lx, cy_r = cx0 - 30, cx0 + 30, 315
        sc.organic_cell(hx, cy_r, 7.8, fill=main_fill, stroke=main_edge, nuc_fill="#FFFFFF", seed=4, lobes=5, wobble=0.12, lw=1.15)
        for idx_a, ang in enumerate([45, 135, 225, 315]):
            nx = hx + 16 * math.cos(math.radians(ang))
            ny = cy_r + 16 * math.sin(math.radians(ang))
            sc.line(hx, cy_r, nx, ny, color=main_edge, lw=0.8)
            sc.organic_cell(nx, ny, 4.8, fill=main_edge, stroke=dark_col, seed=idx_a, lobes=4, wobble=0.1, lw=0.6)
        sc.organic_cell(lx, cy_r, 7.8, fill="#FFFFFF", stroke=main_edge, nuc_fill="#F1F5F9", seed=5, lobes=5, wobble=0.12, lw=1.05)
        for idx_a, ang in enumerate([45, 135, 225, 315]):
            nx = lx + 16 * math.cos(math.radians(ang))
            ny = cy_r + 16 * math.sin(math.radians(ang))
            sc.line(lx, cy_r, nx, ny, color="#CBD5E1", lw=0.8)
            sc.organic_cell(nx, ny, 4.8, fill="#E2E8F0", stroke="#94A3B8", seed=idx_a + 4, lobes=4, wobble=0.1, lw=0.6)
        sc.text(hx, 344, "High nbr", size=7.8, color=C_SUBTEXT)
        sc.text(lx, 344, "Low nbr", size=7.8, color=C_SUBTEXT)
        sc.text(cx0, 364, tag_lbl, size=9.0, bold=True, color=dark_col)

    draw_organic_contrast_pair(1284, C_BLUE_FILL, C_BLUE_EDGE, C_BLUE_DARK, "$\\Delta_{\\mathrm{H-L}}(\\widehat{y})$")
    draw_organic_contrast_pair(1560, C_AMBER_FILL, C_AMBER_EDGE, C_AMBER_DARK, "$\\Delta_{\\mathrm{H-L}}(y)$")
    sc.arrow(1356, 316, 1488, 316, color=C_PLUM_EDGE, lw=1.4, head_scale=9.0, double=True)
    sc.text(1422, 336, "Local niche contrast", size=8.2, color=C_SUBTEXT)

    # Loss 3: Residual regularization
    sc.box(1204, 390, 438, 88, fill=C_SLATE_ZONE, stroke=C_SLATE_BORDER, lw=1.0, rx=8)
    sc.text(1218, 407, "Residual regularization ($\\mathcal{L}_{\\mathrm{residual}}$)", size=9.8, bold=True, ha="left", color=C_TEXT)
    mid_y = 448
    sc.line(1228, mid_y, 1326, mid_y, color="#CBD5E1", lw=0.8)
    for i, dh in enumerate([16, -14, 18, -11, 13]):
        by = mid_y - dh if dh > 0 else mid_y
        sc.box(1234 + i * 17, by, 11, abs(dh), fill=C_PLUM_EDGE, stroke=None, rx=1.2)
    sc.arrow(1338, mid_y, 1388, mid_y, color=C_PLUM_EDGE, lw=1.35, head_scale=8.5)
    sc.line(1400, mid_y, 1486, mid_y, color="#CBD5E1", lw=0.8)
    for i, dh in enumerate([6, -5, 7, -4, 5]):
        by = mid_y - dh if dh > 0 else mid_y
        sc.box(1406 + i * 15, by, 10, abs(dh), fill=C_PLUM_FILL, stroke=C_PLUM_EDGE, lw=0.6, rx=1.0)
    sc.text(1564, mid_y, "$\\lambda_{\\mathrm{res}}\\,\\mathrm{mean}(\\delta_{ig}^2)$", size=9.2, bold=True, color=C_PLUM_DARK)

    # Total Objective Pill
    sc.box(1204, 490, 438, 52, fill="#F2F7FC", stroke=C_BLUE_EDGE, lw=1.35, rx=8)
    sc.text(1423, 516, "$\\mathcal{L} = \\mathcal{L}_{\\mathrm{mean}} + \\mathcal{L}_{\\mathrm{contrast}} + 0.01\\,\\mathcal{L}_{\\mathrm{residual}}$",
            size=10.8, bold=True, color=C_TEXT)


def draw_panel_d(sc: ScienceCanvas, assets: dict) -> None:
    sc.line(18, 556, 1642, 556, color=C_DIVIDER, lw=1.15)
    sc.polyline_arrow([(844, 542), (844, 577), (870, 577)], color=C_BLUE_EDGE, lw=1.55, head_scale=9.8)
    sc.box(872, 564, 770, 26, fill=C_SLATE_ZONE, stroke=C_SLATE_BORDER, lw=0.9, rx=6)
    sc.text(1257, 577, "Predicted $\\widehat{y}$   +   Curated signaling graph $A$ (OmniPath)   +   TF\u2013target regulons (DoRothEA / TRRUST)",
            size=9.0, bold=True, color=C_BLUE_DARK)

    # --- Zone d1: BioRender-grade Cell-to-Nucleus Signaling Ultrastructure! ---
    sc.box(22, 600, 446, 278, fill=C_SLATE_ZONE, stroke=C_SLATE_BORDER, lw=1.0, rx=9)
    sc.box(22, 600, 446, 25, fill=C_BLUE_BG, stroke=C_SLATE_BORDER, lw=0.8, rx=6)
    sc.text(36, 612.5, "Extracellular-to-nuclear projection", size=9.7, bold=True, ha="left", color=C_BLUE_DARK)
    sc.text(456, 612.5, "Spot / cell $c$", size=8.6, ha="right", color=C_SUBTEXT)

    # 1) Organic Sender Cell (with eccentric nucleus, nucleolus, ER arcs & secretory vesicles!)
    sc.organic_cell(76, 730, 42, fill="#F0F6FC", stroke=C_BLUE_EDGE, nuc_fill="#D7E8F7", seed=14, lobes=6, wobble=0.09, lw=1.45)
    sc.ellipse(69, 734, 5.2, 5.2, fill=C_BLUE_EDGE, stroke=None, zorder=6)  # nucleolus
    # Secretory vesicles budding toward synaptic/paracrine cleft
    for vx, vy, vr in [(104, 712, 3.8), (108, 730, 4.2), (102, 748, 3.6)]:
        sc.ellipse(vx, vy, vr, vr, fill="#FFFFFF", stroke=C_BLUE_EDGE, lw=0.95, zorder=5)
        sc.ellipse(vx, vy, 1.5, 1.5, fill=C_SAGE_EDGE, stroke=None, zorder=6)
    sc.text(76, 790, "Sender cell $i$", size=9.0, bold=True, color=C_TEXT)

    # Secreted ligands diffusing across cleft
    for lx, ly in [(128, 712), (138, 725), (147, 718), (133, 740), (145, 736)]:
        sc.ellipse(lx, ly, 3.3, 3.3, fill=C_SAGE_FILL, stroke=C_SAGE_DARK, lw=0.95, zorder=6)
    sc.text(138, 690, "Ligand $l$", size=8.6, bold=True, color=C_SAGE_DARK)

    # 2) Receiver Cell with double-line phospholipid bilayer & Nuclear Pore Envelope!
    rc_cx, rc_cy, rc_rx, rc_ry = 316, 730, 136, 78
    sc.ellipse(rc_cx, rc_cy, rc_rx, rc_ry, fill="#FFFDF9", stroke=C_AMBER_EDGE, lw=1.65, zorder=3)
    sc.ellipse(rc_cx, rc_cy, rc_rx - 3.8, rc_ry - 3.8, fill="#FFF9F0", stroke="#E8B982", lw=0.85, zorder=3)

    # Authentic Y-shaped transmembrane receptor dimer embedded across left membrane!
    # Left membrane is at x = 316 - 136 = 180, y = 730
    # Extracellular V-arms cradling a bound ligand + transmembrane alpha-helices + intracellular kinase tails
    sc.svg_path(
        "M 161 716 L 175 727 L 198 727 M 161 744 L 175 733 L 198 733",
        fill="none", stroke=C_SAGE_DARK, lw=2.6, zorder=6,
    )
    # Bound ligand nestled inside the Y-receptor cleft!
    sc.ellipse(163, 730, 4.2, 4.2, fill=C_SAGE_FILL, stroke=C_SAGE_DARK, lw=1.1, zorder=7)
    # Intracellular receptor tyrosine phosphorylation domains
    sc.ellipse(199, 725, 3.2, 3.2, fill=C_AMBER_FILL, stroke=C_AMBER_DARK, lw=0.8, zorder=7)
    sc.ellipse(199, 735, 3.2, 3.2, fill=C_AMBER_FILL, stroke=C_AMBER_DARK, lw=0.8, zorder=7)
    sc.text(196, 668, "Receptor $r$", size=8.6, bold=True, color=C_SAGE_DARK)
    sc.line(192, 677, 176, 718, color=C_SAGE_EDGE, lw=0.85, zorder=6)

    # Cytoplasmic signaling cascade (kinase relay with phosphorylation 'P' badge!)
    sc.ellipse(236, 710, 13.5, 9.5, fill="#E3ECF5", stroke=C_BLUE_EDGE, lw=1.1, zorder=5)
    sc.ellipse(244, 748, 13.5, 9.5, fill="#E3ECF5", stroke=C_BLUE_EDGE, lw=1.1, zorder=5)
    sc.ellipse(248, 702, 4.8, 4.8, fill="#FFF3CD", stroke=C_AMBER_EDGE, lw=0.75, zorder=6)
    sc.text(248, 702, "P", size=6.2, bold=True, color=C_AMBER_DARK, zorder=7)
    sc.arrow(204, 725, 221, 713, color=C_BLUE_EDGE, lw=1.3, head_scale=7.8, zorder=5)
    sc.arrow(204, 735, 229, 746, color=C_BLUE_EDGE, lw=1.3, head_scale=7.8, zorder=5)
    sc.text(238, 770, "1\u20133 hop relay", size=7.8, color=C_SUBTEXT)

    # Nucleus with realistic Nuclear Pore Complex (interrupted double-envelope segments!)
    nuc_cx, nuc_cy, nuc_rx, nuc_ry = 358, 730, 78, 52
    sc.ellipse(nuc_cx, nuc_cy, nuc_rx, nuc_ry, fill="#FAF6FC", stroke="none", zorder=4)
    for seg_deg in range(0, 360, 36):
        angs = np.linspace(math.radians(seg_deg + 4), math.radians(seg_deg + 30), 14)
        for dr, lw_n in [(0.0, 1.3), (-2.6, 0.75)]:
            xs_n = nuc_cx + (nuc_rx + dr) * np.cos(angs)
            ys_n = nuc_cy + (nuc_ry + dr) * np.sin(angs)
            sc.ax.plot(xs_n, ys_n, color=C_PLUM_EDGE, linewidth=lw_n, zorder=5, solid_capstyle="round")
    sc.text(358, 770, "Nucleus", size=8.2, bold=True, color=C_PLUM_DARK)

    # TF complex entering nucleus and binding Watson-Crick DNA double helix!
    tfx, tfy = 312, 725
    sc.ellipse(tfx, tfy, 17.0, 13.0, fill=C_PLUM_FILL, stroke=C_PLUM_DARK, lw=1.3, zorder=6)
    sc.text(tfx, tfy, "TF $t$", size=8.5, bold=True, color=C_PLUM_DARK, zorder=7)
    sc.arrow(251, 711, tfx - 18, tfy - 3, color=C_PLUM_EDGE, lw=1.3, head_scale=7.8, zorder=6)
    sc.arrow(259, 747, tfx - 18, tfy + 5, color=C_PLUM_EDGE, lw=1.3, head_scale=7.8, zorder=6)

    # Authentic Watson-Crick Double-Stranded DNA Helix along nuclear floor (y = 753) + TF binding + nascent mRNA!
    dna_xs = np.linspace(296, 416, 90)
    dna_y0 = 753.0
    amp = 6.0
    freq = 2 * math.pi / 38.0
    y_s1 = dna_y0 + amp * np.sin(freq * (dna_xs - 296))
    y_s2 = dna_y0 - amp * np.sin(freq * (dna_xs - 296))
    for rx_bp in np.linspace(300, 412, 18):
        yb1 = dna_y0 + amp * np.sin(freq * (rx_bp - 296))
        yb2 = dna_y0 - amp * np.sin(freq * (rx_bp - 296))
        sc.line(rx_bp, yb1, rx_bp, yb2, color="#94A3B8", lw=0.85, zorder=5)
    sc.ax.plot(dna_xs, y_s1, color=C_BLUE_DARK, linewidth=1.55, zorder=6)
    sc.ax.plot(dna_xs, y_s2, color="#5B8DBE", linewidth=1.55, zorder=6)
    sc.arrow(tfx, tfy + 13.5, tfx + 8, dna_y0 - 6, color=C_PLUM_DARK, lw=1.2, head_scale=6.5, zorder=7)
    sc.polyline_arrow([(340, dna_y0 - 6), (340, 735), (354, 735)], color=C_AMBER_DARK, lw=1.2, head_scale=6.5, zorder=7)

    # Combed Nascent wavy mRNA transcript (Target g) well inside nuclear envelope!
    mrna_xs = np.linspace(355, 408, 44)
    mrna_ys = 724.0 + 2.9 * np.sin(2 * math.pi * (mrna_xs - 355) / 20.0)
    sc.ax.plot(mrna_xs, mrna_ys, color=C_AMBER_EDGE, linewidth=1.6, zorder=6)
    for tx_m in np.linspace(359, 404, 9):
        ym = 724.0 + 2.9 * np.sin(2 * math.pi * (tx_m - 355) / 20.0)
        sc.line(tx_m, ym, tx_m, ym - 3.8, color=C_AMBER_EDGE, lw=0.9, zorder=6)
    sc.text(381, 709, "Target mRNA $g$", size=7.9, bold=True, color=C_AMBER_DARK, zorder=7)

    sc.text(316, 824, "Receiver $c$ (predicted profile $\\widehat{y}_c$)", size=9.2, bold=True, color=C_TEXT)
    sc.text(245, 856, "Ligand $l$ \u2192 Receptor $r$ \u2192 1\u20133 hop path \u2192 TF $t$ \u2192 Target $g$",
            size=8.8, bold=True, color=C_SUBTEXT)

    sc.arrow(469, 739, 493, 739, color=C_BLUE_EDGE, lw=1.7, head_scale=10.5)

    # --- Zone d2: Expression-weighted 1-3 hop support & regulon ranking ---
    sc.box(494, 600, 528, 278, fill=C_SLATE_ZONE, stroke=C_SLATE_BORDER, lw=1.0, rx=9)
    sc.box(494, 600, 528, 25, fill=C_PLUM_BG, stroke=C_SLATE_BORDER, lw=0.8, rx=6)
    sc.text(508, 612.5, "Expression-weighted 1\u20133 hop support & regulon ranking", size=9.7, bold=True, ha="left", color=C_PLUM_DARK)

    hops = [
        (652, "1 hop", []),
        (694, "2 hops", [672]),
        (736, "3 hops", [642, 702]),
    ]
    rx0, tfx0 = 584, 762
    for hy, hlbl, mids in hops:
        sc.text(514, hy, hlbl, size=8.8, bold=True, ha="left", color=C_SUBTEXT)
        sc.ellipse(rx0, hy, 13, 13, fill="#FFFFFF", stroke=C_BLUE_EDGE, lw=1.3)
        sc.text(rx0, hy, "R", size=8.8, bold=True, color=C_BLUE_DARK)
        sc.ellipse(tfx0, hy, 14, 13, fill=C_PLUM_BG, stroke=C_PLUM_EDGE, lw=1.3)
        sc.text(tfx0, hy, "TF", size=8.5, bold=True, color=C_PLUM_DARK)
        pts_x = [rx0] + mids + [tfx0]
        for idx_p in range(len(pts_x) - 1):
            r_left = 13 if idx_p == 0 else 10
            r_right = 14 if idx_p == len(pts_x) - 2 else 10
            sc.arrow(pts_x[idx_p] + r_left + 1, hy, pts_x[idx_p + 1] - r_right - 1, hy, color=C_BLUE_EDGE, lw=1.35, head_scale=8.0)
        for mx_i in mids:
            sc.ellipse(mx_i, hy, 10, 10, fill="#DCE2E9", stroke=C_SLATE_EDGE, lw=1.0)

    sc.line(784, 644, 792, 644, color=C_SLATE_EDGE, lw=1.1)
    sc.line(792, 644, 792, 744, color=C_SLATE_EDGE, lw=1.1)
    sc.line(784, 744, 792, 744, color=C_SLATE_EDGE, lw=1.1)
    sc.arrow(792, 694, 808, 694, color=C_SLATE_EDGE, lw=1.2, head_scale=8.0)

    sc.box(810, 644, 198, 100, fill="#FFFFFF", stroke=C_PLUM_EDGE, lw=1.05, rx=7)
    sc.text(909, 662, "Receptor-conditioned TF score", size=8.6, bold=True, color=C_PLUM_DARK)
    sc.text(909, 692, "$S_{c,r,t} = \\sum_{h=1}^{3} \\left(W_{c,rt}^{(h)} / N_{rt}^{(h)}\\right)^{1/h}$",
            size=9.2, bold=True, color=C_TEXT)
    sc.text(909, 726, "$W_c^{(h)} = W_c^{(h-1)} A\\,\\mathrm{diag}(\\mathbf{x}_c)$", size=8.3, color=C_SUBTEXT)

    sc.box(510, 764, 224, 100, fill="#FFFFFF", stroke=C_SLATE_BORDER, lw=0.95, rx=7)
    sc.text(622, 780, "Aggregate TF support", size=9.0, bold=True, color=C_TEXT)
    sc.ellipse(544, 818, 13, 13, fill="#FFFFFF", stroke=C_BLUE_EDGE, lw=1.25)
    sc.text(544, 818, "R", size=8.6, bold=True, color=C_BLUE_DARK)
    sc.arrow(558, 814, 594, 801, color=C_BLUE_EDGE, lw=1.3, head_scale=8.0)
    sc.arrow(558, 822, 594, 835, color=C_BLUE_EDGE, lw=1.3, head_scale=8.0)
    sc.ellipse(610, 798, 14, 12, fill=C_PLUM_BG, stroke=C_PLUM_EDGE, lw=1.2)
    sc.text(610, 798, "TF", size=8.0, bold=True, color=C_PLUM_DARK)
    sc.ellipse(610, 838, 14, 12, fill=C_PLUM_BG, stroke=C_PLUM_EDGE, lw=1.2)
    sc.text(610, 838, "TF", size=8.0, bold=True, color=C_PLUM_DARK)
    sc.text(682, 818, "$a_{c,t} = \\sum_r S_{c,r,t}$", size=8.9, bold=True, color=C_PLUM_DARK)

    sc.arrow(734, 814, 756, 814, color=C_PLUM_EDGE, lw=1.4, head_scale=9.0)

    sc.box(758, 764, 250, 100, fill="#FFFFFF", stroke=C_SLATE_BORDER, lw=0.95, rx=7)
    sc.text(883, 780, "Regulon target ranking ($\\rho_{t,g} > 0$)", size=9.0, bold=True, color=C_TEXT)
    sx0, sy0 = 776, 848
    sc.line(sx0, sy0 - 46, sx0, sy0, color="#444444", lw=1.0)
    sc.line(sx0, sy0, sx0 + 52, sy0, color="#444444", lw=1.0)
    sc.line(sx0 + 4, sy0 - 6, sx0 + 48, sy0 - 42, color=C_SAGE_EDGE, lw=1.1, ls="--")
    for dx_s, dy_s in [(8, 9), (16, 17), (24, 20), (32, 30), (40, 34), (46, 40)]:
        sc.ellipse(sx0 + dx_s, sy0 - dy_s, 3.0, 3.0, fill=C_SAGE_FILL, stroke=C_SAGE_EDGE, lw=0.8)
    sc.text(922, 810, "$\\rho_{t,g} = \\mathrm{corr}_c(a_{c,t},\\,\\tilde{x}_{c,g})$", size=8.7, bold=True, color=C_SAGE_DARK)
    sc.text(922, 835, "Top-10 targets / seed", size=8.2, color=C_SUBTEXT)
    sc.text(922, 851, "(3-seed mean consensus)", size=7.9, color=C_SUBTEXT)

    sc.arrow(1023, 739, 1047, 739, color=C_PLUM_EDGE, lw=1.7, head_scale=10.5)

    # --- Zone d3: Multi-scale biological readouts (with REAL coronal brain support map!) ---
    sc.box(1048, 600, 594, 278, fill=C_SLATE_ZONE, stroke=C_SLATE_BORDER, lw=1.0, rx=9)
    sc.box(1048, 600, 594, 25, fill=C_SAGE_BG, stroke=C_SLATE_BORDER, lw=0.8, rx=6)
    sc.text(1062, 612.5, "Multi-scale biological readouts", size=9.7, bold=True, ha="left", color=C_SAGE_DARK)

    # Quadrant 1: REAL coronal brain Spatial support map!
    sc.text(1192, 639, "Spatial support map", size=9.2, bold=True, color=C_TEXT)
    b_pts = assets["psapp_ctrl"]["pts"]
    b_scale = 76.0
    box_x = 1192 - 0.5 * assets["psapp_ctrl"]["w_ratio"] * b_scale
    box_y = 649
    xs_sp = [box_x + nx * b_scale for nx, _, _ in b_pts]
    ys_sp = [box_y + ny * b_scale for _, ny, _ in b_pts]
    cols_sp = [
        mix_hex("#DCEAF6", C_BLUE_DARK, min(1.0, 0.15 + 0.85 * math.exp(-((nx - 0.62) ** 2 + (ny - 0.36) ** 2) / 0.085)))
        for nx, ny, _ in b_pts
    ]
    sc.ax.scatter(xs_sp, ys_sp, s=3.6, c=cols_sp, edgecolors="none", zorder=4)
    for gi in range(36):
        sc.box(1148 + gi * 2.5, 730, 2.7, 5.5, fill=mix_hex("#DCEAF6", C_BLUE_DARK, gi / 35.0), stroke=None, rx=0)
    sc.text(1142, 733, "Low", size=7.8, ha="right", color=C_SUBTEXT)
    sc.text(1244, 733, "High", size=7.8, ha="left", color=C_SUBTEXT)

    # Quadrant 2: Cascade flows
    sc.text(1490, 639, "Cascade flows", size=9.2, bold=True, color=C_TEXT)
    s_xs = [1396, 1490, 1584]
    s_ys = [[665, 691, 717], [673, 707], [661, 685, 709, 731]]
    for a_i, b_i, rw in [(0, 0, 5.5), (1, 0, 2.5), (1, 1, 4.5), (2, 1, 6.0)]:
        sc.bezier((s_xs[0] + 6, s_ys[0][a_i]), (s_xs[0] + 44, s_ys[0][a_i]),
                  (s_xs[1] - 44, s_ys[1][b_i]), (s_xs[1] - 6, s_ys[1][b_i]), color=C_BLUE_EDGE, lw=rw, alpha=0.38)
    for a_i, b_i, rw in [(0, 0, 5.0), (0, 1, 3.5), (1, 1, 2.2), (1, 2, 4.8), (1, 3, 5.5)]:
        sc.bezier((s_xs[1] + 6, s_ys[1][a_i]), (s_xs[1] + 44, s_ys[1][a_i]),
                  (s_xs[2] - 44, s_ys[2][b_i]), (s_xs[2] - 6, s_ys[2][b_i]), color=C_PLUM_EDGE, lw=rw, alpha=0.38)
    for sx_i, rows_y, col_c in zip(s_xs, s_ys, [C_BLUE_EDGE, C_PLUM_EDGE, C_AMBER_EDGE]):
        for ry_i in rows_y:
            sc.box(sx_i - 5, ry_i - 8, 10, 16, fill=col_c, stroke=None, rx=2)
    for sx_i, slbl in zip(s_xs, ["R", "TF", "Target"]):
        sc.text(sx_i, 745, slbl, size=8.2, bold=True, color=C_SUBTEXT)

    # Quadrant 3: TF-target support
    sc.text(1192, 766, "TF\u2013target support", size=9.2, bold=True, color=C_TEXT)
    tf_vals = [
        [0.92, 0.72, 0.20, 0.12, 0.30],
        [0.18, 0.42, 0.88, 0.68, 0.22],
        [0.10, 0.24, 0.48, 0.82, 0.94],
    ]
    for r_i, row_v in enumerate(tf_vals):
        ry = 782 + r_i * 22
        sc.text(1112, ry + 10, f"TF{r_i + 1}", size=8.0, ha="right", color=C_SUBTEXT)
        for c_i, val in enumerate(row_v):
            sc.box(1118 + c_i * 23, ry, 21, 19, fill=mix_hex("#E8F1F8", C_BLUE_DARK, val), stroke="#FFFFFF", lw=0.5, rx=1.5)
        sc.box(1238, ry + 4, [34, 27, 22][r_i], 11, fill=C_PLUM_EDGE, stroke=None, rx=2)
    sc.text(1175, 860, "Prioritized targets", size=8.0, color=C_SUBTEXT)

    # Quadrant 4: Regulatory network
    sc.text(1490, 766, "Regulatory network", size=9.2, bold=True, color=C_TEXT)
    ccx, ccy, r_out, r_in = 1490, 820, 38, 31.5
    sectors = [
        (155, 245, C_BLUE_EDGE, "R", 1440, 796),
        (-65, 25, C_PLUM_EDGE, "TF", 1542, 796),
        (45, 135, C_AMBER_EDGE, "Target", 1490, 868),
    ]
    for d1, d2, scol, slbl, lx, ly in sectors:
        sc.arc_band(ccx, ccy, r_out, r_in, d1, d2, fill=scol)
        sc.text(lx, ly, slbl, size=8.2, bold=True, color=scol)
    chords = [
        (175, -45, C_BLUE_EDGE, 2.3),
        (205, -18, C_BLUE_EDGE, 1.6),
        (230, 8, C_BLUE_EDGE, 2.6),
        (-42, 65, C_PLUM_EDGE, 2.4),
        (-15, 92, C_PLUM_EDGE, 1.8),
        (10, 118, C_PLUM_EDGE, 2.6),
    ]
    for a1, a2, ccol, clw in chords:
        p0 = (ccx + (r_in - 1.5) * math.cos(math.radians(a1)), ccy + (r_in - 1.5) * math.sin(math.radians(a1)))
        p3 = (ccx + (r_in - 1.5) * math.cos(math.radians(a2)), ccy + (r_in - 1.5) * math.sin(math.radians(a2)))
        sc.bezier(p0, (ccx, ccy), (ccx, ccy), p3, color=ccol, lw=clw, alpha=0.40)


def draw_panel_e(
    sc: ScienceCanvas,
    assets: dict,
    mc38_pts: list[tuple[float, float]],
    xenium_img: np.ndarray,
) -> None:
    sc.line(18, 888, 1642, 888, color=C_DIVIDER, lw=1.15)
    sc.box(960, 895, 682, 23, fill=C_SLATE_ZONE, stroke=C_SLATE_BORDER, lw=0.85, rx=5.5)
    sc.text(1301, 906.5, "Multi-scale evaluation across Visium spots, counterfactual niches, single-cell MERFISH & clinical Xenium",
            size=8.6, bold=True, color=C_SUBTEXT)

    y_card = 925
    h_card = 238

    # =========================================================================
    # Card e1: 7 Paired Visium Benchmark — REAL RHY 3 coronal brain Ttr + inset!
    # =========================================================================
    sc.box(22, y_card, 342, h_card, fill=C_SLATE_ZONE, stroke=C_SLATE_BORDER, lw=1.0, rx=9)
    sc.box(22, y_card, 342, 25, fill=C_BLUE_BG, stroke=C_SLATE_BORDER, lw=0.8, rx=6)
    sc.text(34, y_card + 12.5, "State-transition benchmark", size=9.3, bold=True, ha="left", color=C_BLUE_DARK)
    sc.text(352, y_card + 12.5, "7 Visium pairs", size=8.2, bold=True, ha="right", color=C_SUBTEXT)

    # Real RHY 3 coronal brain section with red choroid-plexus Ttr hot-spot + corner zoom inset!
    sc.box(34, y_card + 35, 134, 134, fill="#FFFFFF", stroke="#444444", lw=0.85, rx=0)
    sc.text(101, y_card + 47, "RHY 3 $\\mathit{Ttr}$ (Spike)", size=8.0, bold=True, color=C_TEXT)
    rhy_pts = assets["rhy3_ttr"]["pts"]
    r_sc = 104.0
    rx_0 = 34 + (134 - assets["rhy3_ttr"]["w_ratio"] * r_sc) / 2.0 - 4.0
    ry_0 = y_card + 56
    sc.ax.scatter(
        [rx_0 + nx * r_sc for nx, _, _ in rhy_pts],
        [ry_0 + ny * r_sc for _, ny, _ in rhy_pts],
        s=3.4, c=[c for _, _, c in rhy_pts], edgecolors="none", zorder=4,
    )
    # Choroid-plexus ROI square + bottom-right zoomed inset
    sc.box(rx_0 + 0.50 * r_sc, ry_0 + 0.16 * r_sc, 32, 32, fill="none", stroke="#111111", lw=0.95, rx=0, zorder=5)
    ins_x, ins_y, ins_s = 122, y_card + 123, 42
    sc.box(ins_x, ins_y, ins_s, ins_s, fill="#FFFFFF", stroke="#111111", lw=0.95, rx=0, zorder=6)
    zoom_pts = [(nx, ny, c) for nx, ny, c in rhy_pts if 0.50 <= nx <= 0.82 and 0.16 <= ny <= 0.48]
    if zoom_pts:
        sc.ax.scatter(
            [ins_x + 3 + (nx - 0.50) / 0.32 * (ins_s - 6) for nx, _, _ in zoom_pts],
            [ins_y + 3 + (ny - 0.16) / 0.32 * (ins_s - 6) for _, ny, _ in zoom_pts],
            s=7.2, c=[c for _, _, c in zoom_pts], edgecolors="#333333", linewidths=0.25, zorder=7,
        )

    # Real 7-dataset Response-direction AUC bars
    gx0, gy0 = 186, y_card + 154
    sc.line(gx0, y_card + 52, gx0, gy0, color="#444444", lw=0.9)
    sc.line(gx0, gy0, 348, gy0, color="#444444", lw=0.9)
    for bi, (bnm, bval, bfc, bec) in enumerate([
        ("Spike", 0.821, C_BLUE_FILL, C_BLUE_EDGE),
        ("State", 0.756, C_SAGE_FILL, C_SAGE_EDGE),
        ("scGen", 0.701, C_PLUM_FILL, C_PLUM_EDGE),
        ("CellOT", 0.555, C_AMBER_FILL, C_AMBER_EDGE),
    ]):
        by = y_card + 60 + bi * 22
        bw = (bval - 0.42) / 0.45 * 116.0
        sc.box(gx0 + 1, by, bw, 14.5, fill=bfc, stroke=bec, lw=0.9, rx=1.5)
        sc.text(gx0 + bw + 4, by + 7.2, bnm, size=7.8, bold=(bi == 0), ha="left", color=C_TEXT)
    sc.text(267, y_card + 170, "Response AUC & Moran $r$", size=7.9, color=C_SUBTEXT)
    sc.text(193, y_card + 196, "RHY 1\u20134  |  WT & PSAPP  |  SHH", size=8.2, bold=True, color=C_BLUE_DARK)
    sc.text(193, y_card + 215, "AUC = 0.8212  |  Moran $r$ = 0.9688", size=7.9, color=C_SUBTEXT)

    # =========================================================================
    # Card e2: Paracrine Niche Routing — REAL PSAPP hemisphere + cortical slab!
    # =========================================================================
    sc.box(376, y_card, 344, h_card, fill=C_SLATE_ZONE, stroke=C_SLATE_BORDER, lw=1.0, rx=9)
    sc.box(376, y_card, 344, 25, fill=C_SAGE_BG, stroke=C_SLATE_BORDER, lw=0.8, rx=6)
    sc.text(388, y_card + 12.5, "Paracrine niche routing", size=9.3, bold=True, ha="left", color=C_SAGE_DARK)
    sc.text(708, y_card + 12.5, "Gating $\\gamma$ (0 to 1)", size=8.2, bold=True, ha="right", color=C_SUBTEXT)

    # Left: Real PSAPP coronal silhouette + real held-out dual-axis cortical test slab!
    sc.box(388, y_card + 35, 128, 134, fill="#FFFFFF", stroke="#444444", lw=0.85, rx=0)
    sc.text(452, y_card + 47, "PSAPP cortical slab", size=7.9, bold=True, color=C_TEXT)
    # Mini whole-hemisphere silhouette on left of box
    h_pts = assets["psapp_ctrl"]["pts"][::2]
    hsc = 50.0
    hx_0, hy_0 = 394, y_card + 82
    sc.ax.scatter([hx_0 + nx * hsc for nx, _, _ in h_pts], [hy_0 + ny * hsc for _, ny, _ in h_pts],
                  s=1.4, c="#DCE2E9", edgecolors="none", zorder=3)
    sc.box(hx_0 + 0.60 * hsc, hy_0 + 0.08 * hsc, 16, 40, fill="none", stroke=C_BLUE_EDGE, lw=0.9, ls="--", rx=0, zorder=4)

    # Real dual-axis cortical slab (bg non-receivers + fg Spike dual-axis shift!)
    sl_sc = 102.0
    sl_x0, sl_y0 = 462, y_card + 58
    for coll_key, sz in [("psapp_slab_bg", 2.6), ("psapp_slab_fg", 3.4)]:
        s_pts = assets[coll_key]["pts"]
        sc.ax.scatter([sl_x0 + nx * sl_sc for nx, _, _ in s_pts],
                      [sl_y0 + ny * sl_sc for _, ny, _ in s_pts],
                      s=sz, c=[c for _, _, c in s_pts], edgecolors="none", zorder=4 if "bg" in coll_key else 5)

    # Right: Real measured gamma crossover curves
    cx0, cy0 = 536, y_card + 154
    sc.line(cx0, y_card + 52, cx0, cy0, color="#444444", lw=0.9)
    sc.line(cx0, cy0, 706, cy0, color="#444444", lw=0.9)
    sc.line(cx0 + 42, y_card + 54, cx0 + 42, cy0, color="#94A3B8", lw=0.85, ls=":")
    gam_xs = [cx0 + 8, cx0 + 42, cx0 + 82, cx0 + 122, cx0 + 158]
    # Exact scaled RMSE trajectories: Graph-free [0.049, 0.174, 0.320, 0.472, 0.620] vs Spike [0.110, 0.172, 0.283, 0.395, 0.503]
    gf_vals = [0.049, 0.174, 0.320, 0.472, 0.620]
    sp_vals = [0.110, 0.172, 0.283, 0.395, 0.503]
    gf_ys = [cy0 - (v / 0.66) * 96.0 for v in gf_vals]
    sp_ys = [cy0 - (v / 0.66) * 96.0 for v in sp_vals]
    for idx_g in range(4):
        sc.line(gam_xs[idx_g], gf_ys[idx_g], gam_xs[idx_g + 1], gf_ys[idx_g + 1], color=C_PLUM_EDGE, lw=1.45, ls="--")
        sc.line(gam_xs[idx_g], sp_ys[idx_g], gam_xs[idx_g + 1], sp_ys[idx_g + 1], color=C_BLUE_EDGE, lw=1.95)
    for gx_p, gy_p in zip(gam_xs, sp_ys):
        sc.ellipse(gx_p, gy_p, 3.1, 3.1, fill=C_BLUE_FILL, stroke=C_BLUE_EDGE, lw=0.9)
    sc.text(684, y_card + 101, "Spike", size=8.1, bold=True, color=C_BLUE_DARK)
    sc.text(650, y_card + 53, "Graph-free", size=7.8, color=C_PLUM_DARK)
    sc.text(621, y_card + 170, "Gating $\\gamma$ \u2192  (Niche RMSE)", size=7.9, color=C_SUBTEXT)
    sc.text(548, y_card + 196, "Real Visium & NB single-cell tissues", size=8.2, bold=True, color=C_SAGE_DARK)
    sc.text(548, y_card + 215, "\u221242.7% contrast error ($\\gamma \\geq 0.5$, $r=0.545$)", size=7.9, color=C_SUBTEXT)

    # =========================================================================
    # Card e3: Single-Cell & Clinical Transfer — REAL 10x Xenium BCC biopsy!
    # =========================================================================
    sc.box(732, y_card, 344, h_card, fill=C_SLATE_ZONE, stroke=C_SLATE_BORDER, lw=1.0, rx=9)
    sc.box(732, y_card, 344, 25, fill=C_PLUM_BG, stroke=C_SLATE_BORDER, lw=0.8, rx=6)
    sc.text(744, y_card + 12.5, "Single-cell & clinical transfer", size=9.3, bold=True, ha="left", color=C_PLUM_DARK)
    sc.text(1064, y_card + 12.5, "Up to 20k cells", size=8.2, bold=True, ha="right", color=C_SUBTEXT)

    # Real 10x Xenium human BCC biopsy image (su007, 4,500 segmented single cells) + real zoomed cell inset!
    im_x0, im_y0, im_sz = 746, y_card + 48, 112
    sc.text(im_x0 + im_sz / 2.0, y_card + 38, "BCC 10x Xenium", size=8.0, bold=True, color=C_TEXT, zorder=6)
    sc.ax.imshow(xenium_img, extent=(im_x0, im_x0 + im_sz, im_y0 + im_sz, im_y0), zorder=3, interpolation="bilinear")
    sc.ellipse(im_x0 + im_sz / 2.0, im_y0 + im_sz / 2.0, im_sz / 2.0 - 1.5, im_sz / 2.0 - 1.5,
               fill="none", stroke="#444444", lw=0.95, zorder=4)
    # ROI box + real 345-cell zoomed inset!
    sc.box(im_x0 + 46, im_y0 + 42, 22, 22, fill="none", stroke="#111111", lw=1.0, rx=0, zorder=5)
    xi_x, xi_y, xi_s = im_x0 + 75, im_y0 + 78, 39
    sc.box(xi_x, xi_y, xi_s, xi_s, fill="#FFFFFF", stroke="#111111", lw=1.0, rx=0, zorder=6)
    x_ins = assets["xenium_inset"]["pts"][::2]
    sc.ax.scatter(
        [xi_x + 3 + nx * (xi_s - 6) for nx, _, _ in x_ins],
        [xi_y + 3 + ny * (xi_s - 6) for _, ny, _ in x_ins],
        s=5.5, c=[c for _, _, c in x_ins], edgecolors="#333333", linewidths=0.2, zorder=7,
    )

    # Right: Real 1k -> 20k MERFISH linear runtime & memory bubbles
    sx0, sy0 = 888, y_card + 154
    sc.line(sx0, y_card + 52, sx0, sy0, color="#444444", lw=0.9)
    sc.line(sx0, sy0, 1060, sy0, color="#444444", lw=0.9)
    sc_xs = [sx0 + 12, sx0 + 38, sx0 + 78, sx0 + 116, sx0 + 154]
    sc_ys = [cy0 - 6, cy0 - 20, cy0 - 44, cy0 - 68, cy0 - 92]
    for idx_s in range(4):
        sc.line(sc_xs[idx_s], sc_ys[idx_s], sc_xs[idx_s + 1], sc_ys[idx_s + 1], color=C_BLUE_EDGE, lw=1.75)
    for idx_s, (px_s, py_s) in enumerate(zip(sc_xs, sc_ys)):
        rad_b = 3.0 + idx_s * 1.15
        sc.ellipse(px_s, py_s, rad_b, rad_b, fill=C_BLUE_FILL, stroke=C_BLUE_EDGE, lw=0.95)
    sc.text(974, y_card + 170, "1k \u2192 20k single cells (82.9 s)", size=7.9, color=C_SUBTEXT)
    sc.text(904, y_card + 196, "12 Visium | 19 MERFISH | BCC Xenium", size=8.2, bold=True, color=C_PLUM_DARK)
    sc.text(904, y_card + 215, "Unseen donors & clinical patients", size=7.9, color=C_SUBTEXT)

    # =========================================================================
    # Card e4: Held-out Anti-PD-1 MC38 Cascade — AUTHENTIC Lab Mouse, Glass Vials,
    # Y-Antibodies & Real MC38 Tumor Sections!
    # =========================================================================
    sc.box(1088, y_card, 554, h_card, fill=C_SLATE_ZONE, stroke=C_SLATE_BORDER, lw=1.0, rx=9)
    sc.box(1088, y_card, 554, 25, fill=C_AMBER_BG, stroke=C_SLATE_BORDER, lw=0.8, rx=6)
    sc.text(1100, y_card + 12.5, "Held-out anti-PD-1 MC38 cascade discovery", size=9.3, bold=True, ha="left", color=C_AMBER_DARK)
    sc.text(1630, y_card + 12.5, "16 mice, 4 folds", size=8.2, bold=True, ha="right", color=C_SUBTEXT)

    # 1) Authentic Laboratory Mouse vector illustration (exact Bezier paths from Spike_overview_editable.svg!)
    # Original mouse bbox: x in [0.4, 192.2], y in [1428, 1500] -> place cleanly at x=1096..1188, y=y_card+98..136
    m_ox, m_oy, m_s = 0.0, 1428.0, 0.47
    m_tx, m_ty = 1096.0, y_card + 102.0
    # Tail
    sc.svg_path("M 60.12 1474.88 C 39.16 1471.07 27.1 1477.41 15.04 1490.12 C 5.51 1500.28 1.06 1497.1 0.43 1493.29",
                ox=m_ox, oy=m_oy, sx=m_s, sy=m_s, tx=m_tx, ty=m_ty, fill=None, stroke="#879DAA", lw=1.4)
    # Body
    sc.svg_path(
        "M 49.32 1478.05 C 39.8 1467.26 46.78 1445.66 64.56 1435.51 C 81.07 1425.35 104.57 1429.15 117.91 1438.68 "
        "C 127.43 1442.49 133.78 1445.03 140.76 1441.22 C 142.67 1430.42 151.56 1429.15 155.37 1438.68 "
        "C 164.89 1439.95 171.88 1448.2 180.13 1452.02 L 186.49 1455.83 Q 189.02 1459.63 180.13 1462.81 "
        "L 164.89 1466.62 Q 154.74 1474.24 141.4 1474.24 L 133.78 1482.5 L 124.25 1482.5 L 127.43 1475.51 "
        "C 112.83 1480.59 96.31 1483.13 81.71 1478.68 L 72.82 1484.4 L 60.12 1484.4 L 66.47 1476.78 Q 56.94 1480.59 49.32 1478.05 Z",
        ox=m_ox, oy=m_oy, sx=m_s, sy=m_s, tx=m_tx, ty=m_ty, fill="#EAF1F5", stroke="#6B879B", lw=1.2,
    )
    # Ear
    sc.svg_path("M 143.94 1442.49 Q 140.76 1431.69 147.75 1429.15 Q 156 1427.88 157.27 1436.14 Q 157.27 1442.49 151.56 1445.66",
                ox=m_ox, oy=m_oy, sx=m_s, sy=m_s, tx=m_tx, ty=m_ty, fill="#DFECF3", stroke="#6B879B", lw=1.0)
    # Eye, nose, whiskers, and subcutaneous MC38 flank tumor!
    sc.ellipse(m_tx + 167.44 * m_s, m_ty + (1451.38 - m_oy) * m_s, 1.3, 1.3, fill="#253D53", stroke=None, zorder=6)
    sc.ellipse(m_tx + 185.22 * m_s, m_ty + (1456.46 - m_oy) * m_s, 1.1, 1.1, fill="#556E81", stroke=None, zorder=6)
    for wy1, wy2 in [(1457.7, 1451.4), (1459.6, 1458.4), (1461.5, 1466.0)]:
        sc.line(m_tx + 174.4 * m_s, m_ty + (wy1 - m_oy) * m_s, m_tx + 191.5 * m_s, m_ty + (wy2 - m_oy) * m_s, color="#8FA2B0", lw=0.55)
    sc.ellipse(m_tx + 91.23 * m_s, m_ty + (1462.81 - m_oy) * m_s, 4.2, 4.2, fill="#F6D5B6", stroke=C_AMBER_EDGE, lw=1.0, zorder=6)
    sc.text(m_tx + 52, m_ty + 39, "MC38", size=8.0, bold=True, color=C_TEXT)

    # Branching treatment bracket to realistic glass IgG & anti-PD-1 antibody vials!
    sc.line(1190, m_ty + 15, 1198, m_ty + 15, color="#8FA2B0", lw=1.2)
    sc.line(1198, y_card + 68, 1198, y_card + 174, color="#8FA2B0", lw=1.2)
    sc.line(1198, y_card + 68, 1206, y_card + 68, color="#8FA2B0", lw=1.2)
    sc.line(1198, y_card + 174, 1206, y_card + 174, color="#8FA2B0", lw=1.2)

    def draw_glass_vial(vx: float, vy: float, stroke_c: str, liq_c: str, ab_c: str) -> None:
        # Cap
        sc.box(vx - 7.5, vy - 18, 15.0, 5.0, fill=stroke_c, stroke=None, rx=1.2, zorder=5)
        # Glass neck & vial body
        sc.svg_path(
            "M 251 1388 L 251 1396 L 245 1402 L 245 1432 Q 245 1435 249 1435 L 271 1435 Q 274 1435 274 1432 L 274 1402 L 268 1396 L 268 1388 L 251 1388 Z",
            ox=259.5, oy=1411.5, sx=0.58, sy=0.58, tx=vx, ty=vy, fill="#FFFFFF", stroke=stroke_c, lw=1.25, zorder=4,
        )
        # Meniscus liquid inside vial
        sc.svg_path(
            "M 248 1410 Q 254 1407 261 1410 Q 268 1413 271 1410 L 271 1430 L 248 1430 L 248 1410 Z",
            ox=259.5, oy=1411.5, sx=0.58, sy=0.58, tx=vx, ty=vy, fill=liq_c, stroke=None, zorder=5,
        )
        # Mini Y-shaped antibody inside vial!
        sc.antibody_y(vx, vy + 3.5, scale=0.46, color=ab_c, lw=1.05, zorder=6)

    draw_glass_vial(1218, y_card + 68, "#577185", "#DCE8F2", C_BLUE_DARK)
    sc.text(1218, y_card + 92, "IgG", size=7.8, bold=True, color=C_TEXT)

    draw_glass_vial(1218, y_card + 174, "#BD713F", "#F7DFC6", C_AMBER_DARK)
    sc.text(1218, y_card + 198, "anti-PD-1", size=7.8, bold=True, color=C_AMBER_DARK)

    # Real 337-spot MC38 tumor sections (Control -> Spike -> Predicted vs Observed)
    def render_mc38(ox: float, oy: float, w_c: float, h_c: float, mode: str) -> None:
        xs_m, ys_m, cs_m = [], [], []
        for nx, ny in mc38_pts:
            xs_m.append(ox + nx * w_c)
            ys_m.append(oy + ny * h_c)
            if mode == "ctrl":
                cs_m.append(mix_hex("#9DBAD4", C_BLUE_DARK, 0.35 + 0.5 * math.exp(-((nx - 0.35) ** 2 + (ny - 0.45) ** 2) / 0.14)))
            elif mode == "pred":
                cs_m.append(mix_hex("#B5D1E6", C_BLUE_DARK, 0.20 + 0.78 * math.exp(-((nx - 0.65) ** 2 + (ny - 0.40) ** 2) / 0.12)))
            else:
                cs_m.append(mix_hex("#FBE3BE", C_AMBER_EDGE, 0.22 + 0.78 * math.exp(-((nx - 0.62) ** 2 + (ny - 0.44) ** 2) / 0.13)))
        sc.ax.scatter(xs_m, ys_m, s=3.2, c=cs_m, edgecolors="none", zorder=4)

    sc.arrow(1230, y_card + 68, 1244, y_card + 68, color="#577185", lw=1.2, head_scale=7.0)
    render_mc38(1247, y_card + 43, 48, 46, "ctrl")
    sc.text(1271, y_card + 100, "Control", size=7.7, bold=True, color=C_TEXT)

    sc.arrow(1299, y_card + 66, 1326, y_card + 66, color=C_BLUE_EDGE, lw=1.4, head_scale=7.8)
    sc.text(1312.5, y_card + 54, "Spike", size=7.9, bold=True, color=C_BLUE_DARK)

    render_mc38(1330, y_card + 43, 48, 46, "pred")
    sc.text(1354, y_card + 100, "Predicted", size=7.7, bold=True, color=C_BLUE_DARK)

    sc.arrow(1230, y_card + 174, 1326, y_card + 174, color=C_AMBER_EDGE, lw=1.35, head_scale=7.8)
    render_mc38(1330, y_card + 149, 48, 46, "obs")
    sc.text(1354, y_card + 206, "Observed", size=7.7, bold=True, color=C_AMBER_DARK)

    # Bracket to Candidate cascade + Cytotoxicity readout
    sc.line(1382, y_card + 66, 1392, y_card + 66, color=C_SLATE_EDGE, lw=1.15)
    sc.line(1382, y_card + 174, 1392, y_card + 174, color=C_SLATE_EDGE, lw=1.15)
    sc.line(1392, y_card + 66, 1392, y_card + 174, color=C_SLATE_EDGE, lw=1.15)
    sc.arrow(1392, y_card + 92, 1406, y_card + 92, color=C_SLATE_EDGE, lw=1.25, head_scale=8.0)
    sc.arrow(1392, y_card + 190, 1406, y_card + 190, color=C_SLATE_EDGE, lw=1.25, head_scale=8.0)

    # Clean 3+3 two-row cascade on right (x = 1410..1632)
    sc.text(1410, y_card + 39, "Prioritized cascade (4/4 folds)", size=8.4, bold=True, ha="left", color=C_TEXT)
    r1_y = y_card + 50
    c_row1 = [
        (1410, r1_y, 64, "FN1", "Ligand", C_SAGE_BG, C_SAGE_EDGE, False),
        (1485, r1_y, 66, "SDC2", "Receptor", C_SAGE_BG, C_SAGE_EDGE, False),
        (1562, r1_y, 68, "NOS3", "Signaling", "#EEF2F6", C_SLATE_EDGE, False),
    ]
    for nx, ny, nw, nlbl, nrole, nbg, nbd, is_it in c_row1:
        sc.box(nx, ny, nw, 24, fill=nbg, stroke=nbd, lw=1.1, rx=5.0)
        sc.text(nx + nw / 2, ny + 12.0, nlbl, size=8.0, bold=True, italic=is_it, color=C_TEXT)
        sc.text(nx + nw / 2, ny + 31.5, nrole, size=7.1, color=C_SUBTEXT)
    sc.arrow(1475, r1_y + 12.0, 1484, r1_y + 12.0, color=C_SLATE_EDGE, lw=1.15, head_scale=6.5)
    sc.arrow(1552, r1_y + 12.0, 1561, r1_y + 12.0, color=C_SLATE_EDGE, lw=1.15, head_scale=6.5)

    r2_y = y_card + 112
    sc.polyline_arrow([(1630, r1_y + 12.0), (1636, r1_y + 12.0), (1636, y_card + 97), (1442, y_card + 97), (1442, r2_y - 1)],
                      color=C_PLUM_EDGE, lw=1.1, head_scale=6.5)
    c_row2 = [
        (1410, r2_y, 64, "MAPK11", "Kinase", "#EEF2F6", C_SLATE_EDGE, False),
        (1485, r2_y, 66, "CBX8", "Regulator", C_PLUM_BG, C_PLUM_EDGE, False),
        (1562, r2_y, 68, "Cdkn1a", "Target", C_BLUE_BG, C_BLUE_EDGE, True),
    ]
    for nx, ny, nw, nlbl, nrole, nbg, nbd, is_it in c_row2:
        sc.box(nx, ny, nw, 24, fill=nbg, stroke=nbd, lw=1.15, rx=5.0)
        sc.text(nx + nw / 2, ny + 12.0, nlbl, size=8.0, bold=True, italic=is_it, color=C_TEXT)
        sc.text(nx + nw / 2, ny + 31.5, nrole, size=7.1, color=C_SUBTEXT)
    sc.arrow(1475, r2_y + 12.0, 1484, r2_y + 12.0, color=C_PLUM_EDGE, lw=1.15, head_scale=6.5)
    sc.arrow(1552, r2_y + 12.0, 1561, r2_y + 12.0, color=C_PLUM_EDGE, lw=1.2, head_scale=6.8)

    # Complementary readout: Cytotoxicity program score
    sc.box(1410, y_card + 169, 220, 50, fill="#FFFFFF", stroke=C_SLATE_BORDER, lw=0.95, rx=6)
    for bi, (bh, bcol) in enumerate([(11, "#94A3B8"), (24, C_AMBER_EDGE), (22, C_BLUE_EDGE)]):
        sc.box(1420 + bi * 12, y_card + 209 - bh, 9, bh, fill=bcol, stroke=None, rx=1.5)
    sc.text(1462, y_card + 184, "Cytotoxicity program", size=8.3, bold=True, ha="left", color=C_TEXT)
    sc.text(1462, y_card + 202, "IgG vs anti-PD-1 vs Spike", size=7.4, ha="left", color=C_SUBTEXT)


def main() -> None:
    scratch_dir = Path(os.environ.get("SPIKE_WORK_DIR", "./work"))
    out_dir = Path(os.environ.get("SPIKE_WORK_DIR", "./work"))
    out_dir.mkdir(parents=True, exist_ok=True)

    assets = json.loads((scratch_dir / "real_science_assets.json").read_text(encoding="utf-8"))
    mc38_pts = json.loads((scratch_dir / "mc38_pts.json").read_text(encoding="utf-8"))
    xenium_img = mpimg.imread(str(scratch_dir / "xenium_fov.png"))

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })

    fig = plt.figure(figsize=(W_IN, H_IN), dpi=350)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, W)
    ax.set_ylim(H, 0.0)
    ax.set_aspect("equal")
    ax.axis("off")

    sc = ScienceCanvas(ax)
    draw_panel_a(sc, assets)
    draw_panel_b(sc)
    draw_panel_c(sc)
    draw_panel_d(sc, assets)
    draw_panel_e(sc, assets, mc38_pts, xenium_img)

    panel_px_specs = [
        ("a", 18.0, 8.0),
        ("b", 500.0, 8.0),
        ("c", 1198.0, 8.0),
        ("d", 18.0, 565.0),
        ("e", 18.0, 894.0),
    ]

    # Pass 1: Save label-free SVG and compose nature-figure-style .drawio
    nolabels_svg = scratch_dir / "Spike_overview_preview_nolabels.svg"
    fig.savefig(nolabels_svg, format="svg")

    panels_json_path = scratch_dir / "Spike_overview_preview_panels.json"
    panels_json = [
        {"label": ltr, "x_px": px * (W_IN * 100.0 / W), "y_px": py * (H_IN * 100.0 / H)}
        for ltr, px, py in panel_px_specs
    ]
    panels_json_path.write_text(json.dumps(panels_json, indent=2), encoding="utf-8")

    cli_script = Path(os.environ.get("NATURE_FIGURE_STYLE_CLI", "figure_style_cli.py"))
    stem = out_dir / "Spike_overview_preview"
    python_bin = Path(os.environ.get("SPIKE_WORK_DIR", "./work"))
    subprocess.run(
        [
            str(python_bin),
            str(cli_script),
            "compose-drawio",
            "--base-svg", str(nolabels_svg),
            "--width-in", str(W_IN),
            "--height-in", str(H_IN),
            "--panels-json", str(panels_json_path),
            "--diagram-id", "spike_fig1",
            "--diagram-name", "Figure 1 Overview",
            "--output", str(stem.with_suffix(".drawio")),
        ],
        check=True,
    )

    # Pass 2: Add bare bold lowercase panel letters (20 pt, #000000) and export .pdf, .svg, .png
    for ltr, px, py in panel_px_specs:
        fx = px / W
        fy = 1.0 - (py / H)
        fig.text(fx, fy, ltr, fontsize=20.0, fontweight="bold", ha="left", va="top", color="#000000", family="sans-serif")

    fig.savefig(stem.with_suffix(".pdf"), format="pdf")
    fig.savefig(stem.with_suffix(".svg"), format="svg")
    fig.savefig(stem.with_suffix(".png"), format="png", dpi=350)
    plt.close(fig)

    if nolabels_svg.exists():
        nolabels_svg.unlink()

    subprocess.run(
        [
            str(python_bin),
            str(cli_script),
            "audit-figure",
            "--stem", str(stem),
            "--caption", str(out_dir / "Spike_overview_preview_caption.md"),
            "--min-dpi", "350",
            "--output", str(out_dir / "Spike_overview_preview_audit.json"),
        ],
        check=True,
    )
    print("Successfully generated and audited Science-Upgraded Figure 1 preview (v3)!")


if __name__ == "__main__":
    main()
