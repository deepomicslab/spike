#!/usr/bin/env python3
"""Generate updated preview assets (.svg, .pdf, .png, .drawio) for:
  - Figure2_benchmark:
      1) Remove outer 4-sided borders around each of the 6 method visualizations in 2c (keep ROI + zoom inset);
         make 'Spike' header in 2c uniform neutral dark (#181818) matching Source/State/scGPT/scGen/CellOT.
      2) Compress vertical whitespace between row a/b and row c, and between row c and row d/e.
      3) Remove '7-dataset mean' small title text in 2e.
  - Figure3_cci:
      1) Change 'Spike' header color in 3a and 3b from blue (#3570a4) to uniform dark (#181818).
      2) Remove zoom-in insets (axes_15, axes_16) and ROI boxes (patch_83, patch_89) in 3c,
         widen 3c panels (Control & Tamoxifen) and enlarge/center the full brain tissue sections,
         shifting 3c colorbar and 3d network horizontally for balanced spacing.
  - Figure5_generalization:
      1) Keep exact 16.6 x 12.4 in layout from Dec 1 22:38.
      2) Add direct method text callouts (Spike, No-graph, Graph-free, Mean-shift, CellOT, Identity)
         on the 2D Pareto scatter plot in 5e.
"""
from __future__ import annotations

import base64
import copy
import io
import math
import os
import re
import sys
import xml.etree.ElementTree as ET
import xml.sax.saxutils as saxutils
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_spike")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
from matplotlib.transforms import Affine2D
import numpy as np
import pandas as pd
from PIL import Image

NS = "{http://www.w3.org/2000/svg}"
XLINK = "{http://www.w3.org/1999/xlink}"
ET.register_namespace("", "http://www.w3.org/2000/svg")
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
ET.register_namespace("dc", "http://purl.org/dc/elements/1.1/")
ET.register_namespace("cc", "http://creativecommons.org/ns#")
ET.register_namespace("rdf", "http://www.w3.org/1999/02/22-rdf-syntax-ns#")

SPIKE_ROOT = Path(os.environ.get("SPIKE_MANUSCRIPT_ROOT", "./manuscript")).expanduser().resolve()
BACKUP_FIG_DIR = SPIKE_ROOT / "backups/fig2_fig3_fig5_refinements_20261201/Figures"
DRUG_ROOT = Path(os.environ.get("SPIKE_DATA_ROOT", "./data")).expanduser().resolve()
DRUG_EXP = DRUG_ROOT / "experiments"
DRUG_OUT = DRUG_ROOT / "outputs"
SCRATCH = Path(os.environ.get("SPIKE_WORK_DIR", "./work"))
PREVIEW_DIR = SCRATCH / "preview"
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Fast, lossless SVG -> Matplotlib (PDF Type 42 + 350 DPI PNG) renderer
# =============================================================================
TOKEN_RE = re.compile(r"([MmLlHhVvCcQqZz])|(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")


def parse_style(style_str: str | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if not style_str:
        return out
    for part in style_str.split(";"):
        if ":" in part:
            k, v = part.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def format_style(st: dict[str, str]) -> str:
    return "; ".join(f"{k}: {v}" for k, v in st.items())


def parse_svg_transform(tr_str: str | None) -> Affine2D:
    aff = Affine2D()
    if not tr_str:
        return aff
    ops = re.findall(r"(translate|scale|rotate|matrix)\s*\(([^)]*)\)", tr_str)
    for name, args_s in reversed(ops):
        vals = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", args_s)]
        if name == "translate":
            tx = vals[0] if len(vals) >= 1 else 0.0
            ty = vals[1] if len(vals) >= 2 else 0.0
            aff = aff + Affine2D().translate(tx, ty)
        elif name == "scale":
            sx = vals[0] if len(vals) >= 1 else 1.0
            sy = vals[1] if len(vals) >= 2 else sx
            aff = aff + Affine2D().scale(sx, sy)
        elif name == "rotate":
            ang_deg = vals[0]
            if len(vals) >= 3:
                aff = aff + Affine2D().rotate_deg_around(vals[1], vals[2], ang_deg)
            else:
                aff = aff + Affine2D().rotate_deg(ang_deg)
        elif name == "matrix" and len(vals) == 6:
            a, b, c, d, e, f = vals
            aff = aff + Affine2D(np.array([[a, c, e], [b, d, f], [0.0, 0.0, 1.0]]))
    return aff


def parse_svg_path(d: str) -> MplPath | None:
    if not d or not d.strip():
        return None
    verts: list[tuple[float, float]] = []
    codes: list[int] = []
    tokens = TOKEN_RE.findall(d)
    idx = 0
    cmd = ""
    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0

    def next_num() -> float:
        nonlocal idx
        cmd_t, num_t = tokens[idx]
        if cmd_t:
            raise ValueError(f"Expected number, got {cmd_t}")
        idx += 1
        return float(num_t)

    while idx < len(tokens):
        cmd_t, _ = tokens[idx]
        if cmd_t:
            cmd = cmd_t
            idx += 1
        if cmd in ("Z", "z"):
            verts.append((sx, sy))
            codes.append(MplPath.CLOSEPOLY)
            cx, cy = sx, sy
            cmd = ""
        elif cmd == "M":
            x, y = next_num(), next_num()
            verts.append((x, y))
            codes.append(MplPath.MOVETO)
            cx, cy = sx, sy = x, y
            cmd = "L"
        elif cmd == "m":
            x, y = cx + next_num(), cy + next_num()
            verts.append((x, y))
            codes.append(MplPath.MOVETO)
            cx, cy = sx, sy = x, y
            cmd = "l"
        elif cmd == "L":
            x, y = next_num(), next_num()
            verts.append((x, y))
            codes.append(MplPath.LINETO)
            cx, cy = x, y
        elif cmd == "l":
            x, y = cx + next_num(), cy + next_num()
            verts.append((x, y))
            codes.append(MplPath.LINETO)
            cx, cy = x, y
        elif cmd == "H":
            x = next_num()
            verts.append((x, cy))
            codes.append(MplPath.LINETO)
            cx = x
        elif cmd == "h":
            x = cx + next_num()
            verts.append((x, cy))
            codes.append(MplPath.LINETO)
            cx = x
        elif cmd == "V":
            y = next_num()
            verts.append((cx, y))
            codes.append(MplPath.LINETO)
            cy = y
        elif cmd == "v":
            y = cy + next_num()
            verts.append((cx, y))
            codes.append(MplPath.LINETO)
            cy = y
        elif cmd == "C":
            x1, y1, x2, y2, x, y = next_num(), next_num(), next_num(), next_num(), next_num(), next_num()
            verts.extend([(x1, y1), (x2, y2), (x, y)])
            codes.extend([MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
            cx, cy = x, y
        elif cmd == "c":
            x1, y1 = cx + next_num(), cy + next_num()
            x2, y2 = cx + next_num(), cy + next_num()
            x, y = cx + next_num(), cy + next_num()
            verts.extend([(x1, y1), (x2, y2), (x, y)])
            codes.extend([MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
            cx, cy = x, y
        elif cmd == "Q":
            x1, y1, x, y = next_num(), next_num(), next_num(), next_num()
            verts.extend([(x1, y1), (x, y)])
            codes.extend([MplPath.CURVE3, MplPath.CURVE3])
            cx, cy = x, y
        elif cmd == "q":
            x1, y1 = cx + next_num(), cy + next_num()
            x, y = cx + next_num(), cy + next_num()
            verts.extend([(x1, y1), (x, y)])
            codes.extend([MplPath.CURVE3, MplPath.CURVE3])
            cx, cy = x, y
        else:
            raise ValueError(f"Unsupported SVG path cmd {cmd!r}")
    return MplPath(verts, codes) if verts else None


def rgba_from_css(color_s: str | None, opacity_s: str | None, default_none: bool = False):
    if color_s is None:
        if default_none:
            return "none"
        color_s = "#000000"
    c = color_s.strip()
    if c.lower() == "none":
        return "none"
    rgba = list(matplotlib.colors.to_rgba(c))
    if opacity_s is not None:
        rgba[3] *= float(opacity_s)
    return tuple(rgba)


def render_svg_tree_to_pdf_png(root: ET.Element, pdf_out: Path, png_out: Path, dpi: int = 350) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })
    vb = [float(x) for x in root.attrib["viewBox"].split()]
    w_pt, h_pt = vb[2], vb[3]

    fig = plt.figure(figsize=(w_pt / 72.0, h_pt / 72.0), dpi=dpi, facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, w_pt)
    ax.set_ylim(h_pt, 0.0)
    ax.axis("off")

    def_paths: dict[str, tuple[MplPath, dict[str, str]]] = {}
    clip_paths: dict[str, MplPath] = {}
    for defs in root.findall(f".//{NS}defs"):
        for el in defs:
            tag = el.tag.split("}")[-1]
            eid = el.attrib.get("id")
            if tag == "path" and eid:
                mp = parse_svg_path(el.attrib.get("d", ""))
                if mp is not None:
                    st = parse_style(el.attrib.get("style"))
                    for k in ("fill", "stroke", "stroke-width", "fill-opacity", "stroke-opacity"):
                        if k in el.attrib and k not in st:
                            st[k] = el.attrib[k]
                    def_paths[eid] = (mp, st)
            elif tag == "clipPath" and eid:
                cp_child = list(el)
                if cp_child:
                    ct = cp_child[0].tag.split("}")[-1]
                    if ct == "path":
                        mp = parse_svg_path(cp_child[0].attrib.get("d", ""))
                        if mp is not None:
                            clip_paths[eid] = mp
                    elif ct == "rect":
                        rx = float(cp_child[0].attrib.get("x", 0))
                        ry = float(cp_child[0].attrib.get("y", 0))
                        rw = float(cp_child[0].attrib.get("width", 0))
                        rh = float(cp_child[0].attrib.get("height", 0))
                        clip_paths[eid] = MplPath(
                            [(rx, ry), (rx + rw, ry), (rx + rw, ry + rh), (rx, ry + rh), (rx, ry)],
                            [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.LINETO, MplPath.CLOSEPOLY],
                        )

    clip_patch_cache: dict[tuple[str, tuple[float, ...]], PathPatch] = {}

    def get_clip_patch(url_str: str | None, cur_aff: Affine2D) -> PathPatch | None:
        if not url_str:
            return None
        m = re.search(r"#([^)]+)", url_str)
        if not m or m.group(1) not in clip_paths:
            return None
        cid = m.group(1)
        key = (cid, tuple(np.round(cur_aff.get_matrix().ravel(), 5)))
        if key not in clip_patch_cache:
            tp = clip_paths[cid].transformed(cur_aff)
            cp = PathPatch(tp, facecolor="none", edgecolor="none", transform=ax.transData)
            ax.add_patch(cp)
            clip_patch_cache[key] = cp
        return clip_patch_cache[key]

    def make_patch_kwargs(st: dict[str, str], lw_scale: float = 1.0) -> dict[str, object]:
        op = st.get("opacity")
        f_op = st.get("fill-opacity", op)
        s_op = st.get("stroke-opacity", op)
        fc = rgba_from_css(st.get("fill"), f_op, default_none=False)
        ec = rgba_from_css(st.get("stroke"), s_op, default_none=True)
        lw = float(st.get("stroke-width", "1.0")) * lw_scale if ec != "none" else 0.0
        join_map = {"miter": "miter", "round": "round", "bevel": "bevel"}
        cap_map = {"butt": "butt", "round": "round", "square": "projecting"}
        kw: dict[str, object] = {
            "facecolor": fc,
            "edgecolor": ec,
            "linewidth": lw,
            "joinstyle": join_map.get(st.get("stroke-linejoin", "miter"), "miter"),
            "capstyle": cap_map.get(st.get("stroke-linecap", "butt"), "butt"),
        }
        da = st.get("stroke-dasharray")
        if da and da != "none" and ec != "none" and lw > 0:
            dashes = [float(x) * lw_scale / lw for x in re.findall(r"\d+(?:\.\d+)?", da)]
            offset = float(st.get("stroke-dashoffset", "0")) * lw_scale / lw
            if dashes:
                kw["linestyle"] = (offset, tuple(dashes))
        return kw

    z_counter = 0
    def next_z() -> int:
        nonlocal z_counter
        z_counter += 1
        return z_counter

    def walk(el: ET.Element, parent_style: dict[str, str], parent_aff: Affine2D, parent_clip: PathPatch | None):
        tag = el.tag.split("}")[-1]
        if tag in ("defs", "metadata", "style", "title"):
            return

        st = dict(parent_style)
        for k in ("fill", "stroke", "stroke-width", "fill-opacity", "stroke-opacity", "opacity",
                  "stroke-linejoin", "stroke-linecap", "stroke-dasharray", "stroke-dashoffset",
                  "font-size", "font-weight", "font-style", "text-anchor"):
            if k in el.attrib:
                st[k] = el.attrib[k]
        st.update(parse_style(el.attrib.get("style")))

        cur_aff = parse_svg_transform(el.attrib.get("transform")) + parent_aff
        cp = get_clip_patch(el.attrib.get("clip-path"), cur_aff) or parent_clip
        mat = cur_aff.get_matrix()
        scale_factor = float(math.hypot(mat[0, 0], mat[1, 0]))

        if tag in ("svg", "g"):
            # Fast-path for PathCollection_* (many <use> or <g><use/></g> children) -> compact PDF!
            gid = el.attrib.get("id", "")
            if tag == "g" and gid.startswith("PathCollection_"):
                uses: list[tuple[ET.Element, dict[str, str], Affine2D, PathPatch | None]] = []
                ok_fast = True
                for ch in el:
                    ct = ch.tag.split("}")[-1]
                    if ct == "defs":
                        continue
                    elif ct == "use":
                        uses.append((ch, st, cur_aff, cp))
                    elif ct == "g" and len(list(ch)) == 1 and list(ch)[0].tag.split("}")[-1] == "use":
                        gst = dict(st)
                        gst.update(parse_style(ch.attrib.get("style")))
                        g_aff = parse_svg_transform(ch.attrib.get("transform")) + cur_aff
                        gcp = get_clip_patch(ch.attrib.get("clip-path"), g_aff) or cp
                        uses.append((list(ch)[0], gst, g_aff, gcp))
                    else:
                        ok_fast = False
                        break
                if ok_fast and len(uses) > 15:
                    grouped: dict[tuple, list[MplPath]] = {}
                    ordered: list[tuple[tuple, dict[str, str], PathPatch | None, float]] = []
                    for u, base_st, base_aff, base_cp in uses:
                        ust = dict(base_st)
                        for k in ("fill", "stroke", "stroke-width", "fill-opacity", "stroke-opacity", "opacity"):
                            if k in u.attrib:
                                ust[k] = u.attrib[k]
                        ust.update(parse_style(u.attrib.get("style")))
                        href = u.attrib.get(f"{XLINK}href") or u.attrib.get("href", "")
                        hid = href.lstrip("#")
                        if hid not in def_paths:
                            continue
                        mp0, def_st = def_paths[hid]
                        mst = dict(def_st)
                        mst.update(ust)
                        ux = float(u.attrib.get("x", 0.0))
                        uy = float(u.attrib.get("y", 0.0))
                        u_aff = Affine2D().translate(ux, uy) + parse_svg_transform(u.attrib.get("transform")) + base_aff
                        ucp = get_clip_patch(u.attrib.get("clip-path"), u_aff) or base_cp
                        umat = u_aff.get_matrix()
                        uscale = float(math.hypot(umat[0, 0], umat[1, 0]))
                        key = (
                            mst.get("fill"),
                            mst.get("fill-opacity"),
                            mst.get("stroke"),
                            mst.get("stroke-opacity"),
                            mst.get("stroke-width"),
                            mst.get("opacity"),
                            id(ucp),
                            round(uscale, 4),
                        )
                        if key not in grouped:
                            grouped[key] = []
                            ordered.append((key, mst, ucp, uscale))
                        grouped[key].append(mp0.transformed(u_aff))
                    for key, mst, ucp, uscale in ordered:
                        comp = MplPath.make_compound_path(*grouped[key])
                        patch = PathPatch(comp, transform=ax.transData, zorder=next_z(), **make_patch_kwargs(mst, uscale))
                        if ucp is not None:
                            patch.set_clip_path(ucp)
                        ax.add_patch(patch)
                    return

            for ch in el:
                walk(ch, st, cur_aff, cp)

        elif tag == "path":
            mp = parse_svg_path(el.attrib.get("d", ""))
            if mp is not None:
                tp = mp.transformed(cur_aff)
                patch = PathPatch(tp, transform=ax.transData, zorder=next_z(), **make_patch_kwargs(st, scale_factor))
                if cp is not None:
                    patch.set_clip_path(cp)
                ax.add_patch(patch)

        elif tag == "rect":
            rx, ry = float(el.attrib.get("x", 0.0)), float(el.attrib.get("y", 0.0))
            rw, rh = float(el.attrib.get("width", 0.0)), float(el.attrib.get("height", 0.0))
            mp = MplPath(
                [(rx, ry), (rx + rw, ry), (rx + rw, ry + rh), (rx, ry + rh), (rx, ry)],
                [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.LINETO, MplPath.CLOSEPOLY],
            )
            patch = PathPatch(mp.transformed(cur_aff), transform=ax.transData, zorder=next_z(), **make_patch_kwargs(st, scale_factor))
            if cp is not None:
                patch.set_clip_path(cp)
            ax.add_patch(patch)

        elif tag == "use":
            href = el.attrib.get(f"{XLINK}href") or el.attrib.get("href", "")
            hid = href.lstrip("#")
            if hid in def_paths:
                base_mp, def_st = def_paths[hid]
                mst = dict(def_st)
                mst.update(st)
                ux, uy = float(el.attrib.get("x", 0.0)), float(el.attrib.get("y", 0.0))
                u_aff = Affine2D().translate(ux, uy) + cur_aff
                patch = PathPatch(base_mp.transformed(u_aff), transform=ax.transData, zorder=next_z(), **make_patch_kwargs(mst, scale_factor))
                if cp is not None:
                    patch.set_clip_path(cp)
                ax.add_patch(patch)

        elif tag == "image":
            href = el.attrib.get(f"{XLINK}href") or el.attrib.get("href", "")
            if "base64," in href:
                b64 = href.split("base64,", 1)[1]
                arr = np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGBA"))
                ix, iy = float(el.attrib.get("x", 0.0)), float(el.attrib.get("y", 0.0))
                iw, ih = float(el.attrib.get("width", 0.0)), float(el.attrib.get("height", 0.0))
                p_tl = cur_aff.transform((ix, iy))
                p_br = cur_aff.transform((ix + iw, iy + ih))
                im_art = ax.imshow(
                    arr,
                    extent=[p_tl[0], p_br[0], p_br[1], p_tl[1]],
                    origin="upper",
                    interpolation="bilinear",
                    aspect="auto",
                    zorder=next_z(),
                )
                if cp is not None:
                    im_art.set_clip_path(cp)

        elif tag == "text":
            txt = "".join(el.itertext())
            if not txt or not txt.strip():
                return
            lx, ly = float(el.attrib.get("x", 0.0)), float(el.attrib.get("y", 0.0))
            px, py = cur_aff.transform((lx, ly))
            p1x, p1y = cur_aff.transform((lx + 1.0, ly))
            rot_deg = -math.degrees(math.atan2(p1y - py, p1x - px))
            if abs(rot_deg) < 1e-3:
                rot_deg = 0.0

            fs = float(re.findall(r"\d+(?:\.\d+)?", st.get("font-size", "10px"))[0]) * scale_factor
            fw = "bold" if st.get("font-weight", "normal") in ("bold", "700", "600", "800", "900") else "normal"
            fstyle = "italic" if ("italic" in st.get("font-style", "") or "oblique" in st.get("font-style", "")) else "normal"
            ha = {"start": "left", "middle": "center", "end": "right"}.get(st.get("text-anchor", "start"), "left")
            tc = rgba_from_css(st.get("fill", "#000000"), st.get("fill-opacity", st.get("opacity")), default_none=False)
            t_art = ax.text(
                px, py, txt,
                fontsize=fs, fontweight=fw, fontstyle=fstyle, color=tc,
                ha=ha, va="baseline", rotation=rot_deg, rotation_mode="anchor",
                zorder=next_z(),
            )
            if cp is not None:
                t_art.set_clip_path(cp)

    walk(root, {}, Affine2D(), None)
    fig.savefig(pdf_out)
    fig.savefig(png_out, dpi=dpi)
    plt.close(fig)


def write_drawio_from_nolabel_svg(
    svg_bytes_no_labels: bytes,
    width_in: float,
    height_in: float,
    panel_labels_px: list[tuple[str, float, float]],
    diagram_id: str,
    diagram_name: str,
    out_path: Path,
) -> None:
    page_w = int(round(width_in * 100))
    page_h = int(round(height_in * 100))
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
    for idx, (letter, x_px, y_px) in enumerate(panel_labels_px):
        esc = saxutils.escape(letter)
        cells.append(
            f'        <mxCell id="panel_label_{esc}_{idx}" parent="1" value="{esc}" '
            f'style="text;html=0;strokeColor=none;fillColor=none;align=left;verticalAlign=top;'
            f'whiteSpace=nowrap;overflow=visible;spacing=0;fontFamily=Arial;fontSize=24.36;'
            f'fontColor=#000000;fontStyle=1;rotation=0;" vertex="1">\n'
            f'          <mxGeometry as="geometry" x="{x_px:.1f}" y="{y_px:.1f}" width="40" height="32" />\n'
            f'        </mxCell>'
        )
    xml_str = (
        "<?xml version='1.0' encoding='utf-8'?>\n"
        '<mxfile host="Electron" agent="nature-figure-style skill">\n'
        f'  <diagram id="{saxutils.escape(diagram_id)}" name="{saxutils.escape(diagram_name)}">\n'
        f'    <mxGraphModel dx="1400" dy="1200" grid="0" guides="1" page="1" pageScale="1" '
        f'pageWidth="{page_w}" pageHeight="{page_h}" background="#FFFFFF">\n'
        "      <root>\n"
        f"{chr(10).join(cells)}\n"
        "      </root>\n"
        "    </mxGraphModel>\n"
        "  </diagram>\n"
        "</mxfile>\n"
    )
    out_path.write_text(xml_str, encoding="utf-8")


# =============================================================================
# 1. Update Figure 2 (Figure2_benchmark)
# =============================================================================
def build_figure2(out_dir: Path) -> None:
    tree = ET.parse(BACKUP_FIG_DIR / "Figure2_benchmark.svg")
    root = tree.getroot()
    fig_g = root.find(f'{NS}g[@id="figure_1"]')

    # 1a. Remove outer border frames & backgrounds on the 6 spatial maps in 2c:
    #     axes_6 (Source), axes_8 (Spike), axes_10 (State), axes_12 (scGPT), axes_14 (scGen), axes_16 (CellOT)
    outer_patches_by_ax = {
        "axes_6":  {"patch_27", "patch_28", "patch_29", "patch_30", "patch_31"},
        "axes_8":  {"patch_38", "patch_39", "patch_40", "patch_41", "patch_42"},
        "axes_10": {"patch_49", "patch_50", "patch_51", "patch_52", "patch_53"},
        "axes_12": {"patch_60", "patch_61", "patch_62", "patch_63", "patch_64"},
        "axes_14": {"patch_71", "patch_72", "patch_73", "patch_74", "patch_75"},
        "axes_16": {"patch_82", "patch_83", "patch_84", "patch_85", "patch_86"},
    }
    for aid, drop_ids in outer_patches_by_ax.items():
        ax_el = fig_g.find(f'{NS}g[@id="{aid}"]')
        for ch in list(ax_el):
            if ch.attrib.get("id") in drop_ids:
                ax_el.remove(ch)
        # Move method title slightly closer (+6 pt) to the frameless scatter cloud,
        # and make 'Spike' header uniform dark (#181818, normal weight) like the other 5 panels.
        for t in ax_el.iter(f"{NS}text"):
            txt = "".join(t.itertext()).strip()
            if txt in ("Source", "Spike", "State", "scGPT", "scGen", "CellOT"):
                old_y = float(t.attrib["y"])
                new_y = old_y + 6.0
                t.attrib["y"] = f"{new_y:.6f}"
                if "transform" in t.attrib:
                    tx = float(t.attrib["x"])
                    t.attrib["transform"] = f"rotate(-0 {tx} {new_y:.6f})"
                if txt == "Spike":
                    st = parse_style(t.attrib.get("style"))
                    st.pop("font-weight", None)
                    st["fill"] = "#181818"
                    t.attrib["style"] = format_style(st)

    # 1b. Remove '7-dataset mean' small title in Figure 2e (axes_22)
    ax22 = fig_g.find(f'{NS}g[@id="axes_22"]')
    for ch in list(ax22):
        txts = ["".join(t.itertext()).strip() for t in ch.iter(f"{NS}text")]
        if "7-dataset mean" in txts:
            ax22.remove(ch)

    # 1c. Compress vertical gaps:
    #     - Shift Row 2 (axes_6..18) up by dy_row2 = -38.0 pt, and 'c' label by -32.0 pt (aligning with lowered titles)
    #     - Shift Row 3 (axes_19..22 + 'd', 'e' labels) up by dy_row3 = -97.2 pt (1.35 in)
    #     - Reduce canvas height from 936.0 pt (13.00 in) to 838.8 pt (11.65 in)
    dy_row2 = -38.0
    dy_c_label = -32.0
    dy_row3 = -97.2
    new_w_pt = 1224.0
    new_h_pt = 936.0 + dy_row3  # 838.8 pt = 11.65 in

    for idx in range(6, 19):
        ax_el = fig_g.find(f'{NS}g[@id="axes_{idx}"]')
        ax_el.attrib["transform"] = f"translate(0 {dy_row2})"

    for idx in range(19, 23):
        ax_el = fig_g.find(f'{NS}g[@id="axes_{idx}"]')
        ax_el.attrib["transform"] = f"translate(0 {dy_row3})"

    # Shift panel labels text_121 ('c'), text_122 ('d'), text_123 ('e')
    for tid, dy in [("text_121", dy_c_label), ("text_122", dy_row3), ("text_123", dy_row3)]:
        tg = fig_g.find(f'{NS}g[@id="{tid}"]')
        t = tg.find(f"{NS}text")
        tx = float(t.attrib["x"])
        ty = float(t.attrib["y"]) + dy
        t.attrib["y"] = f"{ty:.6f}"
        t.attrib["transform"] = f"rotate(-0 {tx} {ty:.6f})"

    # Update root width/height/viewBox and background patch_1
    root.attrib["width"] = f"{new_w_pt}pt"
    root.attrib["height"] = f"{new_h_pt}pt"
    root.attrib["viewBox"] = f"0 0 {new_w_pt} {new_h_pt}"
    p1 = fig_g.find(f'{NS}g[@id="patch_1"]/{NS}path')
    p1.attrib["d"] = f"M 0 {new_h_pt} L {new_w_pt} {new_h_pt} L {new_w_pt} 0 L 0 0 z"

    # Save full SVG (with panel letters)
    svg_out = out_dir / "Figure2_benchmark.svg"
    tree.write(svg_out, encoding="utf-8", xml_declaration=True)

    # Render PDF + 350 DPI PNG via Matplotlib v3.11.2
    render_svg_tree_to_pdf_png(
        root,
        pdf_out=out_dir / "Figure2_benchmark.pdf",
        png_out=out_dir / "Figure2_benchmark.png",
        dpi=350,
    )

    # Build .drawio (strip text_119..123 from base SVG and place draggable bare letters)
    root_nolbl = copy.deepcopy(root)
    fg_nolbl = root_nolbl.find(f'{NS}g[@id="figure_1"]')
    for tid in ("text_119", "text_120", "text_121", "text_122", "text_123"):
        el = fg_nolbl.find(f'{NS}g[@id="{tid}"]')
        if el is not None:
            fg_nolbl.remove(el)
    buf = io.BytesIO()
    ET.ElementTree(root_nolbl).write(buf, encoding="utf-8", xml_declaration=True)

    # Original drawio panel label coords: a(13.6,23.6), b(705.5,23.6), c(13.6,473.4), d(13.6,884.2), e(880.6,884.2)
    # 100 drawio units = 1 inch = 72 pt
    pt_to_du = 100.0 / 72.0
    fig2_labels_px = [
        ("a", 13.6, 23.6),
        ("b", 705.5, 23.6),
        ("c", 13.6, 473.4 + dy_c_label * pt_to_du),
        ("d", 13.6, 884.2 + dy_row3 * pt_to_du),
        ("e", 880.6, 884.2 + dy_row3 * pt_to_du),
    ]
    write_drawio_from_nolabel_svg(
        buf.getvalue(),
        width_in=new_w_pt / 72.0,
        height_in=new_h_pt / 72.0,
        panel_labels_px=fig2_labels_px,
        diagram_id="Figure2_benchmark_v4",
        diagram_name="Figure 2 Benchmark",
        out_path=out_dir / "Figure2_benchmark.drawio",
    )
    print("Built Figure2_benchmark.{svg,pdf,png,drawio}")


# =============================================================================
# 2. Update Figure 3 (Figure3_cci)
# =============================================================================
def set_box_patches_and_clip(
    fig_g: ET.Element,
    root: ET.Element,
    axes_id: str,
    bg_patch_id: str,
    spine_ids: tuple[str, str, str, str],  # left, right, bottom, top
    clip_id: str,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
) -> None:
    ax_el = fig_g.find(f'{NS}g[@id="{axes_id}"]')
    ax_el.find(f'{NS}g[@id="{bg_patch_id}"]/{NS}path').attrib["d"] = (
        f"M {x0:.4f} {y1:.4f} L {x1:.4f} {y1:.4f} L {x1:.4f} {y0:.4f} L {x0:.4f} {y0:.4f} z"
    )
    lid, rid, bid, tid = spine_ids
    ax_el.find(f'{NS}g[@id="{lid}"]/{NS}path').attrib["d"] = f"M {x0:.4f} {y1:.4f} L {x0:.4f} {y0:.4f}"
    ax_el.find(f'{NS}g[@id="{rid}"]/{NS}path').attrib["d"] = f"M {x1:.4f} {y1:.4f} L {x1:.4f} {y0:.4f}"
    ax_el.find(f'{NS}g[@id="{bid}"]/{NS}path').attrib["d"] = f"M {x0:.4f} {y1:.4f} L {x1:.4f} {y1:.4f}"
    ax_el.find(f'{NS}g[@id="{tid}"]/{NS}path').attrib["d"] = f"M {x0:.4f} {y0:.4f} L {x1:.4f} {y0:.4f}"

    for cp in root.findall(f".//{NS}clipPath[@id='{clip_id}']"):
        ch = list(cp)[0]
        ct = ch.tag.split("}")[-1]
        if ct == "rect":
            ch.attrib["x"] = f"{x0:.4f}"
            ch.attrib["y"] = f"{y0:.4f}"
            ch.attrib["width"] = f"{x1 - x0:.4f}"
            ch.attrib["height"] = f"{y1 - y0:.4f}"
        elif ct == "path":
            ch.attrib["d"] = f"M {x0:.4f} {y0:.4f} L {x1:.4f} {y0:.4f} L {x1:.4f} {y1:.4f} L {x0:.4f} {y1:.4f} z"


def rescale_and_center_spots(
    pc_el: ET.Element,
    box_x0: float,
    box_x1: float,
    box_y0: float,
    box_y1: float,
    scale_s: float,
    radius_pt: float,
    y_bias: float = 4.0,
) -> None:
    # Scale circle marker radius in local <defs>
    for p in pc_el.findall(f"{NS}defs/{NS}path"):
        r = radius_pt
        k = 0.55228475 * r
        p.attrib["d"] = (
            f"M 0 {r:.4f} "
            f"C {k:.4f} {r:.4f} {r:.4f} {k:.4f} {r:.4f} 0 "
            f"C {r:.4f} {-k:.4f} {k:.4f} {-r:.4f} 0 {-r:.4f} "
            f"C {-k:.4f} {-r:.4f} {-r:.4f} {-k:.4f} {-r:.4f} 0 "
            f"C {-r:.4f} {k:.4f} {-k:.4f} {r:.4f} 0 {r:.4f} z"
        )
    uses = list(pc_el.iter(f"{NS}use"))
    xs = [float(u.attrib["x"]) for u in uses]
    ys = [float(u.attrib["y"]) for u in uses]
    old_cx = 0.5 * (min(xs) + max(xs))
    old_cy = 0.5 * (min(ys) + max(ys))
    new_cx = 0.5 * (box_x0 + box_x1) + 2.0
    new_cy = 0.5 * (box_y0 + box_y1) + y_bias
    for u in uses:
        ux = new_cx + (float(u.attrib["x"]) - old_cx) * scale_s
        uy = new_cy + (float(u.attrib["y"]) - old_cy) * scale_s
        u.attrib["x"] = f"{ux:.4f}"
        u.attrib["y"] = f"{uy:.4f}"


def build_figure3(out_dir: Path) -> None:
    tree = ET.parse(BACKUP_FIG_DIR / "Figure3_cci.svg")
    root = tree.getroot()
    fig_g = root.find(f'{NS}g[@id="figure_1"]')

    # 2a. Fix blue 'Spike' header in 3a (axes_1) and 3b (axes_9) -> neutral dark #181818
    for aid in ("axes_1", "axes_9"):
        ax_el = fig_g.find(f'{NS}g[@id="{aid}"]')
        for t in ax_el.iter(f"{NS}text"):
            if "".join(t.itertext()).strip() == "Spike":
                st = parse_style(t.attrib.get("style"))
                st["fill"] = "#181818"
                t.attrib["style"] = format_style(st)

    # 2b. Remove zoom-in insets (axes_15, axes_16) and ROI boxes (patch_83 in axes_13, patch_89 in axes_14)
    for aid in ("axes_15", "axes_16"):
        el = fig_g.find(f'{NS}g[@id="{aid}"]')
        if el is not None:
            fig_g.remove(el)
    for aid, pid in [("axes_13", "patch_83"), ("axes_14", "patch_89")]:
        ax_el = fig_g.find(f'{NS}g[@id="{aid}"]')
        p_el = ax_el.find(f'{NS}g[@id="{pid}"]')
        if p_el is not None:
            ax_el.remove(p_el)

    # 2c. Widen 3c Control (axes_13) & Tamoxifen (axes_14) from 171.07 pt -> 216.0 pt (x = 25.92 .. 241.92)
    #     and slightly expand height to 151.0 pt (Control y=689..840, Tamoxifen y=851..1002),
    #     scaling & centering both brain sections uniformly (equal aspect ratio preserved!).
    c_x0, c_x1 = 25.92, 241.92  # width = 216.0 pt (+26.3% wider box)
    set_box_patches_and_clip(
        fig_g, root, "axes_13", "patch_78",
        ("patch_79", "patch_80", "patch_81", "patch_82"),
        "p47916477d9", c_x0, c_x1, 689.0, 840.0,
    )
    set_box_patches_and_clip(
        fig_g, root, "axes_14", "patch_84",
        ("patch_85", "patch_86", "patch_87", "patch_88"),
        "p80ab366e8a", c_x0, c_x1, 851.0, 1002.0,
    )

    pc26 = fig_g.find(f'{NS}g[@id="axes_13"]/{NS}g[@id="PathCollection_26"]')
    pc27 = fig_g.find(f'{NS}g[@id="axes_14"]/{NS}g[@id="PathCollection_27"]')
    rescale_and_center_spots(pc26, c_x0, c_x1, 689.0, 840.0, scale_s=1.07, radius_pt=1.18, y_bias=3.0)
    rescale_and_center_spots(pc27, c_x0, c_x1, 851.0, 1002.0, scale_s=1.09, radius_pt=1.20, y_bias=2.5)

    # Reposition 'Control' and 'Tamoxifen' top-left corner labels cleanly inside the widened boxes
    for aid, ty_new in [("axes_13", 703.0), ("axes_14", 865.0)]:
        ax_el = fig_g.find(f'{NS}g[@id="{aid}"]')
        for t in ax_el.iter(f"{NS}text"):
            tx_new = c_x0 + 7.5
            t.attrib["x"] = f"{tx_new:.4f}"
            t.attrib["y"] = f"{ty_new:.4f}"
            t.attrib["transform"] = f"rotate(-0 {tx_new:.4f} {ty_new:.4f})"

    # Shift 3c colorbar (axes_17) right by +45.0 pt (matching +44.93 pt width increase of 3c)
    dx_cb = 45.0
    ax17 = fig_g.find(f'{NS}g[@id="axes_17"]')
    ax17.attrib["transform"] = f"translate({dx_cb} 0)"

    # Shift 3d label ('d', text_220) and 3d spatial network (inside axes_18) right by +38.0 pt
    # into the 68.7 pt empty gap before axes_19's y-tick labels, keeping 3d's legend nicely centered!
    dx_d = 38.0
    t220 = fig_g.find(f'{NS}g[@id="text_220"]/{NS}text')
    old_dx = float(t220.attrib["x"])
    old_dy = float(t220.attrib["y"])
    t220.attrib["x"] = f"{old_dx + dx_d:.4f}"
    t220.attrib["transform"] = f"rotate(-0 {old_dx + dx_d:.4f} {old_dy:.4f})"

    ax18 = fig_g.find(f'{NS}g[@id="axes_18"]')
    for ch in ax18:
        cid = ch.attrib.get("id", "")
        if cid.startswith("PathCollection_") or cid.startswith("line2d_"):
            ch.attrib["transform"] = f"translate({dx_d} 0)"
        elif cid.startswith("legend"):
            ch.attrib["transform"] = "translate(16.0 0)"
    # Also widen clipPath pc079b4c96b in <defs> so shifted network spots/lines are never clipped
    for cp in root.findall(f".//{NS}clipPath[@id='pc079b4c96b']"):
        ch = list(cp)[0]
        ct = ch.tag.split("}")[-1]
        if ct == "rect":
            ch.attrib["width"] = f"{float(ch.attrib['width']) + dx_d + 20.0:.4f}"
        elif ct == "path":
            nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", ch.attrib.get("d", ""))]
            if nums:
                x0, x1 = min(nums[0::2]), max(nums[0::2]) + dx_d + 20.0
                y0, y1 = min(nums[1::2]), max(nums[1::2])
                ch.attrib["d"] = f"M {x0:.4f} {y0:.4f} L {x1:.4f} {y0:.4f} L {x1:.4f} {y1:.4f} L {x0:.4f} {y1:.4f} z"

    svg_out = out_dir / "Figure3_cci.svg"
    tree.write(svg_out, encoding="utf-8", xml_declaration=True)

    render_svg_tree_to_pdf_png(
        root,
        pdf_out=out_dir / "Figure3_cci.pdf",
        png_out=out_dir / "Figure3_cci.png",
        dpi=350,
    )

    # Build .drawio
    root_nolbl = copy.deepcopy(root)
    fg_nolbl = root_nolbl.find(f'{NS}g[@id="figure_1"]')
    for tid in ("text_217", "text_218", "text_219", "text_220", "text_221", "text_222"):
        el = fg_nolbl.find(f'{NS}g[@id="{tid}"]')
        if el is not None:
            fg_nolbl.remove(el)
    buf = io.BytesIO()
    ET.ElementTree(root_nolbl).write(buf, encoding="utf-8", xml_declaration=True)

    pt_to_du = 100.0 / 72.0
    fig3_labels_px = [
        ("a", 18.0, 27.1),
        ("b", 18.0, 500.2),
        ("c", 18.0, 917.7),
        ("d", 378.0 + dx_d * pt_to_du, 917.7),
        ("e", 1220.4, 917.7),
        ("f", 1220.4, 1142.6),
    ]
    write_drawio_from_nolabel_svg(
        buf.getvalue(),
        width_in=18.0,
        height_in=14.6,
        panel_labels_px=fig3_labels_px,
        diagram_id="Figure3_cci_v4",
        diagram_name="Figure 3 CCI",
        out_path=out_dir / "Figure3_cci.drawio",
    )
    print("Built Figure3_cci.{svg,pdf,png,drawio}")


# =============================================================================
# 3. Update Figure 5 (Figure5_generalization)
# =============================================================================
FILL_COLOR = {
    "Spike": "#B5D1E6",
    "No-Graph": "#FFD7A0",
    "Graph-Free": "#DBC9E0",
    "Mean-shift": "#A8CBBC",
    "CellOT": "#FFDB63",
    "Identity": "#C7CBD0",
}
EDGE_COLOR = {
    "Spike": "#3570A4",
    "No-Graph": "#CC7A22",
    "Graph-Free": "#7E5290",
    "Mean-shift": "#3F7F66",
    "CellOT": "#B8860B",
    "Identity": "#666D75",
}
DISPLAY_NAME = {
    "Spike": "Spike",
    "No-Graph": "No-graph",
    "Graph-Free": "Graph-free",
    "Mean-shift": "Mean-shift",
    "CellOT": "CellOT",
    "Identity": "Identity",
}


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


def build_figure5(out_dir: Path) -> None:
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

    exp1_overall = pd.read_csv(DRUG_OUT / "key_exp1_spatial_niche_benchmark_20261130/overall_gamma_summary.csv")
    exp1_scaf = pd.read_csv(DRUG_OUT / "key_exp1_spatial_niche_benchmark_20261130/per_scaffold_gamma_summary.csv")
    exp2a_fold = pd.read_csv(DRUG_OUT / "key_exp2a_gse203424_cross_animal_20261130/per_fold_summary.csv")
    exp2b_ds = pd.read_csv(DRUG_OUT / "key_exp2b_singlecell_spatial_20261130/per_dataset_summary.csv")
    exp2b_fold = pd.read_csv(DRUG_OUT / "key_exp2b_singlecell_spatial_20261130/per_fold_summary.csv")
    exp2b_scale = pd.read_csv(DRUG_OUT / "key_exp2b_singlecell_spatial_20261130/singlecell_scalability.csv")

    cmap_div = LinearSegmentedColormap.from_list("spike_div", ["#2B6296", "#7FB0D6", "#F6F7F8", "#E39576", "#A93529"])
    cmap_seq_blue = LinearSegmentedColormap.from_list("spike_seq_blue", ["#EEF6FA", "#B5D1E6", "#5F97B4", "#296E8D", "#153E5C"])
    cmap_seq_plum = LinearSegmentedColormap.from_list("spike_seq_plum", ["#F6F1F8", "#DBC9E0", "#B486C2", "#844898", "#4A1C60"])

    # Exact Dec 1 22:38 dimensions & vertical scaling
    fig_w, fig_h = 16.6, 12.4
    sy = 13.8 / 12.4
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=350)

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

    # ROW 1 (exact Dec 1 22:38 bounds: 8.60 in .. 11.567 in)
    r1_bot = 8.60 / fig_h
    r1_h = 0.215 * sy
    r1_top = r1_bot + r1_h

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

    ax_a0 = fig.add_axes([0.016, r1_bot + 0.012 * sy, 0.062, r1_h - 0.024 * sy])
    ax_a0.scatter(coords_bg[:, 0], coords_bg[:, 1], s=2.2, c="#DCE2E8", linewidths=0, rasterized=True)
    ax_a0.scatter(coords_te[:, 0], coords_te[:, 1], s=2.8, c=FILL_COLOR["Spike"], edgecolors="none", rasterized=True)
    bx0, bx1 = coords_te[:, 0].min() - 60, coords_te[:, 0].max() + 60
    by0, by1 = coords_te[:, 1].min() - 60, coords_te[:, 1].max() + 60
    ax_a0.add_patch(mpatches.Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, edgecolor=EDGE_COLOR["Spike"], linewidth=1.1, linestyle="--"))
    ax_a0.set_aspect("equal")
    ax_a0.invert_yaxis()
    ax_a0.axis("off")
    ax_a0.set_title("PSAPP", fontsize=10.5, pad=4, color="#222222")

    im_a = None
    for idx_s, (stitle, vals_rec) in enumerate([("Ground truth", v_gt), ("Spike", v_sp), ("Graph-free", v_gf)]):
        x_s = 0.082 + idx_s * 0.062
        ax_s = fig.add_axes([x_s, r1_bot + 0.008 * sy, 0.058, r1_h - 0.020 * sy])
        ax_s.axis("off")
        ax_s.scatter(coords_te[~is_rec, 0], coords_te[~is_rec, 1], s=7.0, c="#DCE2E9", linewidths=0, zorder=2)
        im_a = ax_s.scatter(coords_te[is_rec, 0], coords_te[is_rec, 1], s=17.0, c=vals_rec, cmap=cmap_div, vmin=-vmax_a, vmax=vmax_a, edgecolors="#333333", linewidths=0.25, zorder=4)
        ax_s.set_xlim(bx0, bx1)
        ax_s.set_ylim(by1, by0)
        ax_s.set_title(stitle, fontsize=10.2, pad=4, color="#111111")
        if idx_s < 2:
            sep_x = x_s + 0.060
            fig.add_artist(mlines.Line2D([sep_x, sep_x], [r1_bot + 0.022 * sy, r1_top - 0.018 * sy], transform=fig.transFigure, color="#E5E9EF", linewidth=0.60, zorder=1))

    ax_cb_a = fig.add_axes([0.270, r1_bot + 0.024 * sy, 0.0072, r1_h - 0.048 * sy])
    cb_a = fig.colorbar(im_a, cax=ax_cb_a, orientation="vertical")
    cb_a.set_ticks([-round(vmax_a, 2), 0.0, round(vmax_a, 2)])
    cb_a.ax.tick_params(labelsize=8.8, length=2.0, pad=1.5)
    cb_a.outline.set_visible(False)
    cb_a.set_label("Dual-axis shift\n(ΔM1 − ΔM2)", fontsize=9.4, labelpad=2.5)

    ax_b1 = fig.add_axes([0.382, r1_bot, 0.132, r1_h])
    ax_b2 = fig.add_axes([0.556, r1_bot, 0.132, r1_h])
    m_exp1 = ["Spike", "No-Graph", "Graph-Free", "Mean-shift", "Identity"]
    gammas = [0.0, 0.25, 0.5, 0.75, 1.0]
    markers_m = {"Spike": "o", "No-Graph": "s", "Graph-Free": "^", "Mean-shift": "D", "Identity": "v"}
    ls_m = {"Spike": "-", "No-Graph": "-", "Graph-Free": "-", "Mean-shift": "--", "Identity": ":"}

    style_box(ax_b1)
    for m in m_exp1:
        means = [exp1_overall[(exp1_overall["method"] == m) & (exp1_overall["gamma"] == g)]["cf_niche_spot_rmse"].iloc[0] for g in gammas]
        ax_b1.plot(gammas, means, color=EDGE_COLOR[m], linestyle=ls_m[m], marker=markers_m[m], markersize=6.2 if m == "Spike" else 5.0, markerfacecolor=FILL_COLOR[m], markeredgecolor=EDGE_COLOR[m], markeredgewidth=0.95, linewidth=2.3 if m == "Spike" else 1.55, zorder=6 if m == "Spike" else 4)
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
        if m in ("Spike", "No-Graph", "Graph-Free"):
            ax_b2.fill_between(gammas_pos, means_arr - sems_arr, means_arr + sems_arr, color=FILL_COLOR[m], alpha=0.38 if m == "Spike" else 0.22, linewidth=0, zorder=2)
        ax_b2.plot(gammas_pos, means_arr, color=EDGE_COLOR[m], linestyle=ls_m[m], marker=markers_m[m], markersize=6.2 if m == "Spike" else 5.0, markerfacecolor=FILL_COLOR[m], markeredgecolor=EDGE_COLOR[m], markeredgewidth=0.95, linewidth=2.3 if m == "Spike" else 1.55, zorder=6 if m == "Spike" else 4)
    ax_b2.set_ylabel("Within-receiver r ↑", fontsize=11.5, labelpad=3)
    ax_b2.set_xlabel("Gating fraction γ", fontsize=11.2, labelpad=4)
    ax_b2.set_xticks(gammas_pos)
    ax_b2.set_xticklabels(["0.25", "0.5", "0.75", "1.0"], fontsize=10.2)
    ax_b2.set_xlim(0.21, 1.04)
    ax_b2.set_ylim(-0.04, 0.64)
    ax_b2.tick_params(axis="y", labelsize=10.2)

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
            ax_sub.errorbar(mean_v, i, xerr=sem_v, fmt="none", ecolor="#222222", elinewidth=0.95, capsize=2.8, capthick=0.9, zorder=5)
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

    # ROW 2 (exact Dec 1 22:38 bounds: 4.56 in .. 7.5546 in)
    r2_bot = 4.56 / fig_h
    r2_h = 0.217 * sy
    m_exp2 = ["Spike", "No-Graph", "Graph-Free", "Mean-shift", "CellOT", "Identity"]

    ax_d = fig.add_axes([0.052, r2_bot, 0.215, r2_h])
    style_box(ax_d, grid_axis="y")
    ax_d.axhline(0.5, color="#777777", linestyle="--", linewidth=0.80, zorder=1)
    for i, m in enumerate(m_exp2):
        vals_all = exp2a_fold[exp2a_fold["method"] == m]["response_direction_auroc"].to_numpy()
        bp = ax_d.boxplot([vals_all], positions=[i], widths=0.52, patch_artist=True, showfliers=False, whis=(0, 100), zorder=3)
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

    # Panel e: MERFISH map + zoom inset + 2D Pareto scatter WITH DIRECT METHOD LABELS
    p_mer_in = DRUG_EXP / "key_exp2b_singlecell_spatial_20261130/inputs/MERFISH_MouseBrain_LPS/F1/test.source.npz"
    p_mer_runs = DRUG_EXP / "key_exp2b_singlecell_spatial_20261130/runs/MERFISH_MouseBrain_LPS/F1/Spike"
    with np.load(p_mer_in, allow_pickle=True) as zm:
        m_mask = zm["sections"].astype(str) == "MsBrainAgingSpatialDonor_6"
        m_coords = zm["coords"][m_mask]
        m_x0 = zm["x"][m_mask]
    m_pred = np.mean([np.load(p_mer_runs / f"seed_{s}" / "test_pred.npz", allow_pickle=True)["X"][m_mask] for s in (41, 42, 43)], axis=0)
    m_shift = np.linalg.norm(m_pred - m_x0, axis=1) / np.sqrt(m_x0.shape[1])
    vmin_m, vmax_m = float(np.percentile(m_shift, 3)), float(np.percentile(m_shift, 98))

    ax_e_map = fig.add_axes([0.284, r2_bot + 0.006 * sy, 0.126, r2_h - 0.012 * sy])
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

    ax_e_ins = fig.add_axes([0.368, r2_bot + 0.010 * sy, 0.040, 0.064 * sy])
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

    ax_cb_e = fig.add_axes([0.414, r2_bot + 0.028 * sy, 0.0070, r2_h - 0.056 * sy])
    cb_e = fig.colorbar(im_e, cax=ax_cb_e, orientation="vertical")
    cb_e.set_ticks([round(vmin_m, 2), round(vmax_m, 2)])
    cb_e.ax.tick_params(labelsize=8.6, length=1.8, pad=1.4)
    cb_e.outline.set_visible(False)
    cb_e.set_label("LPS shift RMS", fontsize=9.2, labelpad=2.0)

    ax_e_sc = fig.add_axes([0.492, r2_bot, 0.132, r2_h])
    style_box(ax_e_sc)
    mer_fd = exp2b_fold[exp2b_fold["dataset"] == "MERFISH_MouseBrain_LPS"]
    means_5e: dict[str, tuple[float, float]] = {}
    for m in m_exp2:
        sub = mer_fd[mer_fd["method"] == m]
        xs = sub["standardized_response_rmse"].to_numpy()
        ys = sub["response_direction_auroc"].to_numpy()
        xm, ym = float(np.mean(xs)), float(np.mean(ys))
        xsd, ysd = float(np.std(xs, ddof=1)), float(np.std(ys, ddof=1))
        means_5e[m] = (xm, ym)
        ax_e_sc.scatter(xs, ys, s=16, facecolor=FILL_COLOR[m], edgecolor=EDGE_COLOR[m], linewidth=0.5, alpha=0.65, zorder=3)
        ax_e_sc.errorbar(xm, ym, xerr=xsd, yerr=ysd, fmt="none", ecolor=EDGE_COLOR[m], elinewidth=1.0, capsize=2.5, zorder=4)
        ax_e_sc.scatter([xm], [ym], s=85 if m == "Spike" else 65, marker="o", facecolor=FILL_COLOR[m], edgecolor=EDGE_COLOR[m], linewidth=1.35, zorder=6 if m == "Spike" else 5)

    ax_e_sc.set_xlim(0.11, 0.295)
    ax_e_sc.set_ylim(0.46, 0.952)
    ax_e_sc.set_xlabel("Std. response RMSE ↓", fontsize=11.0, labelpad=4)
    ax_e_sc.set_ylabel("Direction AUC ↑", fontsize=11.2, labelpad=2)
    ax_e_sc.tick_params(labelsize=9.8)

    # Non-overlapping direct method callouts in Figure 5e
    callout_specs = {
        "Spike":      ((0.168, 0.930), "left",  "center", 4.6),
        "No-Graph":   ((0.192, 0.890), "left",  "center", 4.1),
        "Mean-shift": ((0.198, 0.838), "left",  "center", 4.1),
        "Graph-Free": ((0.115, 0.786), "left",  "center", 4.1),
        "CellOT":     ((0.214, 0.734), "right", "center", 4.2),
        "Identity":   ((0.228, 0.542), "right", "center", 4.1),
    }
    for m, ((tx, ty), ha_align, va_align, shrink_b) in callout_specs.items():
        xm, ym = means_5e[m]
        ax_e_sc.annotate(
            DISPLAY_NAME[m],
            xy=(xm, ym),
            xytext=(tx, ty),
            ha=ha_align,
            va=va_align,
            fontsize=8.7,
            fontweight="normal",
            color="#181818",
            arrowprops=dict(
                arrowstyle="-",
                color=EDGE_COLOR[m],
                lw=0.78,
                shrinkA=1.2,
                shrinkB=shrink_b,
            ),
            zorder=8,
        )

    # Panel f: Human BCC 10x Xenium
    p_xen_in = DRUG_EXP / "key_exp2b_singlecell_spatial_20261130/inputs/Xenium_HumanBCC_PD1/F1_test_su007/test.source.npz"
    p_xen_runs = DRUG_EXP / "key_exp2b_singlecell_spatial_20261130/runs/Xenium_HumanBCC_PD1/F1_test_su007/Spike"
    with np.load(p_xen_in, allow_pickle=True) as zx:
        x_coords = zx["coords"]
        x_x0 = zx["x"]
    x_pred = np.mean([np.load(p_xen_runs / f"seed_{s}" / "test_pred.npz", allow_pickle=True)["X"] for s in (41, 42, 43)], axis=0)
    x_shift = np.linalg.norm(x_pred - x_x0, axis=1) / np.sqrt(x_x0.shape[1])
    vmin_x, vmax_x = float(np.percentile(x_shift, 3)), float(np.percentile(x_shift, 98))

    ax_f_map = fig.add_axes([0.642, r2_bot + 0.006 * sy, 0.124, r2_h - 0.012 * sy])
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

    ax_f_ins = fig.add_axes([0.725, r2_bot + 0.010 * sy, 0.040, 0.064 * sy])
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

    ax_cb_f = fig.add_axes([0.770, r2_bot + 0.028 * sy, 0.0070, r2_h - 0.056 * sy])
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
            ax_sub.bar(i, mv, width=0.70, facecolor=FILL_COLOR[m], edgecolor=EDGE_COLOR[m], linewidth=0.95, hatch="///" if m == "Identity" else None, zorder=3)
            ax_sub.errorbar(i, mv, yerr=sem_f, fmt="none", ecolor="#222222", elinewidth=0.85, capsize=2.0, zorder=5)
            ax_sub.scatter(np.full_like(fvals, i), fvals, s=11, color="#222222", alpha=0.72, zorder=4)
        ax_sub.set_ylim(*ylims)
        ax_sub.set_xlim(-0.65, len(m_exp2) - 0.35)
        ax_sub.set_xticks([])
        ax_sub.set_title(y_lbl, fontsize=10.3, pad=5, color="#181818")
        ax_sub.tick_params(axis="y", labelsize=9.5, pad=1.5)

    # ROW 3 (exact Dec 1 22:38 bounds: 0.50 in .. 3.467 in)
    r3_bot = 0.50 / fig_h
    r3_h = 0.215 * sy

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

    l1 = ax_h1.plot(cells_k, t_train, color=EDGE_COLOR["Spike"], linestyle="-", marker="o", markersize=6.2, markerfacecolor=FILL_COLOR["Spike"], markeredgecolor=EDGE_COLOR["Spike"], markeredgewidth=1.0, linewidth=2.2, label="200-step train", zorder=5)
    l2 = ax_h1_r.plot(cells_k, t_graph_inf, color=EDGE_COLOR["No-Graph"], linestyle="--", marker="D", markersize=5.4, markerfacecolor=FILL_COLOR["No-Graph"], markeredgecolor=EDGE_COLOR["No-Graph"], markeredgewidth=1.0, linewidth=1.9, label="Graph + infer", zorder=4)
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
    ax_h2.scatter(cells_k, edges_k, s=bubble_sizes, facecolor=FILL_COLOR["Spike"], edgecolor=EDGE_COLOR["Spike"], linewidth=1.25, alpha=0.88, zorder=5)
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

    # Exact Dec 1 22:38 panel label coordinates
    label_specs = [
        ("a", 0.010, 1.0 - 52.9 / 1240.0),
        ("b", 0.336, 1.0 - 52.9 / 1240.0),
        ("c", 0.708, 1.0 - 52.9 / 1240.0),
        ("d", 0.010, 1.0 - 455.6 / 1240.0),
        ("e", 0.278, 1.0 - 455.6 / 1240.0),
        ("f", 0.636, 1.0 - 455.6 / 1240.0),
        ("g", 0.010, 1.0 - 864.3 / 1240.0),
        ("h", 0.472, 1.0 - 864.3 / 1240.0),
    ]

    svg_buf = io.BytesIO()
    fig.savefig(svg_buf, format="svg")
    fig5_labels_px = [
        (ltr, fx * 1660.0, (1.0 - fy) * 1240.0 - 5.0)
        for ltr, fx, fy in label_specs
    ]
    write_drawio_from_nolabel_svg(
        svg_buf.getvalue(),
        width_in=fig_w,
        height_in=fig_h,
        panel_labels_px=fig5_labels_px,
        diagram_id="figure5",
        diagram_name="Figure 5 — Niche benchmark and single-cell cross-individual generalization",
        out_path=out_dir / "Figure5_generalization.drawio",
    )

    for ltr, fx, fy in label_specs:
        fig.text(fx, fy, ltr, fontsize=20.0, fontweight="bold", ha="left", va="top", color="#000000")

    fig.savefig(out_dir / "Figure5_generalization.pdf")
    fig.savefig(out_dir / "Figure5_generalization.svg")
    fig.savefig(out_dir / "Figure5_generalization.png", dpi=350)
    plt.close(fig)
    print("Built Figure5_generalization.{svg,pdf,png,drawio}")


if __name__ == "__main__":
    build_figure2(PREVIEW_DIR)
    build_figure3(PREVIEW_DIR)
    build_figure5(PREVIEW_DIR)
