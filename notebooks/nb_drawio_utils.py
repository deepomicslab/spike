"""Render individual panels and assemble them as layers in a new draw.io document."""
from __future__ import annotations

import base64
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

# Consistent Nature-style palette across Figures 1-6
PALETTE = {
    "Spike": "#2B6296",
    "Full": "#2B6296",
    "State": "#C85A32",
    "scGPT": "#7B5AA6",
    "scGen": "#3B8C66",
    "CellOT": "#C68B2C",
    "Identity": "#7A7F86",
    "Mean-shift": "#A7AEB8",
    "CONCERT": "#2A8C96",
    "No-graph": "#D97724",
    "Non-spatial": "#B84739",
    "LR-shuffled": "#8C6BB1",
    "Input-skip": "#D97724",
    "Observed": "#222222",
    "Control": "#7A7F86",
    "Treated": "#C85A32",
    "Ground truth": "#222222",
    "Target": "#C85A32",
    "Source": "#7A7F86",
}


def apply_nature_style():
    # Make panel styling independent of any previous notebook in a shared kernel.
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.0,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7.0,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.2,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "spike",
        "savefig.transparent": False,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def vector_heatmap(ax, values, **scale):
    """Center all cells on integer ticks and put row zero at the top."""
    import numpy as np
    rows, cols = values.shape
    m = ax.pcolormesh(np.arange(cols+1)-0.5, np.arange(rows+1)-0.5, values,
                      shading="flat", edgecolors="face", linewidth=0.04,
                      antialiased=False, rasterized=False, **scale)
    ax.set_xlim(-0.5, cols-0.5)
    ax.set_ylim(rows-0.5, -0.5)
    ax.set_aspect("auto")
    return m


def assert_vector(raw):
    """Reject raster references, external assets and broken internal links."""
    import re
    svg = ET.fromstring(raw)
    if not svg.tag.endswith("}svg"):
        raise ValueError("Expected SVG")
    names = {el.get("id") for el in svg.iter() if el.get("id")}
    targets = set()
    for el in svg.iter():
        if el.tag.split("}")[-1] in {"image","foreignObject","feImage","script"}:
            raise ValueError("Non-vector SVG element")
        for key, val in el.attrib.items():
            if key.split("}")[-1] == "href":
                if not val.startswith("#"):
                    raise ValueError("External reference")
                targets.add(val[1:])
    text = raw.decode("utf8")
    if "data:image" in text or "@import" in text:
        raise ValueError("Nested bitmap or remote style")
    for val in re.findall(r"url\(([^)]*)\)", text):
        if not val.startswith("#"):
            raise ValueError("External paint source")
        targets.add(val[1:])
    if targets - names:
        raise ValueError(f"Missing SVG references: {targets - names}")


def save_panel(fig, out_dir: Path, stem: str, embed_kind: str = "svg", png_dpi: int = 600, bounds="tight", close=True):
    """Write the live plot as native vector geometry. PNGs are only used for local QA."""
    if embed_kind != "svg":
        raise ValueError("Only native SVG panels can be embedded")
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    for ax in fig.axes:
        ax.set_rasterization_zorder(None)
        for artist in ax.collections:
            artist.set_rasterized(False)
        if ax.images:
            raise ValueError(f"{stem} has a bitmap artist")
    opts = dict(bbox_inches=bounds, pad_inches=0.03, facecolor="white")
    fig.savefig(png_path, dpi=png_dpi, **opts)
    fig.savefig(svg_path, metadata={"Date": None}, **opts)
    assert_vector(svg_path.read_bytes())
    fig.savefig(svg_path.with_suffix(".pdf"), **opts, metadata={"CreationDate": None, "ModDate": None})
    if close:
        plt.close(fig)
    return {"embed_kind":"svg", "embed_path":str(svg_path), "png_path":str(png_path)}


def _data_uri(path: Path) -> str:
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    if path.suffix.lower() == ".svg":
        assert_vector(raw)
        # mxGraph uses semicolons to separate style attributes. Its image
        # field expects a comma before the payload and supplies base64 itself.
        return f"data:image/svg+xml,{b64}"
    raise ValueError(f"Unsupported embed suffix: {path.suffix}")


def assemble_drawio(
    page_w: float,
    page_h: float,
    tab_name: str,
    panels: list[dict[str, Any]],
    out_drawio: Path,
    out_preview_png: Path | None = None,
    preview_scale: float = 3.0,
    fill_boxes: bool = False,
) -> dict[str, Any]:
    """Assemble a clean programmatic .drawio with one layer per panel and embedded vector panels.

    Each panel dict has:
      letter: str (e.g. 'a')
      embed_path: Path | str (.svg)
      png_path: Path | str (for composite preview PNG)
      x, y, w, h: float (in pt on page_w x page_h canvas)
      label_dx, label_dy: optional offset for panel letter (default (-2, -10))
    """
    out_drawio.parent.mkdir(parents=True, exist_ok=True)

    mxfile = ET.Element("mxfile", {
        "host": "Electron",
        "agent": "Spike vector export",
        "compressed": "false",
    })
    diagram = ET.SubElement(mxfile, "diagram", {
        "id": tab_name,
        "name": tab_name,
    })
    model = ET.SubElement(diagram, "mxGraphModel", {
        "dx": "0",
        "dy": "0",
        "grid": "0",
        "background": "#FFFFFF",
        "adaptiveColors": "none",
        "gridSize": "10",
        "guides": "1",
        "tooltips": "1",
        "connect": "1",
        "arrows": "1",
        "fold": "1",
        "page": "1",
        "pageScale": "1",
        "pageWidth": str(int(round(page_w))),
        "pageHeight": str(int(round(page_h))),
        "math": "0",
        "shadow": "0",
    })
    # Figures exported through diagrams.net use the entire image box.
    if fill_boxes:
        model.set("data-panel-fit", "stretch")
    root = ET.SubElement(model, "root")
    ET.SubElement(root, "mxCell", {"id": "0"})
    ET.SubElement(root, "mxCell", {"id": "1", "parent": "0", "value": "Background"})

    summary_panels = []
    for p in panels:
        letter = p["letter"]
        lid = f"layer_{letter}"
        ET.SubElement(root, "mxCell", {"id": lid, "parent": "0", "value": f"Panel {letter}" if letter.strip() else "Legend"})

        # Panel letter (editable Nature bold lowercase)
        lx = p["x"] + p.get("label_dx", -2.0)
        ly = p["y"] + p.get("label_dy", -11.0)
        lbl = ET.SubElement(root, "mxCell", {
            "id": f"panel_{letter}_label",
            "parent": lid,
            "value": letter,
            "vertex": "1",
            "style": "text;html=0;strokeColor=none;fillColor=none;fontFamily=Arial;fontSize=10;fontStyle=1;align=left;verticalAlign=top;spacing=0;fontColor=#000000;",
        })
        ET.SubElement(lbl, "mxGeometry", {
            "x": f"{lx:.2f}",
            "y": f"{ly:.2f}",
            "width": "14",
            "height": "12",
            "as": "geometry",
        })

        # Embedded programmatic SVG
        ep = Path(p["embed_path"])
        uri = _data_uri(ep)
        img_cell = ET.SubElement(root, "mxCell", {
            "id": f"panel_{letter}_img",
            "parent": lid,
            "value": "",
            "vertex": "1",
            "style": f"shape=image;verticalLabelPosition=bottom;labelBackgroundColor=default;verticalAlign=top;aspect=fixed;imageAspect=0;image={uri};",
        })
        ET.SubElement(img_cell, "mxGeometry", {
            "x": f"{p['x']:.2f}",
            "y": f"{p['y']:.2f}",
            "width": f"{p['w']:.2f}",
            "height": f"{p['h']:.2f}",
            "as": "geometry",
        })
        # The editable letter stays above the opaque SVG page in the editor.
        root.remove(lbl)
        if letter.strip():
            root.append(lbl)
        summary_panels.append({
            "letter": letter,
            "format": ep.suffix.lstrip("."),
            "file": ep.name,
            "bytes": ep.stat().st_size,
            "bbox": [p["x"], p["y"], p["w"], p["h"]],
        })

    ET.indent(mxfile, space="  ")
    ET.ElementTree(mxfile).write(out_drawio, encoding="utf-8", xml_declaration=True)

    if panels:
        paper_pdf(panels, page_w, page_h, out_drawio.with_suffix(".pdf"), fill_boxes)

    if fill_boxes and out_preview_png is not None:
        import pymupdf as pdf
        out_preview_png.parent.mkdir(parents=True, exist_ok=True)
        with pdf.open(out_drawio.with_suffix(".pdf")) as doc:
            doc[0].get_pixmap(matrix=pdf.Matrix(preview_scale, preview_scale)).save(out_preview_png)
    # Render composite preview PNG for visual QA
    elif out_preview_png is not None:
        out_preview_png.parent.mkdir(parents=True, exist_ok=True)
        cw = int(round(page_w * preview_scale))
        ch = int(round(page_h * preview_scale))
        canvas = Image.new("RGB", (cw, ch), "white")
        draw = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", int(round(10 * preview_scale)))
        except Exception:
            font = ImageFont.load_default()
        for p in panels:
            pp = Path(p["png_path"])
            im = Image.open(pp).convert("RGBA")
            tw = max(1, int(round(p["w"] * preview_scale)))
            th = max(1, int(round(p["h"] * preview_scale)))
            # Fit inside target box preserving aspect ratio
            im.thumbnail((tw, th), Image.Resampling.LANCZOS)
            px = int(round(p["x"] * preview_scale))
            py = int(round(p["y"] * preview_scale))
            bg = Image.new("RGB", im.size, "white")
            bg.paste(im, mask=im.split()[3])
            canvas.paste(bg, (px, py))
            lx = int(round((p["x"] + p.get("label_dx", -2.0)) * preview_scale))
            ly = int(round((p["y"] + p.get("label_dy", -11.0)) * preview_scale))
            draw.text((lx, ly), p["letter"], fill=(0, 0, 0), font=font)
        canvas.save(out_preview_png)

    return {"drawio": str(out_drawio), "preview_png": str(out_preview_png) if out_preview_png else None, "panels": summary_panels}


def paper_pdf(panels, width, height, path, fill_boxes=False):
    """Use the draw.io geometry and the vector panel from this run."""
    import pymupdf as pdf

    with pdf.open() as doc:
        page = doc.new_page(width=width, height=height)
        for p in panels:
            x, y = p["x"], p["y"]
            source = Path(p["embed_path"])
            with pdf.open(source.with_suffix(".pdf")) as panel:
                if panel[0].get_images(full=True):
                    raise ValueError(f"PDF has a raster image: {source}")
                w, h = panel[0].rect.width, panel[0].rect.height
                scale = min(p["w"] / w, p["h"] / h)
                box = (p["w"], p["h"]) if fill_boxes else (w*scale, h*scale)
                page.show_pdf_page(pdf.Rect(x, y, x+box[0], y+box[1]), panel, 0,
                                   keep_proportion=not fill_boxes)
            if p["letter"].strip():
                page.insert_text((x+p.get("label_dx", -2), y+p.get("label_dy", -11)+(14 if fill_boxes else 9)),
                                 p["letter"], fontname="hebo", fontsize=10)
        doc.save(path, garbage=4, deflate=True, no_new_id=True)
