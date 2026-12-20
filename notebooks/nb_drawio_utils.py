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


def save_panel(fig, out_dir: Path, stem: str, embed_kind: str = "svg", png_dpi: int = 600):
    """Save a panel figure to both SVG (if vector) and 600-dpi PNG (for preview / raster embed)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    fig.savefig(png_path, dpi=png_dpi, bbox_inches="tight", pad_inches=0.03)
    svg_path = out_dir / f"{stem}.svg"
    if embed_kind == "svg":
        fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.03, metadata={"Date": None})
        fig.savefig(svg_path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03,
                    dpi=450, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return {"embed_kind": embed_kind, "embed_path": str(svg_path if embed_kind == "svg" else png_path), "png_path": str(png_path)}


def _data_uri(path: Path) -> str:
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    if path.suffix.lower() == ".svg":
        return f"data:image/svg+xml;base64,{b64}"
    elif path.suffix.lower() == ".png":
        return f"data:image/png;base64,{b64}"
    raise ValueError(f"Unsupported embed suffix: {path.suffix}")


def assemble_drawio(
    page_w: float,
    page_h: float,
    tab_name: str,
    panels: list[dict[str, Any]],
    out_drawio: Path,
    out_preview_png: Path | None = None,
    preview_scale: float = 3.0,
) -> dict[str, Any]:
    """Assemble a clean programmatic .drawio with one layer per panel and embedded SVG/PNG images.

    Each panel dict has:
      letter: str (e.g. 'a')
      embed_path: Path | str (.svg or .png)
      png_path: Path | str (for composite preview PNG)
      x, y, w, h: float (in pt on page_w x page_h canvas)
      label_dx, label_dy: optional offset for panel letter (default (-2, -10))
    """
    out_drawio.parent.mkdir(parents=True, exist_ok=True)

    mxfile = ET.Element("mxfile", {
        "host": "Electron",
        "agent": "Spike Programmatic Builder 2026-12-19",
        "compressed": "false",
    })
    diagram = ET.SubElement(mxfile, "diagram", {
        "id": tab_name,
        "name": tab_name,
    })
    model = ET.SubElement(diagram, "mxGraphModel", {
        "dx": "0",
        "dy": "0",
        "grid": "1",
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
    root = ET.SubElement(model, "root")
    ET.SubElement(root, "mxCell", {"id": "0"})
    ET.SubElement(root, "mxCell", {"id": "1", "parent": "0", "value": "Background"})

    summary_panels = []
    for p in panels:
        letter = p["letter"]
        lid = f"layer_{letter}"
        ET.SubElement(root, "mxCell", {"id": lid, "parent": "0", "value": f"Panel {letter}"})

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

        # Embedded programmatic SVG or 600-dpi PNG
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
        summary_panels.append({
            "letter": letter,
            "format": ep.suffix.lstrip("."),
            "file": ep.name,
            "bytes": ep.stat().st_size,
            "bbox": [p["x"], p["y"], p["w"], p["h"]],
        })

    ET.indent(mxfile, space="  ")
    ET.ElementTree(mxfile).write(out_drawio, encoding="utf-8", xml_declaration=True)

    if tab_name in {"Figure4_ablation", "Figure5_cci", "Figure6_regulatory"}:
        paper_pdf(panels, page_w, page_h, out_drawio.with_suffix(".pdf"))

    # Render composite preview PNG for visual QA
    if out_preview_png is not None:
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


def paper_pdf(panels, width, height, path):
    """Use the draw.io geometry and the vector or raster panel from this run."""
    import pymupdf as pdf

    with pdf.open() as doc:
        page = doc.new_page(width=width, height=height)
        for p in panels:
            x, y = p["x"], p["y"]
            source = Path(p["embed_path"])
            if source.suffix == ".svg":
                with pdf.open(source.with_suffix(".pdf")) as panel:
                    w, h = panel[0].rect.width, panel[0].rect.height
                    scale = min(p["w"] / w, p["h"] / h)
                    page.show_pdf_page(pdf.Rect(x, y, x+w*scale, y+h*scale), panel, 0)
            else:
                with Image.open(source) as raster:
                    w, h = raster.size
                scale = min(p["w"] / w, p["h"] / h)
                page.insert_image(pdf.Rect(x, y, x+w*scale, y+h*scale), filename=str(source))
            if p["letter"].strip():
                page.insert_text((x+p.get("label_dx", -2), y+p.get("label_dy", -11)+9),
                                 p["letter"], fontname="hebo", fontsize=10)
        doc.save(path, garbage=4, deflate=True, no_new_id=True)
