"""Preview the embedded panels of Spike's uncompressed draw.io files."""
from __future__ import annotations

from base64 import b64decode, b64encode
from pathlib import Path
import re
from xml.etree import ElementTree as ET

DIRECTORY = Path(__file__).resolve().parent / "drawio"
XLINK = "http://www.w3.org/1999/xlink"
ET.register_namespace("xlink", XLINK)


class Preview:
    """Jupyter displays a self-contained SVG without requiring a drawing application."""

    def __init__(self, items, page=None, fill_boxes=False):
        self.fill_boxes = fill_boxes
        self.items = items
        self.page = page

    def _repr_svg_(self):
        width, height = self.page or (
            max(box[2] for _, _, box in self.items),
            sum(box[3] for _, _, box in self.items) + (len(self.items) - 1) * 8,
        )
        root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg",
                          viewBox=f"0 0 {width} {height}", width="1000", height=str(round(1000 * height / width)),
                          style="max-width:100%;height:auto;background:white")
        ET.SubElement(root, "rect", width="100%", height="100%", fill="white")
        offset = 0
        for kind, value, (x, y, w, h) in self.items:
            if self.page is None:
                x, y = 0, offset
                offset += h + 8
            if kind == "image":
                img = ET.SubElement(root, "image", x=str(x), y=str(y), width=str(w),
                                    height=str(h), preserveAspectRatio="none" if self.fill_boxes else "xMinYMin meet")
                img.set(f"{{{XLINK}}}href", value)
            else:
                label = ET.SubElement(root, "text", x=str(x), y=str(y + (14 if self.fill_boxes else 9)),
                                      style="font:bold 10px Arial,sans-serif;fill:black")
                label.text = value
        return ET.tostring(root, encoding="unicode")


def _preview_uri(cell):
    """Convert an mxGraph SVG style value into a browser data URI."""
    parts = cell.attrib["style"].split(";")
    uri, = (part[6:] for part in parts if part.startswith("image="))
    if not re.fullmatch(r"data:image/svg\+xml,[A-Za-z0-9+/]+=*", uri):
        raise ValueError(f"Invalid draw.io SVG in {cell.get('id')}")
    return uri.replace("svg+xml,", "svg+xml;base64,", 1)


class Figure:
    """Read only image cells and panel letters, using the supplied layout coordinates."""

    def __init__(self, path):
        source = Path(path)
        root = ET.parse(source)
        model = root.find("diagram/mxGraphModel")
        self.print_page = None
        if model is not None and (sheet := model.find("root/mxCell[@id='sheet']")) is not None:
            uri = _preview_uri(sheet)
            size = tuple(float(model.attrib[k]) for k in ("pageWidth", "pageHeight"))
            self.print_page = Preview([("image", uri, (0, 0, *size))], size)
            model = root.find("diagram[@name='Computational examples']/mxGraphModel")
        if model is None:
            raise ValueError(f"Expected an uncompressed figure in {source}")
        self.page = tuple(float(model.attrib[k]) for k in ("pageWidth", "pageHeight"))
        self.fill_boxes = model.get("data-panel-fit") == "stretch"
        self.items, self.panels = [], {}
        for cell in model.findall("root/mxCell"):
            name = re.fullmatch(r"panel_([a-z ])_(img|label)", cell.attrib["id"])
            if not name:
                continue
            letter, kind = name.groups()
            key = letter.strip() or "legend"
            geo = cell.find("mxGeometry")
            box = tuple(float(geo.attrib[k]) for k in ("x", "y", "width", "height"))
            if kind == "label":
                if letter.strip():
                    self.items.append(("label", letter, box))
                continue
            uri = _preview_uri(cell)
            if key in self.panels:
                raise ValueError(f"Duplicate panel {key}")
            self.panels[key] = ("image", uri, box)
            self.items.append(self.panels[key])
        if not self.panels:
            raise ValueError(f"No embedded panels in {source}")

    def preview(self, *keys):
        """Show the page, or stack the requested panels at their original aspect ratios."""
        if not keys:
            return self.print_page or Preview(self.items, self.page, self.fill_boxes)
        return Preview([self.panels[k] for k in keys])

    def extract(self, key):
        """Return the unmodified image bytes and extension of a selected panel."""
        uri = self.panels[key][1]
        mime, encoded = uri.split(",", 1)
        return b64decode(encoded, validate=True), "svg" if "svg+xml" in mime else "png"


def rendered_panels(*results):
    """Show panels just produced by the plotting code when explicit inputs are supplied."""
    items = []
    for result in results:
        path = Path(result["embed_path"])
        mime = "image/svg+xml" if path.suffix == ".svg" else "image/png"
        raw = b64encode(path.read_bytes()).decode("ascii")
        from PIL import Image
        with Image.open(result["png_path"]) as im:
            height = im.height / im.width * 600
        items.append(("image", f"data:{mime};base64,{raw}", (0, 0, 600, height)))
    return Preview(items)
