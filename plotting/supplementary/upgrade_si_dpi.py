#!/usr/bin/env python3
"""Losslessly upgrade embedded 100-DPI bitmaps in SI .pdf, .svg, and .drawio files
(FigureS1, S2, S4, S6, S7, S15, S16) to 350-DPI canvas resolution (~736-855 print DPI),
preserving 100% of vector text, axes, spines, LineCollections, and editable .drawio cells.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import shutil
import struct
import xml.etree.ElementTree as ET
import zlib
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

SPIKE_ROOT = Path(os.environ.get("SPIKE_MANUSCRIPT_ROOT", "./manuscript")).expanduser().resolve()
SUPP_DIR = SPIKE_ROOT / "SupplementaryFigures"
MANIFEST_PATH = SPIKE_ROOT / "current_figure_delivery.json"
SCRATCH_ROOT = Path(os.environ.get("SPIKE_WORK_DIR", "./work"))

TARGETS = ["FigureS1", "FigureS2", "FigureS4", "FigureS6", "FigureS7", "FigureS15", "FigureS16"]
NS = {"svg": "http://www.w3.org/2000/svg", "xlink": "http://www.w3.org/1999/xlink"}
SCALE_350 = 350.0 / 72.0


def parse_svg_image_bbox_pt(im_el: ET.Element) -> tuple[float, float, float, float]:
    x = float(im_el.attrib["x"])
    y = float(im_el.attrib["y"])
    w = float(im_el.attrib["width"])
    h = float(im_el.attrib["height"])
    tr = im_el.attrib.get("transform", "")
    m = re.match(r"scale\(1 -1\)\s*translate\(0\s+([-\d.]+)\)", tr)
    if not m:
        raise ValueError(f"Unexpected SVG image transform: {tr!r}")
    ty = float(m.group(1))
    y_top = -(y + h + ty)
    y_bot = -(y + ty)
    return x, y_top, x + w, y_bot


def encode_png_bytes(rgb_arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb_arr, mode="RGB").save(buf, format="PNG", compress_level=9)
    return buf.getvalue()


def encode_pdf_png_flate(rgb_arr: np.ndarray) -> bytes:
    """Encode H x W x 3 uint8 RGB array using Pillow libpng optimum per-row filters (PDF Predictor 15)."""
    png_bytes = encode_png_bytes(rgb_arr)
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    idat_parts: list[bytes] = []
    while pos < len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        ctype = png_bytes[pos + 4 : pos + 8]
        cdata = png_bytes[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IDAT":
            idat_parts.append(cdata)
        elif ctype == b"IEND":
            break
    assert idat_parts, "No IDAT chunks found in encoded PNG"
    return b"".join(idat_parts)


def build_350dpi_images_for_figure(name: str) -> list[tuple[str, bytes, np.ndarray]]:
    """Return list of (old_b64_payload, new_svg_png_bytes_flipped, top_down_rgb350) for each <image>."""
    svg_path = SUPP_DIR / f"{name}.svg"
    png_path = SUPP_DIR / f"{name}.png"
    full_png = np.array(Image.open(png_path).convert("RGB"))
    tree = ET.parse(svg_path)
    root = tree.getroot()
    parent_map = {c: p for p in root.iter() for c in p}
    imgs = root.findall(".//svg:image", NS)

    results: list[tuple[str, bytes, np.ndarray]] = []
    for idx, im_el in enumerate(imgs):
        href = im_el.attrib["{http://www.w3.org/1999/xlink}href"]
        prefix, old_b64 = href.split(",", 1)
        assert prefix == "data:image/png;base64"
        raw100 = base64.b64decode(old_b64)
        rgba100_svg = np.array(Image.open(io.BytesIO(raw100)).convert("RGBA"))
        # Top-down 100 DPI RGBA
        rgba100 = np.flipud(rgba100_svg)
        h100, w100 = rgba100.shape[:2]

        x0, y0, x1, y1 = parse_svg_image_bbox_pt(im_el)
        px0 = int(round(x0 * SCALE_350))
        py0 = int(round(y0 * SCALE_350))
        px1 = int(round(x1 * SCALE_350))
        py1 = int(round(y1 * SCALE_350))
        w350, h350 = px1 - px0, py1 - py0
        assert w350 > 0 and h350 > 0

        parent = parent_map[im_el]
        parent_id = parent.attrib.get("id", "")
        sibling_ids = [c.attrib.get("id", "") for c in list(parent)]

        if min(w100, h100) <= 20:
            # Category A: 1D colorbar gradient -> pure border-free smooth upsampling
            bg = Image.new("RGBA", (w100, h100), (255, 255, 255, 255))
            comp100 = Image.alpha_composite(bg, Image.fromarray(rgba100, mode="RGBA")).convert("RGB")
            rgb350 = np.array(comp100.resize((w350, h350), Image.Resampling.BICUBIC))
        elif name == "FigureS7":
            # Category C: Lossless N x N correlation matrix -> exact integer block upsample (>= 946 px)
            rgb100 = rgba100[:, :, :3]
            row_starts = [0] + list(np.where((rgb100[1:] != rgb100[:-1]).any(axis=(1, 2)))[0] + 1)
            col_starts = [0] + list(np.where((rgb100[:, 1:] != rgb100[:, :-1]).any(axis=(0, 2)))[0] + 1)
            mat = rgb100[np.ix_(row_starts, col_starts)]
            nr, nc = mat.shape[:2]
            assert nr == nc and nr in {137, 43, 65}, f"Unexpected S7 matrix shape {mat.shape}"
            k = int(np.ceil(940.0 / nr))  # 137->7 (959) or 8 (1096); 43->22 (946); 65->15 (975)
            k = max(k, 8 if nr == 137 else k)
            rgb350 = np.repeat(np.repeat(mat, k, axis=0), k, axis=1)
        elif name == "FigureS4" and any("LineCollection" in s for s in sibling_ids):
            # Category D: FigureS4 attention-edge panel -> 350 DPI #DDE3EA cell dots unmixed under vector LineCollection
            crop_350 = full_png[py0:py1, px0:px1].copy()
            alpha350 = (
                np.array(Image.fromarray(rgba100[:, :, 3]).resize((w350, h350), Image.Resampling.BICUBIC)).astype(
                    np.float32
                )
                / 255.0
            )
            clean_bg = np.round(
                alpha350[:, :, None] * np.array([221.0, 227.0, 234.0]) + (1.0 - alpha350[:, :, None]) * 255.0
            ).astype(np.uint8)
            b_minus_r = crop_350[:, :, 2].astype(int) - crop_350[:, :, 0].astype(int)
            line_mask = binary_dilation((b_minus_r > 14) | (crop_350[:, :, 0] < 219), iterations=1)
            rgb350 = np.where(line_mask[:, :, None], clean_bg, crop_350)
        else:
            # Category B: Pure 2D spatial/scatter panel -> exact 350 DPI Matplotlib crop
            rgb350 = full_png[py0:py1, px0:px1].copy()

        # SVG stores bottom-up image flipped by scale(1, -1)
        svg_png_bytes = encode_png_bytes(np.flipud(rgb350))
        results.append((old_b64, svg_png_bytes, rgb350))
    return results


def upgrade_svg_text(svg_text: str, replacements: list[tuple[str, bytes, np.ndarray]]) -> str:
    """Replace each data:image/png;base64,<old_b64> occurrence in exact order."""
    out = svg_text
    cursor = 0
    for old_b64, new_svg_png, _ in replacements:
        new_b64 = base64.b64encode(new_svg_png).decode("ascii")
        # Note old_b64 in SVG may contain whitespace/newlines? Let's match exact old_b64 string from XML attribute
        # Wait: XML attribute parsing strips/normalizes whitespace if multiline! So let's match via regex on <image ...>
        pass
    # Safer: iterate over <image ... xlink:href="data:image/png;base64,..." .../> matches in document order!
    img_pat = re.compile(r'(<image\b[^>]*?\bxlink:href="data:image/png;base64,)([^"]+)("[^>]*?>)', re.S)
    matches = list(img_pat.finditer(svg_text))
    assert len(matches) == len(replacements), f"SVG <image> count {len(matches)} != {len(replacements)}"
    parts = []
    last = 0
    for m, (old_b64, new_svg_png, _) in zip(matches, replacements):
        raw_matched = "".join(m.group(2).split())
        assert raw_matched == "".join(old_b64.split()), "Base64 payload mismatch in SVG!"
        new_b64 = base64.b64encode(new_svg_png).decode("ascii")
        parts.append(svg_text[last : m.start()])
        parts.append(m.group(1) + new_b64 + m.group(3))
        last = m.end()
    parts.append(svg_text[last:])
    return "".join(parts)


def upgrade_drawio_bytes(drawio_bytes: bytes, replacements: list[tuple[str, bytes, np.ndarray]]) -> bytes:
    """Upgrade embedded canvas_svg inside .drawio while keeping all mxCell elements byte-intact."""
    text = drawio_bytes.decode("utf-8")
    pat = re.compile(r"(image=data:image/svg\+xml,)([A-Za-z0-9+/=]+)")
    m = pat.search(text)
    assert m is not None, "Could not find data:image/svg+xml in .drawio"
    inner_svg = base64.b64decode(m.group(2)).decode("utf-8")
    upgraded_inner_svg = upgrade_svg_text(inner_svg, replacements)
    new_b64 = base64.b64encode(upgraded_inner_svg.encode("utf-8")).decode("ascii")
    new_text = text[: m.start(2)] + new_b64 + text[m.end(2) :]
    return new_text.encode("utf-8")


def upgrade_pdf_bytes(pdf_bytes: bytes, replacements: list[tuple[str, bytes, np.ndarray]]) -> bytes:
    """Upgrade Image XObjects in Matplotlib PDF 1.4, rebuilding exact xref and trailer."""
    header_end = pdf_bytes.find(b"1 0 obj")
    assert header_end > 0
    header = pdf_bytes[:header_end]

    obj_matches = list(re.finditer(rb"(\d+)\s+0\s+obj\r?\n(.*?)\r?\nendobj", pdf_bytes, re.S))
    objs_order = [int(m.group(1)) for m in obj_matches]
    objs_body = {int(m.group(1)): m.group(2) for m in obj_matches}

    # Locate XObject name -> object id map and content stream Do order
    xobj_map: dict[str, int] = {}
    do_order: list[str] = []
    for oid, body in objs_body.items():
        for xm in re.finditer(rb"/(I\d+|Im\d+)\s+(\d+)\s+0\s+R\b", body):
            xobj_map[xm.group(1).decode("ascii")] = int(xm.group(2))
        if (
            b"stream" in body
            and b"/Subtype /Image" not in body
            and b"/FontFile" not in body
            and b"/ToUnicode" not in body
        ):
            hdr, rest = body.split(b"stream", 1)
            if b"/FlateDecode" in hdr:
                raw_s = rest.lstrip(b"\r\n").rsplit(b"endstream", 1)[0].rstrip(b"\r\n")
                try:
                    dec = zlib.decompress(raw_s).decode("latin1")
                    for dm in re.finditer(
                        r"[-\d.]+\s+0\s+0\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\s+cm\s*/(I\d+|Im\d+)\s+Do", dec
                    ):
                        do_order.append(dm.group(1))
                except Exception:
                    pass

    assert len(do_order) == len(replacements), f"PDF Do count {len(do_order)} != {len(replacements)}"

    for iname, (_, _, rgb350) in zip(do_order, replacements):
        oid = xobj_map[iname]
        old_body = objs_body[oid]
        old_hdr = old_body.split(b"stream", 1)[0]

        # Check for indirect /SMask M 0 R and indirect /Length L 0 R
        m_smask = re.search(rb"/SMask\s+(\d+)\s+0\s+R", old_hdr)
        if m_smask:
            smask_oid = int(m_smask.group(1))
            objs_body[smask_oid] = b"null"

        zstream = encode_pdf_png_flate(rgb350)
        h350, w350 = rgb350.shape[:2]

        m_len = re.search(rb"/Length\s+(\d+)\s+0\s+R", old_hdr)
        if m_len:
            len_oid = int(m_len.group(1))
            objs_body[len_oid] = str(len(zstream)).encode("ascii")
            len_spec = f"/Length {len_oid} 0 R".encode("ascii")
        else:
            len_spec = f"/Length {len(zstream)}".encode("ascii")

        new_hdr = (
            f"<< /Type /XObject /Subtype /Image /Width {w350} /Height {h350} "
            f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Interpolate false "
            f"/Filter /FlateDecode /DecodeParms << /Predictor 15 /Colors 3 /Columns {w350} /BitsPerComponent 8 >> "
        ).encode("ascii") + len_spec + b" >>\nstream\n"
        objs_body[oid] = new_hdr + zstream + b"\nendstream"

    # Extract original trailer Root & Info
    m_trailer = re.search(rb"trailer\s*<<(.*?)>>\s*startxref", pdf_bytes, re.S)
    assert m_trailer is not None
    trailer_dict_inner = m_trailer.group(1).strip()

    max_oid = max(objs_body.keys())
    assert set(objs_body.keys()) == set(range(1, max_oid + 1)), "Non-contiguous PDF object IDs!"

    buf = bytearray(header)
    offsets: dict[int, int] = {}
    for oid in objs_order:
        offsets[oid] = len(buf)
        buf.extend(f"{oid} 0 obj\n".encode("ascii"))
        buf.extend(objs_body[oid])
        buf.extend(b"\nendobj\n")

    xref_offset = len(buf)
    buf.extend(f"xref\n0 {max_oid + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for oid in range(1, max_oid + 1):
        buf.extend(f"{offsets[oid]:010d} 00000 n \n".encode("ascii"))

    buf.extend(b"trailer\n<< ")
    buf.extend(trailer_dict_inner)
    buf.extend(f" >>\nstartxref\n{xref_offset}\n%%EOF\n".encode("ascii"))
    return bytes(buf)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def update_manifest() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    manifest["updated_at"] = now_str
    for entry in manifest["files"]:
        fp = SPIKE_ROOT / entry["path"]
        st = fp.stat()
        entry["size_bytes"] = st.st_size
        entry["mtime"] = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        entry["sha256"] = sha256_file(fp)
    tmp = MANIFEST_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, MANIFEST_PATH)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="Write atomically into SpikeTime/SupplementaryFigures")
    args = ap.parse_args()

    preview_dir = SCRATCH_ROOT / "preview_si_350dpi"
    preview_dir.mkdir(parents=True, exist_ok=True)

    backup_dir = SCRATCH_ROOT / "backups/before_si_dpi_fix_20261202"
    if args.apply and not backup_dir.exists():
        backup_dir.mkdir(parents=True, exist_ok=True)
        for name in TARGETS:
            for ext in (".drawio", ".pdf", ".svg"):
                shutil.copy2(SUPP_DIR / f"{name}{ext}", backup_dir / f"{name}{ext}")
        shutil.copy2(MANIFEST_PATH, backup_dir / "current_figure_delivery.json")
        for extra in ("supplementary-information.pdf", "supplementary-information.aux"):
            ep = SPIKE_ROOT / extra
            if ep.exists():
                shutil.copy2(ep, backup_dir / extra)

    out_dir = SUPP_DIR if args.apply else preview_dir
    for name in TARGETS:
        repls = build_350dpi_images_for_figure(name)
        new_svg = upgrade_svg_text((SUPP_DIR / f"{name}.svg").read_text(encoding="utf-8"), repls).encode("utf-8")
        new_drawio = upgrade_drawio_bytes((SUPP_DIR / f"{name}.drawio").read_bytes(), repls)
        new_pdf = upgrade_pdf_bytes((SUPP_DIR / f"{name}.pdf").read_bytes(), repls)

        for ext, payload in [(".svg", new_svg), (".drawio", new_drawio), (".pdf", new_pdf)]:
            dest = out_dir / f"{name}{ext}"
            tmp = dest.with_suffix(ext + ".tmp")
            tmp.write_bytes(payload)
            os.replace(tmp, dest)

        dims = [(r[2].shape[1], r[2].shape[0]) for r in repls]
        print(
            f"{name}: upgraded {len(repls)} embedded images -> sample dims {dims[:2]} | "
            f"pdf={len(new_pdf):,}B svg={len(new_svg):,}B drawio={len(new_drawio):,}B"
        )

    if args.apply:
        update_manifest()
        print("Updated current_figure_delivery.json successfully.")


if __name__ == "__main__":
    main()
