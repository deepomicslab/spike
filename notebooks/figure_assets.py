"""Read figure previews from a local directory selected by the notebook user."""
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

from PIL import Image

DEFAULT = Path(__file__).resolve().parents[1] / "assets" / "manuscript"


def figure_directory():
    return Path(os.environ.get("SPIKE_FIGURE_DIR", DEFAULT)).expanduser().resolve()


def show_figure(filename):
    """Return a displayable preview, checking the local checksum manifest if supplied."""
    if os.environ.get("SPIKE_MANUSCRIPT_ROOT"):
        return manuscript_preview(filename)
    directory = figure_directory()
    path = (directory / filename).resolve()
    if not path.is_relative_to(directory):
        raise ValueError(f"Expected a file inside {directory}")
    if not path.is_file() and "SPIKE_FIGURE_DIR" not in os.environ and not directory.exists():
        print(f"Local input required: {filename}. Set SPIKE_FIGURE_DIR to preview it.")
        return None
    raw = path.read_bytes()
    manifest = directory / "sha256.json"
    if manifest.is_file():
        expected = json.loads(manifest.read_text(encoding="utf-8")).get(filename)
        if expected != sha256(raw).hexdigest():
            raise ValueError(f"Missing or mismatched checksum for {filename}")
    with Image.open(BytesIO(raw), formats=["PNG"]) as image:
        image.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
        return image.copy()


def manuscript_preview(filename):
    """Render the active single-page PDF, checking its recorded digest when available."""
    import re
    import csv
    import pypdfium2 as pdfium

    match = re.fullmatch(r"FigureS(\d{2})\.png", filename)
    if not match or not 1 <= int(match[1]) <= 22:
        raise ValueError(f'Unknown supplement: {filename}')
    label = f'S{int(match[1])}'
    path = Path(os.environ['SPIKE_MANUSCRIPT_ROOT'])/'SupplementaryFigures'/f'SpikeData{label}.pdf'
    if label == 'S7':
        path = path.with_name('SpikePairCorrelations.pdf')
    raw = path.read_bytes()
    if label == 'S7':
        if sha256(raw).hexdigest() != '6993d885b713302377da2821f1c03280b1438b19e2ae3ecec7d3030eee2d1dda':
            raise ValueError(f'Unexpected training-selected S7 PDF: {path}')
    elif os.environ.get('SPIKE_CHARTS_ROOT'):
        checks = Path(os.environ['SPIKE_CHARTS_ROOT'])/'checks/embedded.csv'
        with checks.open() as inp:
            digest = [r['figure_sha256'] for r in csv.DictReader(inp) if r['figure']==label]
        if digest != [sha256(raw).hexdigest()]:
            raise ValueError(f'Unverified PDF or different release: {path}')
    doc = pdfium.PdfDocument(raw)
    try:
        if len(doc)!=1:
            raise ValueError(f'Expected a single panel sheet in {path}')
        page=doc[0]
        bmp=page.render(scale=1200 / max(page.get_size()))
        try:
            return bmp.to_pil().copy()
        finally:
            bmp.close()
            page.close()
    finally:
        doc.close()
