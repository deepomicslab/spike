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
    """Prefer the verified SVG edition and support the preceding PDF layout."""
    import re
    import csv
    import pypdfium2 as pdfium

    match = re.fullmatch(r"FigureS(\d{2})\.png", filename)
    if not match or not 1 <= int(match[1]) <= 22:
        raise ValueError(f'Unknown supplement: {filename}')
    label = f'S{int(match[1])}'
    base = Path(os.environ['SPIKE_MANUSCRIPT_ROOT'])
    vector = base / 'SpikeVector'
    if vector.is_dir():
        import zipfile
        from base64 import b64encode
        from main_figures import Preview
        name = f'Figure{label}.svg'
        src = vector / 'SVG' / name
        if src.is_file():
            raw_svg = src.read_bytes()
        else:
            n = int(match[1])
            bundle = 'S01-S11' if n <= 11 else 'S12-S17' if n <= 17 else 'S18-S22'
            z = vector / f'SpikeSVG-{bundle}.zip'
            if not z.is_file():
                raise FileNotFoundError(f'Expected {src} or {z}')
            with zipfile.ZipFile(z) as archive:
                raw_svg = archive.read(name)
        if sha256(raw_svg).hexdigest() != SUPPLEMENT_SVG[label]:
            raise ValueError(f'Unverified SVG: {name}')
        import xml.etree.ElementTree as ET
        viewbox = ET.fromstring(raw_svg).attrib['viewBox'].split()
        width, height = map(float, viewbox[2:4])
        uri = 'data:image/svg+xml;base64,' + b64encode(raw_svg).decode('ascii')
        return Preview([('image', uri, (0, 0, width, height))], (width, height))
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


SUPPLEMENT_SVG = {
    "S1": "c7e4a875302f5ec883a731b19ca0f80d97c126dbd195a224c54f3769102c5301",
    "S2": "820fefe3659fa1a5522bac584acb0afd17333a02fd0b5b2b021c5a767fd9c8e3",
    "S3": "7dd571d38c3da4a5793a2ef010e900fee8cadd92d8ea9b850a4ab4f9c187bba0",
    "S4": "dbc5f7275cfdf687c39c5aa5907b80a0863dbd3d5503ccd960a6193f608ebb6f",
    "S5": "05340452664c3a8276a2c1b607c1040762a97f415baa02f78a959701fe99f7bb",
    "S6": "9882140fa508db5bca99c359d76337998f5a33de3432717cc84987d5b3af213d",
    "S7": "2e11b054f026edb5b92fbf6a32ef94dd7ee08aebf81468a02eb5b61fa59e90ee",
    "S8": "8ec415e8f3ce2d4315fef0d19fed912116612953be012f8295a80e0d57f7ac0f",
    "S9": "49a616b66b0631e132602238f792835a5548df1c6e977df1df7a963e86a56348",
    "S10": "4f4f1f3612a51b9758ea81a05a64aa8e49b532ad697318dcbc578b02a96806ee",
    "S11": "a37569397bd6d9c19337c93b17c62e99b4cfae9163ee784a0d5261762b0d57ff",
    "S12": "1f199b1ac1928f6bc3bf5402bb154c5a18cc3c5d419472bfd31a813d69fc8b4d",
    "S13": "b6dab672b2c1d18021e43795c99177af4ace149c825fc2b9d2e2b029568470ba",
    "S14": "6351f683cad0f1ee57a523dd93823e3c6e0e139126f48822867a5a79cf6332ef",
    "S15": "f0553c15ff3cb2c684a7ed03e0be63603ec6c3e9e217100862594034d3cbd869",
    "S16": "e0d6aa9bcfb920782fdefd0593322f72796ba84b2db50a2a66ae8862e3dc4cec",
    "S17": "b0147f84e27e29c44e60b6a735c7657fc038276bc609a306404f501bf9242b32",
    "S18": "faf502eafc4c3393d49a67e44bc31e61c74fb1a65373d49f58e3f0220ff3905b",
    "S19": "4410c73ff8777f1900690b23b20639d5e2df70aef07ae78d9656b9271190aa75",
    "S20": "686aa2b13717728c6e6760134cee922587fd206584e59adeb116771f9138be7e",
    "S21": "a785e2c79b4b3b61d1bca9b191535e9354cdf1724732289191b949ba29ced287",
    "S22": "492caaf340fc6ddaa2646e2601252226ff3dd3a6174561df69a5d658f6dcc69e"
}
