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


# Keys preserve the original analysis IDs. The notebook orders them by caption.
SUPPLEMENT_PDF = {
    1: ("FigureS1.pdf", "60532952d947b0791a930379a6e074f27363257dacf544efbd310eb8326a1814"),
    2: ("FigureS2.pdf", "4c238a9ec21cc4bb181da524a5a04dbb6018833e0595a4848d9e9478d561cd1e"),
    3: ("FigureS3.pdf", "722d3c7df233403cd34a7a305a38a41d5dcfb4e5bc4cf8bd969c8e67e3aa3d9f"),
    12: ("FigureS12.pdf", "db94384c509121883c910d7e7929f0cc29de08e0f7a53a82f8b9d048ab4206e2"),
    22: ("FigureS22.pdf", "3148a6022f3e84afbd058ed66fde2a4dc2c5494c9d77e7ece6ca771821d7717c"),
    13: ("FigureS13-Edges.pdf", "a1bc4689d92906413aa3b574d0fe18e28a40e673c0e5ffadc7fe9d5404881ba7"),
    4: ("FigureS4-remainder.pdf", "966006276648ef4de3c24999bf07dca3f2eb082af7af77d0a3bb552d9d77ddc8"),
    5: ("FigureS5.pdf", "d01e9ca999f81fd39dc13b6f0668ce7ba6e9ccd95d9832600a410692b353c9ef"),
    6: ("FigureS6.pdf", "e78bffa5d0eb72a5bc0b87b77103fafc59b328798c869552f420f08932028914"),
    7: ("FigureS7.pdf", "a410b75e1652c87c834c2b3e12330cb3b004f7321867c1bb6c3f8d8a49e99421"),
    8: ("FigureS8.pdf", "297b63ddbb1523c80f6fa84adea6f870f374ae95c629e311eaa65724cf6254f0"),
    9: ("FigureS9.pdf", "c26ff71c6af053c64f91186304bf03dd3810ed6b84ccd78ecc10a7d34fc55983"),
    10: ("FigureS10.pdf", "8040c59c8d9cce0c0b6aba4d629606d13b8619ffaebbb5af6dbf5a782f2d87bd"),
    11: ("FigureS11.pdf", "fb5141ec3491d8f77652358452d345f99519f838b9bc294e14835e0a3efd4d2c"),
    14: ("FigureS14.pdf", "c8481a333d053a8f009025359d653aa37094fadc23abd80ca2a195bf2fe8da92"),
    15: ("FigureS15.pdf", "410abbc700b0dfd45ebb0f13215c62b15608b8ab32bf405910a7d72ce768711c"),
    16: ("FigureS16.pdf", "bb139e9100a0e42f2e9b3559cff4ab0498bc0619323d8ce41a5934a645cd9a16"),
    17: ("FigureS17.pdf", "763bbf1e61e963b3c7be59a1c536ffc5e41444a50e50f83421ce13479681f084"),
    19: ("FigureS19.pdf", "9c263b99a9f9ff6315d3100528fad5fba56fdc182201372183d9d1c83f368091"),
    20: ("FigureS20.pdf", "c50ecc0d54cb1e4c3a0176d69a282c61f28759ccd34de8261403e9b3df92c93c"),
    21: ("FigureS21.pdf", "70df2643434f235cdc65877ec36ceb6f6cc977eb1b0de7ae85cd9ba9176c6ea0"),
}


def manuscript_preview(filename):
    """Render the exact PDF included by the manuscript, checked before rendering."""
    import re
    import pypdfium2 as pdfium

    match = re.fullmatch(r"FigureS(\d{2})\.png", filename)
    if not match or int(match[1]) not in SUPPLEMENT_PDF:
        raise ValueError(f"Unknown supplementary source: {filename}")
    name, expected = SUPPLEMENT_PDF[int(match[1])]
    path = Path(os.environ["SPIKE_MANUSCRIPT_ROOT"]).expanduser() / "SpikeVector" / name
    if not path.exists() and int(match[1]) not in {4, 13}:
        return svg_preview(path.parent, int(match[1]))
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Supplementary PDF differs from the manuscript: {path}")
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


def svg_preview(vector, n):
    """Support verified standalone SVGs and the distributed SVG bundles."""
    label = f"S{n}"
    import zipfile
    from base64 import b64encode
    from main_figures import Preview
    name = f'Figure{label}.svg'
    src = vector / 'SVG' / name
    if src.is_file():
        raw_svg = src.read_bytes()
    else:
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


SUPPLEMENT_SVG = {
    "S1": "c7e4a875302f5ec883a731b19ca0f80d97c126dbd195a224c54f3769102c5301",
    "S2": "820fefe3659fa1a5522bac584acb0afd17333a02fd0b5b2b021c5a767fd9c8e3",
    "S3": "7dd571d38c3da4a5793a2ef010e900fee8cadd92d8ea9b850a4ab4f9c187bba0",
    "S5": "05340452664c3a8276a2c1b607c1040762a97f415baa02f78a959701fe99f7bb",
    "S6": "9882140fa508db5bca99c359d76337998f5a33de3432717cc84987d5b3af213d",
    "S7": "2e11b054f026edb5b92fbf6a32ef94dd7ee08aebf81468a02eb5b61fa59e90ee",
    "S8": "8ec415e8f3ce2d4315fef0d19fed912116612953be012f8295a80e0d57f7ac0f",
    "S9": "49a616b66b0631e132602238f792835a5548df1c6e977df1df7a963e86a56348",
    "S10": "4f4f1f3612a51b9758ea81a05a64aa8e49b532ad697318dcbc578b02a96806ee",
    "S11": "a37569397bd6d9c19337c93b17c62e99b4cfae9163ee784a0d5261762b0d57ff",
    "S12": "d03bf804842682e7f6652f5f545a2b7b39f312fca6e434df0d1dce38136bac34",
    "S14": "6351f683cad0f1ee57a523dd93823e3c6e0e139126f48822867a5a79cf6332ef",
    "S15": "f0553c15ff3cb2c684a7ed03e0be63603ec6c3e9e217100862594034d3cbd869",
    "S16": "e0d6aa9bcfb920782fdefd0593322f72796ba84b2db50a2a66ae8862e3dc4cec",
    "S17": "cbee131d4b426556b2c2d56641d2739f67086a2a1ca02f91eee30b0331dc5116",
    "S19": "4410c73ff8777f1900690b23b20639d5e2df70aef07ae78d9656b9271190aa75",
    "S20": "686aa2b13717728c6e6760134cee922587fd206584e59adeb116771f9138be7e",
    "S21": "a785e2c79b4b3b61d1bca9b191535e9354cdf1724732289191b949ba29ced287",
    "S22": "54de25aef2c9b0cefd2a6224c358684d66e14f631bdd0a17b5ac1218178e009b"
}
