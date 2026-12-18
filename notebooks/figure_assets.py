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
