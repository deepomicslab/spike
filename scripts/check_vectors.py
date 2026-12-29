"""Inspect the distributed vector panels and compare regenerated graphics when requested."""
import argparse
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from base64 import b64decode
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'notebooks')]
from main_figures import Figure
from nb_drawio_utils import assert_vector


def check(path, number, letters, rebuilt):
    fig = Figure(path)
    keys = set(letters)
    if number == 3:
        keys.add('legend')
    if keys != set(fig.panels):
        raise ValueError(f'Wrong panel names in {path}')
    cells = [c for c in ET.parse(path).iter('mxCell') if 'image=' in c.get('style', '')]
    if len(cells) != len(keys) + int(number == 1):
        raise ValueError(f'Unexpected image count in {path}')
    for cell in cells:
        uri, = (field[6:] for field in cell.attrib['style'].split(';') if field.startswith('image='))
        prefix, data = uri.split(',', 1)
        if prefix != 'data:image/svg+xml':
            raise ValueError(f'Unexpected content in {path}')
        assert_vector(b64decode(data, validate=True))
    if rebuilt:
        output = ROOT/'outputs/main_figures'
        other = Figure(output/'drawio'/path.name)
        if number in (3, 4) and not (fig.fill_boxes and other.fill_boxes):
            raise ValueError(f'Missing manuscript panel sizing in {path}')
        if number == 4 and (fig.page != (706, 578) or other.page != fig.page or fig.items != other.items):
            raise ValueError(f'Figure 4 geometry or panel changed in {path}')
        if number in (2, 3):
            from manuscript_layout import PANELS, PAGES
            if fig.page != PAGES[number][:2] or fig.page != other.page:
                raise ValueError(f'Unexpected page size in {path}')
            if fig.items != other.items:
                raise ValueError(f'Layout or panel changed in {path}')
            for key in keys:
                if fig.panels[key][2] != PANELS[f'{number}{key}'][:4]:
                    raise ValueError(f'Panel bounds changed in {path}, {key}')
        for key in keys:
            name = 'legend' if key == 'legend' else 'panel_'+key
            svg = output/'panels'/f'fig{number}'/f'fig{number}_{name}.svg'
            raw = svg.read_bytes()
            if fig.extract(key) != (raw, 'svg') or other.extract(key) != (raw, 'svg'):
                raise ValueError(f'SVG changed for {svg}. Check data, fonts and environment.')
    print(path.name, len(cells), 'verified SVGs')
    return len(cells)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--rebuilt', action='store_true')
    args = ap.parse_args()
    total = 0
    for n, keys in enumerate(['abcde','abcde','abcdefgh','abcdefghijk','abcdef','abcdefghi'], 1):
        source, = (ROOT/'notebooks/drawio').glob(f'Figure{n}_*.drawio')
        total += check(source, n, keys, args.rebuilt)
    print(total, 'self-contained SVGs including the manuscript overview and shared legend.')
