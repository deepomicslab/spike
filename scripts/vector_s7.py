"""Export each S7 axis as a separate native SVG and assemble the eight layers."""
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "notebooks")]
from supplement_audit import lr_check, render_s7
from nb_drawio_utils import save_panel, assemble_drawio
from matplotlib.transforms import Bbox

def split_axes(fig, axes, out):
    fig.set_layout_engine("none")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    scale = 72 / fig.dpi
    panel_dir = out / "panels" / "figS7"
    panels = []
    for ax in axes.flat:
        ax.set_visible(False)
    for i, ax in enumerate(axes.flat):
        key = chr(97+i)
        ax.set_visible(True)
        tag = next(t for t in ax.texts if t.get_text() == key)
        tbox = tag.get_window_extent(renderer)
        tag.set_visible(False)
        box = ax.get_tightbbox(renderer).padded(2.4)
        bounds = Bbox.from_extents(*(box.extents / fig.dpi))
        saved = save_panel(fig, panel_dir, "figS7_panel_"+key, bounds=bounds, close=False)
        panels.append(dict(letter=key, **saved, x=box.x0*scale+12,
                           y=(fig.bbox.height-box.y1)*scale+12, w=box.width*scale, h=box.height*scale,
                           label_dx=(tbox.x0-box.x0)*scale, label_dy=(box.y1-tbox.y1)*scale))
        ax.set_visible(False)
        tag.set_visible(True)
    for ax in axes.flat:
        ax.set_visible(True)
    assemble_drawio(fig.bbox.width*scale+24,fig.bbox.height*scale+24,"FigureS7",panels,
                    out/"drawio"/"FigureS7.drawio",out/"drawio"/"FigureS7_preview.png")

if __name__ == "__main__":
    out = ROOT / "outputs" / "main_figures"
    study = out / "s7_analysis"
    study.mkdir(exist_ok=True, parents=True)
    points, summary = lr_check(Path(os.environ["SPIKE_DATA_ROOT"]),
                               Path(os.environ["SPIKE_CHARTS_ROOT"]),study)
    if len(points)!=70 or not summary.evaluable.eq(10).all():
        raise ValueError("Missing S7 test pairs")
    render_s7(points, summary, study, export_axes=lambda f,a:split_axes(f,a,out))
    print("S7",len(points),"pairs",int((summary.mae < summary.zero_mae).sum()),"datasets below zero baseline")
