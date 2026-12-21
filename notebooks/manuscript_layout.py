"""Physical layout of the Visium benchmark and generalization plates.

Canvas coordinates are points from the top left. Each plot uses its own
canvas, with its axes placed directly in the final page coordinate system.
No manuscript artwork is used when rebuilding these panels.
"""
from pathlib import Path

import matplotlib as mpl
from nb_drawio_utils import assemble_drawio, save_panel

# (page width, page height, name)
PAGES = {2: (706, 487, "Figure2_benchmark"), 3: (706, 589, "Figure3_generalization")}
# Panel bounds followed by the origin of its editable letter.
PANELS = {
    "2a": (10, 27, 277, 152, 10.27, 15.8),
    "2b": (290, 19, 405, 160, 293.54, 15.8),
    "2c": (14, 186, 680, 120, 10.27, 181.8),
    "2d": (10, 316, 346, 156, 10.27, 312.9),
    "2e": (360, 310, 334, 162, 365.23, 312.9),
    "3legend": (100, 7, 506, 20, 100, 7),
    "3a": (10, 48, 227, 128, 11.66, 37.6),
    "3b": (239, 48, 250, 150, 238.57, 37.6),
    "3c": (494, 48, 201, 150, 497.48, 37.6),
    "3d": (10, 235, 186, 158, 11.66, 226.2),
    "3e": (197, 235, 245, 158, 198.20, 226.2),
    "3f": (446, 229, 248, 164, 447.37, 226.2),
    "3g": (10, 414, 310, 163, 11.66, 411.4),
    "3h": (332, 414, 362, 163, 336.01, 411.4),
}

# Individual axes, including the maps, insets and colour bars. 2c uses
# the measured 680 x 120 pt band directly in the plotting notebook.
AXES = {
    "2a": [(41.19, 30.56, 103.01, 128.78), (177.61, 30.56, 103.01, 128.78)],
    "2b": [(x, 30.56, 89.09, 128.78) for x in (330.73, 465.75, 599.38)],
    "2d": [(43.98, 327.62, 142.68, 118.14), (205.45, 327.62, 142.68, 118.14)],
    "2e": [(400.33, 327.62, 186.53, 118.14), (602.17, 327.62, 84.91, 118.14)],
    "3legend": [(100, 7, 506, 20)],
    "3a": [(12, 90, 40, 46), *[(cx-15.55, 58.6, 31.1, 111.4) for cx in (69, 102.5, 136.5, 176.6)],
           (196.4, 65.17, 4.73, 96.63)],
    "3b": [(270.87, 51.29, 91.87, 124.40), (391.98, 51.29, 91.87, 124.40)],
    "3c": [(539.53, 51.29, 68.21, 124.40), (618.87, 51.29, 68.21, 124.40)],
    "3d": [(41.19, 239.33, 149.64, 125.56)],
    "3e": [(202, 254, 89, 99), (261.1, 321.6, 27.8, 37.6),
           (293.14, 255.53, 4.87, 93.15), (347.43, 239.33, 91.87, 125.56)],
    "3f": [(451.2, 254.7, 87.6, 98), (509.7, 321.6, 28, 37.6),
           (540.92, 255.53, 4.87, 93.15), (582.68, 239.33, 44.54, 125.56),
           (645.32, 239.33, 44.54, 125.56)],
    "3g": [(66.25, 424.49, 107.88, 124.40), (210.32, 424.49, 104.4, 124.40)],
    "3h": [(368.8, 425, 139.2, 114), (535.4, 425, 139.2, 114)],
}


def plot_panel(fig, out_dir, key):
    """Write the individual SVG and PDF from the same live artists."""
    x, y, width, height, *_ = PANELS[key]
    fig.set_size_inches(width / 72, height / 72)
    if key in AXES:
        for ax, (left, top, w, h) in zip(fig.axes, AXES[key], strict=True):
            ax.set_position([(left-x)/width, 1-(top-y+h)/height, w/width, h/height])
            if not ax.axison:
                ax.title.set_fontsize(7)
                continue
            ax.tick_params(which="major", labelsize=6.8, length=1.8, width=.45, pad=1.55)
            for label in (ax.xaxis.label, ax.yaxis.label, ax.title):
                label.set_fontsize(7)
            ax.xaxis.labelpad = 1.3
            ax.yaxis.labelpad = 2.7
            if ax.get_label() == "<colorbar>":
                ax.tick_params(labelsize=6.65, length=1.5, pad=1.2)
            if key in ("2b", "2d", "2e"):
                ax.grid(True, axis="y", color="#F0F2F5", lw=.38)
                ax.set_axisbelow(True)
    if key == "3a":
        # The locator is isotropic. All four detail columns use one common viewport.
        for field in fig.axes[1:5]:
            field.title.set_fontsize(6.7)
        for i, line in enumerate(fig.artists):
            loc = ((85.75, 119.5, 156.55)[i] - x) / width
            line.set_data([loc, loc], [.07, .92])
        fig.axes[-1].yaxis.labelpad = 3
    if key in ("3e", "3f"):
        fig.axes[0].texts[0].set_fontsize(6.65)
        fig.axes[2].yaxis.labelpad = -2.1
    if key == "3c":
        fig.axes[1].tick_params(axis="y", length=0)
    if key == "3f":
        for ax in fig.axes[-2:]:
            ax.tick_params(axis="y", labelsize=6.45, pad=1.15)
            ax.title.set_fontsize(6.7)
    if key == "3h":
        fig.texts[0].set_position(((521.7-x)/width, (height-143)/height))
        fig.texts[0].set_fontsize(7)
    # Outlined glyphs avoid differences in label metrics in independent SVG viewers.
    name = "fig3_legend" if key == "3legend" else f"fig{key[0]}_panel_{key[1]}"
    with mpl.rc_context({"svg.fonttype": "path"}):
        return save_panel(fig, out_dir, name, bounds=None)


def assemble_plate(number, plots, output):
    """Use exactly the same panel dimensions for the editor and the print page."""
    width, height, name = PAGES[number]
    rows = []
    for letter, result in plots.items():
        x, y, w, h, lx, ly = PANELS[f"{number}{letter}"]
        rows.append(dict(letter=" " if letter == "legend" else letter,
                         embed_path=result["embed_path"], png_path=result["png_path"],
                         x=x, y=y, w=w, h=h, label_dx=lx-x, label_dy=ly-y))
    folder = Path(output) / "drawio"
    path = folder / (name + ".drawio")
    assemble_drawio(width, height, name, rows, path, folder / (name + "_preview.png"))
    return path
