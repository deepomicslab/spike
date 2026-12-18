# Spike notebooks

[Run Spike](run_spike.ipynb) fits the model on synthetic data. An optional local fit accepts a processed Visium ZIP through `SPIKE_ARCHIVE`. See the [input specification](../README.md#train-on-a-local-visium-archive).

## Main figures

Open the [overview](current_manuscript.ipynb) and run all cells to view the six figures. Each notebook below displays the individual panels and the assembled page directly from the editable draw.io document. The documents contain 43 lettered panels and a separate legend for Figure 3. Dense spatial maps use 600 dpi PNGs. The other panels and the shared legend use SVG.

| Figure | Notebook | Editable source | PNG panels |
| --- | --- | --- | --- |
| 1. Overview | [Panel code](figure1.ipynb) | [Figure1_overview.drawio](drawio/Figure1_overview.drawio) | a |
| 2. Benchmarking | [Panel code](figure2.ipynb) | [Figure2_benchmark.drawio](drawio/Figure2_benchmark.drawio) | c |
| 3. Generalization | [Panel code](figure3.ipynb) | [Figure3_generalization.drawio](drawio/Figure3_generalization.drawio) | a, e, f |
| 4. Ablations | [Panel code](figure4.ipynb) | [Figure4_ablation.drawio](drawio/Figure4_ablation.drawio) | e, f |
| 5. Cell–cell communication | [Panel code](figure5.ipynb) | [Figure5_cci.drawio](drawio/Figure5_cci.drawio) | c, d |
| 6. Regulatory cascades | [Panel code](figure6.ipynb) | [Figure6_regulatory.drawio](drawio/Figure6_regulatory.drawio) | a, g |

Each panel occupies its own layer. Open the document in diagrams.net to adjust placement and labels. To retrieve the original bytes of panel b after running a figure notebook's first code cell, use `raw, extension = figure.extract("b")`. The separate legend in Figure 3 uses the key `legend`.

## Redrawing from local analysis inputs

By default the notebooks display the supplied graphics without loading external data. To rebuild them with Matplotlib, set `SPIKE_DATA_ROOT` to the directory containing the original `outputs/` and `experiments/` trees. Figure 5 additionally uses `SPIKE_MANUSCRIPT_ROOT/SupplementaryTables/` for the pathway names, highlights and displayed pair annotations. The cells specify the relative input filenames. These external files are required only for redrawing. Plotting uses existing analysis outputs and does not retrain the models.

From the repository root, after [installing the notebook dependencies](../README.md#notebooks), run an individual rebuild with the corresponding inputs available.

```bash
export SPIKE_DATA_ROOT=/path/to/DrugPerturb
export SPIKE_MANUSCRIPT_ROOT=/path/to/SpikeTime
python scripts/execute_figure_notebooks.py --figure 5
```

The rebuilt panels, previews and editable documents are written to `outputs/main_figures/`. The distributed sources remain untouched. Unset `SPIKE_DATA_ROOT` to return to viewing the distributed files.

## Supplementary figures

[Supplementary Figures 1–22](supplementary_figures.ipynb) reads local files named `FigureS01.png` through `FigureS22.png` from `SPIKE_FIGURE_DIR` or the ignored `assets/manuscript/` directory. An optional local `sha256.json` maps each filename to its expected SHA-256 digest.
