# Spike notebooks

Use [run_spike.ipynb](run_spike.ipynb) to exercise the model on generated data. For an optional local fit, set `SPIKE_ARCHIVE` to a processed Visium ZIP as described in the [input specification](../README.md#train-on-a-local-visium-archive).

The eight preview notebooks display PNGs from a local directory. Set `SPIKE_FIGURE_DIR` to its absolute path before launching Jupyter, or place files in the ignored `assets/manuscript/` directory. Without an input directory, the notebooks list the files each cell expects. A supplied directory must contain the requested files. If it contains `sha256.json`, each relative filename must map to the expected SHA-256 digest.

| Notebook | Local inputs relative to the figure directory |
| --- | --- |
| [Main figure overview](current_manuscript.ipynb) | `Figure1.png` through `Figure6.png` |
| [Figure 1](figure1.ipynb) | `Figure1.png` and `Figure1/A.png` through `E.png` |
| [Figure 2](figure2.ipynb) | `Figure2.png` and `Figure2/A.png` through `E.png` |
| [Figure 3](figure3.ipynb) | `Figure3.png` and `Figure3/A.png` through `H.png` |
| [Figure 4](figure4.ipynb) | `Figure4.png` and `Figure4/A.png` through `J.png` |
| [Figure 5](figure5.ipynb) | `Figure5.png` and `Figure5/A.png` through `F.png` |
| [Figure 6](figure6.ipynb) | `Figure6.png` and `Figure6/A.png` through `I.png` |
| [Supplementary figures](supplementary_figures.ipynb) | `FigureS01.png` through `FigureS22.png` |

From the repository root, run a single preview with `python scripts/execute_figure_notebooks.py --figure 3 --figures-dir /path/to/figures`. Each executed copy stays under the ignored `outputs/` directory.
