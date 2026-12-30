<p align="center">
  <img src="spike.svg" alt="Spike" width="104" height="104">
</p>
<h1 align="center">Spike</h1>
<p align="center"><strong>Spatially informed modeling of cellular reprogramming with Spike</strong></p>
<p align="center">Yingying Yu, Shiying Li, Zhiwen Wang, Wan Nie and Shuaicheng Li<br>
Department of Computer Science, City University of Hong Kong</p>

## Abstract

Cellular reprogramming shapes disease progression and therapeutic responses but varies across tissue microenvironments. Resolving these local differences is difficult because spatial transcriptomics rarely profiles the same cells before and after perturbation. Here we introduce Spike, a computational framework that predicts spatially heterogeneous transcriptional responses from unpaired tissue sections. Spike models population-wide and cell-specific expression shifts, refines local predictions through neighboring ligand and receptor expression, and integrates pathway knowledge to prioritize candidate regulatory cascades.

Across seven Visium section pairs, Spike outperformed four learned models in predicting transcriptional responses. Relative to State, it increased mean area under the receiver operating characteristic curve from 0.756 to 0.817 and response correlation from 0.658 to 0.917. In medulloblastoma, Spike captured stronger suppression of the progenitor program at the tumor–brain interface than in the core following palbociclib treatment. In mouse colorectal tumors, Spike reproduced the decline in transcript-based support for fibronectin 1–syndecan 2 signaling following immune checkpoint blockade across all four cross-validation folds.

## Environment

Use Python 3.12. Run these commands from the repository root on macOS or Linux.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Redraw the figures

Start JupyterLab from the repository root after installing the environment.

```bash
python -m jupyterlab
```

Open a notebook and choose **Run All Cells**.

| Notebook | Generated files |
| --- | --- |
| [Main Figures 1–6](notebooks/current_manuscript.ipynb) | `outputs/main_figures/Figure1.pdf` through `Figure6.pdf` |
| [Supplementary Figures 1–21](notebooks/supplementary_figures.ipynb) | `outputs/supplementary_figures/FigureS01.pdf` through `FigureS21.pdf` and matching SVGs |

For individual panels, run [Figure 1](notebooks/figure1.ipynb), [2](notebooks/figure2.ipynb), [3](notebooks/figure3.ipynb), [4](notebooks/figure4.ipynb), [5](notebooks/figure5.ipynb) or [6](notebooks/figure6.ipynb). Panel SVGs and PDFs are written to `outputs/main_figures/panels/`.

The notebooks use [bundled CSVs](figure_data) with saved predictions, expression summaries, run and fold metrics, and network tables. They work offline without training, checkpoints or manuscript artwork. Each run draws fresh plots and displays the new plots. Figure 1 uses a programmatic workflow schematic. Layout and typography can differ from the manuscript.

Supplementary Figures 9 and 12 share [seed-level results](figure_data/supplementary/gene_panel_runs.csv). One scGen run for PSAPP at 10,000 genes returned non-finite metrics. The affected summaries are left missing.

## Train

**Try the CPU demo.** Start [run_spike.ipynb](notebooks/run_spike.ipynb) and select **Run All Cells**. The notebook generates simulated tissue, trains both stages and compares predictions with the known response.

```bash
python -m jupyterlab notebooks/run_spike.ipynb
```

**Train on your data.** Supply a processed Visium ZIP with expression matrices, spot coordinates, split labels and ligand–receptor pairs. See section 6 of the [training notebook](notebooks/run_spike.ipynb) for the file layout.

```bash
python -m perturb.train path/to/section_pair.zip --seed 42 --save outputs/predictions.npz
```

## Results

| Run | Where to look |
| --- | --- |
| CPU demo | Section 5 of the training notebook, `outputs/demo/metrics.csv` and `outputs/demo/predictions.npz` |
| Visium | Open `outputs/predictions.npz` in section 7. Rows of `prediction` follow spot `ids` and columns follow `genes`. Use a new `--save` path for each run. |
