<p align="center">
  <img src="spike.svg" alt="Spike" width="104" height="104">
</p>
<h1 align="center">Spike</h1>
<p align="center"><strong>Spatially informed modeling of cellular reprogramming with Spike</strong></p>
<p align="center">Yingying Yu, Shiying Li, Zhiwen Wang, Wan Nie and Shuaicheng Li<br>
Department of Computer Science, City University of Hong Kong</p>

Spike estimates how gene expression changes across a tissue in response to a perturbation. It learns from spatial transcriptomics data collected from unpaired control and perturbed sections. For a perturbation seen during training, Spike predicts expression at the original coordinates of each control cell or spot. No one-to-one matching between sections is required.

## How Spike works

1. **Model the response from baseline expression.** Spike learns a population-wide shift in gene expression and uses the baseline profile of each cell or spot to estimate how its response differs from the average.
2. **Refine the prediction using spatial context.** With the first stage fixed, Spike adjusts each prediction using ligand expression in neighboring cells or spots and receptor expression at the receiving location.

Subtracting the observed control expression from the predicted expression at the same location gives a response map for each gene.

## Applications

- **Compare tissue regions.** In medulloblastoma, examine how the progenitor program responds to palbociclib in the tumor core and at the tumor–brain interface ([Figure 4k](notebooks/figure4.ipynb)).
- **Explore cell–cell communication.** Map where changes in ligand and receptor expression suggest altered signaling between neighboring cells ([Figure 5](notebooks/figure5.ipynb)).
- **Prioritize regulatory cascades.** Combine predicted expression changes with pathway knowledge to trace candidate links from extracellular signals to transcription factors and their target genes ([Figure 6](notebooks/figure6.ipynb)).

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
