# Spike

**Spatially informed modeling of cellular reprogramming with Spike**

Yingying Yu, Shiying Li, Zhiwen Wang, Wan Nie and Shuaicheng Li

Department of Computer Science, City University of Hong Kong

Spike predicts perturbed gene expression at the spatial coordinates of a baseline tissue section. The first stage learns a residual around baseline expression and the population mean shift estimated from training data. The second stage combines an own-cell correction with ligand and receptor expression from neighboring locations.

This repository includes the model, executable notebooks and [editable main figures](notebooks/drawio/). The embedded panels can be viewed offline. Study data, fitted weights, predictions and benchmark tables are managed separately.

## Installation

Use Python 3.12 in an isolated environment.

```bash
git clone https://github.com/deepomicslab/spike.git
cd spike
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the model

Run a CPU example without downloading any data.

```bash
python scripts/verify_numerical_pipeline.py
```

The script generates independent spatial sections, constructs ligand–receptor channels, fits both stages and checks zero-count profiles, undetected pathway genes and residual centering. All printed metrics describe the synthetic example.

The [model implementation](perturb/models/spike_lrb.py) exposes `fit_stage1`, `fit_stage2`, graph construction, channel salience and unsigned intracellular path support. The [spatial utilities](perturb/spatial.py) build sparse graphs and estimate neighborhood and channel contrasts.

### Train on a local Visium archive

```bash
python scripts/train.py /path/to/section_pair.zip --seed 42 --save outputs/prediction.npz
```

Omit `--save` to keep predictions in memory. The script fits a single unpaired section pair on CPU. It uses the supplied splits, reconstructs their graphs and fits the grouping and contrast rules on training data. It selects checkpoints on validation data and predicts on the test source. Published evaluations may use archived contrast definitions. This command fits new predictions.

Supply a ZIP with these entries at the archive root.

| Entry | Required contents |
| --- | --- |
| `spots.csv` | Unique `spot_id`, `split`, `role`, `x` and `y` columns |
| `graphs_5000/lr_identity_order.csv` | Contiguous zero-based `lr_id`, `ligand` and `receptor` columns with symbols present in the panel |
| `expression/5000/{split}.{role}.npz` | Nonnegative `x` matrix (spots × genes, log1p counts per 10,000), string vectors `ids` and `genes` in matrix order |

Include both `source` and `target` for `train` and `validation`, plus `test.source.npz`. Use the same 5,000 genes in the same order, unique gene symbols after uppercasing, distinct spot coordinates within each section and at least 21 spots in each split. Only the training source determines the 1,000 covariate genes used for grouping. The optional prediction archive contains `prediction`, `ids` and `genes`.

## Notebooks

```bash
python -m pip install -r requirements-figures.txt
python -m jupyterlab
```

Start with [run_spike.ipynb](notebooks/run_spike.ipynb). Open the [main figure overview](notebooks/current_manuscript.ipynb) to view Figures 1–6. Each [individual notebook](notebooks/README.md) can display the embedded panels or redraw them from local analysis files. Supplementary previews read the manuscript PDFs or external PNGs. Running the batch command writes executed copies under `outputs/executed_notebooks/` and leaves the sources unchanged.

```bash
python scripts/execute_figure_notebooks.py --model
python scripts/execute_figure_notebooks.py --figure 3
```

### Keeping outputs local

After interactive use, clear notebook outputs before staging changes. The first command below strips execution counts, outputs, attachments and transient metadata from the source notebooks. The second checks them without writing.

```bash
python scripts/execute_figure_notebooks.py --clean
python scripts/execute_figure_notebooks.py --check
```

## Local verification of the release

The two-stage expression predictor and its training objective are unchanged. The post-fit edge scorer now implements the same normalization as the study analyses. For a shared non-self graph, call `perturb.salience.ensemble_salience([(model, h_own), ...], edges)` with the same edge order for every fit. The single-fit method remains available. The sensitivity norm includes an additive 1e-4. Raw scores are averaged before log1p, population standardization with a 1e-6 standard deviation floor, clipping to [−8, 8] and receiver normalization. Each denominator is four plus the sum of exponentiated incoming scores.

With the figure requirements installed, run the fixture and model checks locally.

```bash
python scripts/test_release.py
python scripts/verify_numerical_pipeline.py
python scripts/execute_figure_notebooks.py --check
```

The study checks require the original local data. No study data or benchmark tables are distributed with the code. The six editable main figures remain available for offline preview.

```bash
export SPIKE_DATA_ROOT=/path/to/DrugPerturb
export SPIKE_MANUSCRIPT_ROOT=/path/to/SpikeTime
export SPIKE_CHARTS_ROOT=/path/to/SpikeCharts
export MPLBACKEND=Agg
python scripts/check_study.py
python scripts/verify_cells.py
```

The first command checks study tables and writes a receipt under `outputs/study_checks/` only on success. The second runs the trusted repository notebooks as Python in separate processes. For the Jupyter kernel workflow use `scripts/execute_figure_notebooks.py`. See [notebook inputs and interpretation](notebooks/README.md). Write access is only needed for generated outputs and normal runtime caches.

## SVG figures

All six editable main figures embed self-contained vector graphics. The manuscript page in Figure 1 is accompanied by a computational example page. Notebook-generated maps use vector markers and heatmaps use quadrilateral cells. Run python scripts/check_vectors.py to verify the publications' main-figure sources. For supplementary SVG previews, point SPIKE_MANUSCRIPT_ROOT at the directory containing SpikeVector. For details see [figure documentation](notebooks/README.md).
