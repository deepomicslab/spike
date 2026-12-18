<p align="center">
  <img src="assets/spike-icon.svg" width="150" alt="Spike: spatial neighborhoods and expression responses">
</p>
<h1 align="center">Spike</h1>
<p align="center"><b>Spatially informed modeling of cellular reprogramming with Spike</b></p>
<p align="center">
  <a href="#installation--setup">Installation</a> ·
  <a href="#end-to-end-numerical-verification">Numerical verification</a> ·
  <a href="#reproduce-the-paper-figures">Figure notebooks</a> ·
  <a href="benchmarks/README.md">Benchmarks &amp; manifests</a> ·
  <a href="docs/current_spike_model.md">Model architecture</a>
</p>

## The paper

**Spatially informed modeling of cellular reprogramming with Spike**  
Yingying Yu, Shiying Li, Zhiwen Wang, Wan Nie and Shuaicheng Li  
Department of Computer Science, City University of Hong Kong

Spike predicts target-state transcriptional profiles on source-tissue coordinates from unpaired spatial transcriptomics data and, in a separate prior-guided step, nominates candidate receptor–transcription factor (TF)–target cascades across spot-level 10x Visium, single-cell MERFISH and cell-segmented 10x Xenium platforms. In Stage 1, each source cell or spot is anchored directly to its baseline transcriptome and the training-population mean shift via a lightweight own-cell residual encoder. With Stage 1 frozen, Stage 2 learns a section-wise zero-centered residual pairing own-cell contrast calibration with receiver-context-gated CellNEST ligand–receptor (LR) channel fluxes constructed from threshold-positive neighbor transcript levels.

<p align="center">
  <img src="assets/manuscript/Figure1.png" width="95%" alt="Spike overview: unpaired inputs, two-stage conditional residual prediction, unpaired contrast supervision and prior-guided cascade inference">
</p>

## Installation & Setup

Clone this repository and create a Python 3.12 environment:

```bash
git clone https://github.com/deepomicslab/spike.git
cd spike
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-figures.txt
python -m ipykernel install --user --name spike-figures --display-name "Spike figures"
```

The published two-stage PyTorch model (`perturb.models.spike_lrb`) depends only on PyTorch and NumPy (no PyTorch Geometric installation required):

```bash
python -c "from perturb.models.spike_lrb import Stage1OwnResidual, Stage2LRChannelResidual; print(Stage1OwnResidual.__name__, Stage2LRChannelResidual.__name__)"
```

## End-to-end numerical verification

To execute a self-contained CPU numerical test from accession/fold manifests (`benchmarks/manifests/`) and raw unpaired spatial coordinates/counts through threshold-positive LR flux construction, two-stage Spike training (`Spike`, `No-graph`, `Non-spatial`, `LR-shuffled`, `Mean-shift`), edge-case guards, and manuscript table verification (`Supplementary Tables 3, 4, 5 and 9`) to a rendered numerical summary panel:

```bash
python scripts/verify_numerical_pipeline.py
```

This writes `outputs/numerical_verification_report.json` and `outputs/numerical_verification_panel.png`.

## Dataset names and fold manifests

| Manuscript display name | Code identifier | Accession |
| --- | --- | --- |
| RHY 1–4 | `brain_sleep1`–`brain_sleep4` | `GSE217058` |
| WT, PSAPP (7-pair & 12-section) | `WT`, `PSAPP` | `GSE203424` |
| SHH medulloblastoma | `SHH` | `E-MTAB-11720` |
| MC38 anti-PD-1 (16 mice, 4 folds) | `MC38` | `GSE284989` |
| Mouse brain LPS MERFISH (19 donors, 3 folds) | `MERFISH_MouseBrain_LPS` | CELLxGENE `31937775-0602-4e52-a799-b6acdd2bac2e` |
| Human BCC anti-PD-1 10x Xenium (6 biopsies, 3 folds) | `Xenium_HumanBCC_PD1` | `GSE291246` (`GSM8831638–640`, `GSM8831646–648`) |

Exact specimen-to-patient-to-condition-to-fold manifests (including per-fold train/validation/test cell counts for `GSE291246` human BCC Xenium) are stored in [`benchmarks/manifests/`](benchmarks/manifests/).

## Repository layout

- [`perturb/models/spike_lrb.py`](perturb/models/spike_lrb.py) — Published two-stage conditional residual model with LR-channel flux bottleneck (`Stage1OwnResidual`, `Stage2LRChannelResidual`, threshold-positive LR graph/flux builder, per-edge salience, and 1–3-hop intracellular TF-support propagation). Legacy single-stage `ConditionalResidual` is preserved in [`perturb/models/conditional_residual.py`](perturb/models/conditional_residual.py).
- [`scripts/verify_numerical_pipeline.py`](scripts/verify_numerical_pipeline.py) — Documented CPU numerical test verifying fold manifests, edge-case guards, two-stage paracrine training/ablation endpoints, and manuscript statistical tables.
- [`benchmarks/`](benchmarks/README.md) — Specimen-to-fold manifests (`benchmarks/manifests/`), paracrine niche scaffolds, cross-individual Visium/MERFISH/Xenium benchmarks, replicate signal-to-noise ceiling and SHH 5-zone interface summary tables (`benchmarks/tables/`).
- [`benchmarks/revision_checks/`](benchmarks/revision_checks/README.md) — Standalone spatial-buffer holdout audit (`blocked.py`, Supplementary Fig. S22 & Table S11), CPU split replay (`replay.py`), SHH 5-zone panel reproduction (`shh_panel.py`), and MC38 responder analysis (`mc38.py`).
- [`notebooks/`](notebooks/README.md) & [`assets/manuscript/`](assets/manuscript/) — Checksum-verified Jupyter notebooks and 350-DPI PNG assets for **Figures 1–6** (all **43 individual panels**) and **Supplementary Figures S1–S22**.
- [`plotting/`](plotting/README.md) — Multi-panel publication plotting scripts (`.pdf`, `.svg`, `.png`, `.drawio`).

## Reproduce the paper figures

Execute all eight notebooks non-interactively from fresh kernels to verify all 77 image SHA-256 digests (`Figures 1–6`, panels, and `Supplementary Figures S1–S22`):

```bash
python scripts/execute_figure_notebooks.py
```
