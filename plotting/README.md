# Publication figure plotting suite (Figures 1–6 and Supplementary Figures S1–S21)

This directory contains the Matplotlib / SVG / Draw.io plotting scripts used to produce the finalized multi-panel manuscript figures (`Figures 1–6`) and supplementary figures (`Supplementary Figures S1–S21`).

## Visual design conventions

- **Harmonized two-layer palette**: pastel fills paired with hue-matched dark strokes (`Spike`: `#B5D1E6` / `#3570A4`; `State`: `#CCE8C6` / `#3B7A47`; `scGen` / `Graph-free`: `#DBC9E0` / `#7E5290`; `scGPT` / `No-graph`: `#FFD7A0` / `#CC7A22`; `CellOT`: `#FFDB63` / `#B8860B`; `Mean-shift`: `#A8CBBC` / `#3F7F66`; `Identity`: `#C7CBD0` / `#666D75`).
- **Open L-spine statistical axes**: top and right spines hidden on statistical charts; spatial tissue maps rendered with ROI callouts, scale bars, or zoom insets.
- **Four-format synchronized output**: vector `.pdf` (Type 42 TrueType fonts), editable `.svg` (`svg.fonttype = 'none'`), 350-DPI `.png`, and `.drawio` with bare bold lowercase panel labels (`a`–`i`).

## Script map

| Script | Target figures |
| --- | --- |
| `style_common.py` | Shared palette, colormaps, open L-spine helpers, zoom insets, and 4-format exporter |
| `plot_figure1_overview.py` | **Figure 1** (`a`–`e`): framework overview, architecture, loss, signaling cascade, and evaluation tracks |
| `plot_figure2_base.py`, `finalize_figure2_figure3_figure5.py` | **Figure 2** (`a`–`e`): 7-dataset expression, response-direction AUC, SpatialDM Moran *r*, *Ttr* maps, KDEs, and TF-support $W_1$ |
| `plot_figure3_base.py`, `finalize_figure2_figure3_figure5.py` | **Figure 3** (`a`–`f`): PSAPP pathway enrichment, LR ranking, spatial *Ncam1* maps, CCI network, and OmniPath enrichment |
| `plot_figure4_regulatory.py` | **Figure 4** (`a`–`i`): PSAPP transcriptional modules, GO enrichment, ligand–target heatmaps, cascades, and 4-fold MC38 anti-PD-1 validation |
| `plot_figure5_and_s18_base.py`, `tighten_figure5_figure6.py`, `finalize_figure2_figure3_figure5.py` | **Figure 5** (`a`–`h`): niche-gated counterfactual benchmark, cross-individual Visium/MERFISH/Xenium generalization, and single-cell scaling laws |
| `plot_figure6_ablation_base.py`, `tighten_figure5_figure6.py` | **Figure 6** (`a`–`i`): conditional residual architecture, message passing, and HVG/SVG stratification ablations |
| `supplementary/build_supp_s1_s5.py` .. `build_supp_s15_s18.py`, `rebuild_diverse_geometries.py`, `upgrade_si_dpi.py` | **Supplementary Figures S1–S21**: full 21-figure supplementary suite at 350-DPI / vector resolution |

## Environment variables

- `SPIKE_DATA_ROOT`: path to the released evaluation/experiment data directory (defaults to `./data`).
- `SPIKE_MANUSCRIPT_ROOT`: path to the manuscript output directory containing `Figures/`, `SupplementaryFigures/`, and `SupplementaryTables/` (defaults to `./manuscript`).
- For instant CPU-only inspection and SHA-256 verification of the bundled finalized PNGs without external data dependencies, run the [Jupyter notebooks](../notebooks/README.md).
