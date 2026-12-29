# Spike notebooks

[Run Spike](run_spike.ipynb) fits the model on synthetic data. An optional local fit accepts a processed Visium ZIP through `SPIKE_ARCHIVE`. See the [input specification](../README.md#train-on-a-local-visium-archive).

## Main figures

Open the [overview](current_manuscript.ipynb) and run all cells to view the six figures. Each notebook below displays the individual panels and the assembled page directly from the editable draw.io document. The documents contain 44 lettered panels and a separate legend for Figure 3. Every panel and the shared legend is a native vector SVG. Figure 1 has a separate first page for the manuscript illustration. The second page contains the five computational examples. The main overview displays the first page. The plotting notebook builds the second page.

| Figure | Notebook | Editable source | SVG layers |
| --- | --- | --- | --- |
| 1. Overview | [Panel code](figure1.ipynb) | [Figure1_overview.drawio](drawio/Figure1_overview.drawio) | 1 + 5 |
| 2. Benchmarking | [Panel code](figure2.ipynb) | [Figure2_benchmark.drawio](drawio/Figure2_benchmark.drawio) | 5 |
| 3. Generalization | [Panel code](figure3.ipynb) | [Figure3_generalization.drawio](drawio/Figure3_generalization.drawio) | 8 + legend |
| 4. Ablations | [Panel code](figure4.ipynb) | [Figure4_ablation.drawio](drawio/Figure4_ablation.drawio) | 11 |
| 5. Cell–cell communication | [Panel code](figure5.ipynb) | [Figure5_cci.drawio](drawio/Figure5_cci.drawio) | 6 |
| 6. Regulatory cascades | [Panel code](figure6.ipynb) | [Figure6_regulatory.drawio](drawio/Figure6_regulatory.drawio) | 9 |

Each panel occupies its own layer. Open the document in diagrams.net to adjust placement and labels. To retrieve the original bytes of panel b after running a figure notebook's first code cell, use `raw, extension = figure.extract("b")`. The separate legend in Figure 3 uses the key `legend`.

## Redrawing from local analysis inputs

By default the notebooks display the supplied graphics without loading external data. To rebuild them with Matplotlib, set `SPIKE_DATA_ROOT` to the directory containing the original `outputs/` and `experiments/` trees. Figure 5 additionally uses `SPIKE_MANUSCRIPT_ROOT/SupplementaryTables/` for the pathway names and literature highlights. Figure 6 uses PSAPP training observations and curated priors. The cells specify the relative input filenames. These external files are required only for redrawing. Plotting uses existing analysis outputs and does not retrain the models.

From the repository root, after [installing the notebook dependencies](../README.md#notebooks), run an individual rebuild with the corresponding inputs available.

```bash
export SPIKE_DATA_ROOT=/path/to/DrugPerturb
export SPIKE_MANUSCRIPT_ROOT=/path/to/SpikeTime
python scripts/execute_figure_notebooks.py --figure 5
```

The rebuilt panels, previews and editable documents are written to `outputs/main_figures/`. All six plotting notebooks produce vector PDF previews of their plots. For Figure 1 the computational overview remains separate from the manuscript illustration. Figure 1d reuses the complete training-selected 12 by 14 matrix from the same procedure as Figure 6d. The distributed sources remain untouched. Unset `SPIKE_DATA_ROOT` to return to viewing the distributed files.

## Supplementary figures

[Supplementary Figures 1–21](supplementary_figures.ipynb) follows the printed captions. Each heading identifies the corresponding PDF under `SPIKE_MANUSCRIPT_ROOT/SpikeVector/`. The notebook checks the SHA-256 digest of each PDF before displaying it. If a PDF is missing, a verified matching SVG is accepted where available. The revised edge and noise panels require their named PDFs. Files from older bundles with different hashes are rejected.

| Printed figure | Source in SpikeVector |
| --- | --- |
| 1–3 | `FigureS1.pdf` through `FigureS3.pdf` |
| 4 | `FigureS12.pdf` |
| 5 | `FigureS22.pdf` |
| 6 | `FigureS13-Edges.pdf` |
| 7 | `FigureS4-remainder.pdf` |
| 8–14 | `FigureS5.pdf` through `FigureS11.pdf` |
| 15–18 | `FigureS14.pdf` through `FigureS17.pdf` |
| 19–21 | `FigureS19.pdf` through `FigureS21.pdf` |

For local PNG previews, unset `SPIKE_MANUSCRIPT_ROOT` and set `SPIKE_FIGURE_DIR`. Use the two-digit source identifier, for example `FigureS07.png` for printed Supplementary Figure 10. An optional `sha256.json` maps each PNG filename to its expected digest.

## Analysis choices for the release

- Figure 3a reports correlations from the displayed ensemble maps. The calculation first averages predicted expression across seeds, computes the dual-axis shift, then correlates within receivers. Panels d–g omit No-graph, which remains in the simulation comparisons in b and c. Panel h reports gain over Non-spatial for the simulated and measured contrasts.
- Figure 4 uses the plotted seven-dataset means in `outputs/spike_lrb_fig156_sync_20261204/fig6/fig6_7dataset_ablation_metrics.csv`. The notebook verifies this file independently of the Version B audit in `scripts/check_study.py`. Panel c compares Full with Non-spatial and LR-shuffled. Panels j and k show the five-zone shifts and errors for mitotic/E2F and SHH progenitor programs. Response and neighborhood error columns are separate. The Input-skip control uses its dedicated file.
- In the Spike panel of Figure 5a, Src denotes CellNEST and Tgt denotes Spike. Both rankings use the control graph. Pathway display labels and literature annotations still come from the manuscript tables. The comparator columns refer to source and target tissue. Figures 5b and 5d use the replayed scores from the non-self graph. The eligibility cutoff starts at 20% and expands to 25% if fewer than ten interactions pass. Marker calls come from cluster records. The NCAM1 map uses all edges for that pair.
- Figure 6b reports Jaccard indices between each method's full inferred target set and the targets inferred from observed treated PSAPP test spots. The x-axis starts at zero. Identity and Mean-shift are deterministic baselines.
- Figure 6c sorts all terms by library-wide BH-adjusted P, raw P and term identifier. The first 12 terms are shown. The measured regulon is intersected with library genes before the within-regulon test.
- Figure 6d is illustrative. Its axes are chosen before loading model predictions, from the treated PSAPP training spots using one- to three-hop receptor support and positive regulator–target correlations. The selection takes the 12 highest-maximum distinct ligand profiles, then the 14 targets with the largest maxima in those rows. Alphabetical order resolves ties. Each method uses its complete measured path maximum for scaling. Full-set Jaccard scores use the observed treated test reference independently of the heatmap. No ranking should be inferred from the number of nonzero columns.
- Model inputs are read from `SPIKE_DATA_ROOT`. The run directories and comparator inputs are explicit in `study_data.py`. The fold-to-file mapping uses condition labels and recorded hashes. `regulatory_analysis.py` reads only the complete target sets for the observed section and the two deterministic baselines from the stored coverage analysis.

## Supplementary checks

The optional numerical audit uses the original analysis IDs. It checks training-selected pairs for printed Supplementary Figure 10, graph settings for Figure 14 and the MERFISH upper quartile for Figure 6. It also checks the archived module inputs as independent controls. Those files are excluded from the current figure sequence. The source file for printed Supplementary Figure 18 shows cell type composition.

## Layout of Figures 2 and 3

With `SPIKE_DATA_ROOT` set, run `figure2.ipynb` and `figure3.ipynb` from the first cell. The benchmark and generalization panels use the manuscript coordinates in [manuscript_layout.py](manuscript_layout.py). Each plot is built directly from the study inputs. The notebooks export 13 individual SVG panels and the separate Figure 3 legend to `outputs/main_figures/panels/`. The editable documents and print PDFs share the same coordinates. Figure 2b uses Spike medians for the dashed reference lines. Its large markers and whiskers show means and sample standard deviations. Figure 3a uses a single colour scale label and a common zoom window across the reference and three predictions.

## Vector validation

Run `python scripts/check_vectors.py` from the repository root to inspect every source. The check rejects bitmaps, external SVG assets and invalid internal references. Rebuild the six notebooks with the study inputs and run `python scripts/check_vectors.py --rebuilt` to compare their SVGs to the distributed panels in the same environment. The manuscript illustration is separately designed. To regenerate the eight layers of Supplementary Figure 10 (source ID S7) use `python scripts/vector_s7.py` with the study inputs. The other supplementary figures can be viewed with the manuscript package. The repository does not distribute the study archives.
