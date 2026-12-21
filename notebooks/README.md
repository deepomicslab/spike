# Spike notebooks

[Run Spike](run_spike.ipynb) fits the model on synthetic data. An optional local fit accepts a processed Visium ZIP through `SPIKE_ARCHIVE`. See the [input specification](../README.md#train-on-a-local-visium-archive).

## Main figures

Open the [overview](current_manuscript.ipynb) and run all cells to view the six figures. Each notebook below displays the individual panels and the assembled page directly from the editable draw.io document. The documents contain 43 lettered panels and a separate legend for Figure 3. Every panel and the shared legend is a native vector SVG. Figure 1 has a separate first page for the manuscript illustration. The second page contains the five computational examples. The main overview displays the first page. The plotting notebook builds the second page.

| Figure | Notebook | Editable source | SVG layers |
| --- | --- | --- | --- |
| 1. Overview | [Panel code](figure1.ipynb) | [Figure1_overview.drawio](drawio/Figure1_overview.drawio) | 1 + 5 |
| 2. Benchmarking | [Panel code](figure2.ipynb) | [Figure2_benchmark.drawio](drawio/Figure2_benchmark.drawio) | 5 |
| 3. Generalization | [Panel code](figure3.ipynb) | [Figure3_generalization.drawio](drawio/Figure3_generalization.drawio) | 8 + legend |
| 4. Ablations | [Panel code](figure4.ipynb) | [Figure4_ablation.drawio](drawio/Figure4_ablation.drawio) | 10 |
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

[Supplementary Figures 1–22](supplementary_figures.ipynb) reads local files named `FigureS01.png` through `FigureS22.png` from `SPIKE_FIGURE_DIR` or the ignored `assets/manuscript/` directory. An optional local `sha256.json` maps each filename to its expected SHA-256 digest.

## Analysis choices for the release

- Figure 3a reports correlations from the displayed ensemble maps. The calculation first averages predicted expression across seeds, computes the dual-axis shift, then correlates within receivers. Other panels retain their specified run-level summaries.
- Figure 4 uses the same Version B table as the matched ablation analysis. Response and neighborhood error columns are separate. The Input-skip control uses its dedicated file.
- For Figure 5a the CellNEST and Spike columns both refer to control tissue. Pathway display labels and literature annotations still come from the manuscript tables. The comparator columns refer to source and target tissue. Figures 5b and 5d use the replayed scores from the non-self graph. The eligibility cutoff starts at 20% and expands to 25% if fewer than ten interactions pass. Marker calls come from cluster records. The NCAM1 map uses all edges for that pair.
- Figure 6b uses all nonconstant measured genes from the union of the five learned target sets in the observed treated test section. It recomputes the original adaptive clustering and verifies module membership before applying annotations. Figure 6c sorts all terms by library-wide BH-adjusted P, raw P and term identifier. The first 12 terms are shown. The measured regulon is intersected with library genes before the within-regulon test.
- Figure 6d is illustrative. Its axes are chosen before loading model predictions, from the treated PSAPP training spots using one- to three-hop receptor support and positive regulator–target correlations. The selection takes the 12 highest-maximum distinct ligand profiles, then the 14 targets with the largest maxima in those rows. Alphabetical order resolves ties. Each method uses its complete measured path maximum for scaling. Full-set Jaccard scores use the observed treated test reference independently of the heatmap. No ranking should be inferred from the number of nonzero columns.
- Model inputs are read from `SPIKE_DATA_ROOT`. The run directories and comparator inputs are explicit in `study_data.py`. The fold-to-file mapping uses condition labels and recorded hashes. `regulatory_analysis.py` reads only the complete target sets for the observed section and the two deterministic baselines from the stored coverage analysis.

## Supplementary checks

The manuscript folder SpikeVector contains the SVG subdirectory or the numbered SpikeSVG zip files. When present, these verified SVGs take priority for all 22 supplementary previews. The notebook can also use the standalone figures supplied with a previous manuscript copy. In that layout the `SupplementaryFigures/SpikeDataS1.pdf` through `SpikeDataS22.pdf` take precedence over generic PNG previews. For S7 the notebook requires `SupplementaryFigures/SpikePairCorrelations.pdf` and checks its release digest. For the other figures, setting `SPIKE_CHARTS_ROOT` checks each PDF against `checks/embedded.csv` in the numerical chart archive. With both study and chart inputs, the notebook generates S7 from raw predictions and target pairs selected on the training split only. Reproducibility checks cover S6, S9, S11, the MERFISH upper quartile, S15–16, S18–20 and MC38. S18 preserves its dataset-specific module assignments as a fixed reference. S11 is checked using all seed-level records. S19–20 are checked against the stored network inputs. Existing images without the required numerical archives provide previews only.

## Layout of Figures 2 and 3

With `SPIKE_DATA_ROOT` set, run `figure2.ipynb` and `figure3.ipynb` from the first cell. The benchmark and generalization panels use the manuscript coordinates in [manuscript_layout.py](manuscript_layout.py). Each plot is built directly from the study inputs. The notebooks export 13 individual SVG panels and the separate Figure 3 legend to `outputs/main_figures/panels/`. The editable documents and print PDFs share the same coordinates. Figure 2b uses Spike medians for the dashed reference lines. Its large markers and whiskers show means and sample standard deviations. Figure 3a uses a single colour scale label and a common zoom window across the reference and three predictions.

## Vector validation

Run python scripts/check_vectors.py from the repository root to inspect every source. The check rejects bitmaps, external SVG assets and invalid internal references. Rebuild the six notebooks with the study inputs and run python scripts/check_vectors.py --rebuilt to compare their SVGs to the distributed panels in the same environment. The manuscript illustration is separately designed. Figure 3h uses 55% background opacity. To regenerate the eight layers of Supplementary Figure 7 use python scripts/vector_s7.py with the study inputs. The other supplementary figures can be viewed with the manuscript package. The repository does not distribute the study archives.
