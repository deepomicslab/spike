# Spike | Numerical checks for the manuscript revision

The local analyses use the two-stage PyTorch implementation from [acf2749](https://github.com/deepomicslab/spike/tree/acf2749dcf84af238f4eb2282349751bc70d295a). They leave all original predictions and selected checkpoints untouched.

## Quick check with the enclosed SHH data

Use Python 3.12. Run the commands from the extracted reproduction directory. The first command after installation takes observed C1/A1 profiles from the processed SHH archive, matches spot identifiers and gene names, and recomputes every five-zone RMSE from the three frozen prediction subsets. It draws the E2F and progenitor curves underlying Fig. 4j alongside the neuronal differentiation result from Supplementary Fig. 14. The plot has sample standard deviations across three initializations. The yellow band is the mixed interface.

```sh
python3 -m pip install -r requirements.txt
python3 shh_panel.py data results/fixed
python3 replay.py data results/refit
```

The second analysis refits the model for seeds 41, 42 and 43. It reads the archived split-specific graphs, input expression, and fixed train/validation group contrasts and masks. It rebuilds LR fluxes and their contrasts and fits Stage 1 and Stage 2 with validation selection. It reports per-seed differences from the original Fig. 2 metrics, five-zone shifts, and a plot. It does not write over the fixed predictions. The reported maximum absolute pre-normalization residual mean is measured over genes. Post-normalization quantities compare the final predicted gene means with normalized Stage 1 gene means. Predictions can differ after refitting. The manuscript's primary metrics still refer to the frozen runs.

## Additional analyses with the project's processed archives

In the DrugPerturb project, DATA is the absolute path to outputs/zenodo_datasets_20261122. The full archive set is required for these commands. Only SHH.zip is copied into the compact reproduction package. The project-side SHA256SUMS.txt records the expected input digests. Scripts consume archives directly without unpacking them.

```sh
python3 replay.py "$DATA" results/refit_all all
python3 blocked.py "$DATA" results/spatial 2
python3 mc38.py "$DATA" results/mc38
```

The last numeric argument of blocked.py controls the number of worker processes. Use 1 on a low-memory computer. Both arms have the same held-out spots and the same training size within each pair. Groups in this sensitivity analysis are learned from training expression for all seven pairs. The resulting scores and the original random-split scores have different test populations. Non-spatial is the fitted first stage. No-graph retains the second-stage own-cell head and identical contrast supervision. Identity and Mean-shift are deterministic. The spatial design does not constitute animal-level validation.

The MC38 script uses the response groups from [GSE284989](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE284989) and all 21 study sections, excluding the different technical protocol. It uses one observation per animal for group contrasts. Repeated sections occur for both responders and none of the nonresponders. The label allocations and marker-score analysis are descriptive. They do not establish response prediction independent of cell mixture.

## Provenance and boundaries

- samples.csv maps identifiers to the original studies and conditions, including [GSE217058](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE217058). SHH uses C1 and A1 from E-MTAB-11720. The processed 5,000-gene panel has harmonized symbols. Species labels are for compartments.
- inputs/*.npz contain archived group contrast weights and gene masks or the program-gene subset of frozen SHH predictions, as indicated by the filename. zones.csv contains independent compartment assignments. programs.json contains the six gene sets. reference.csv supplies previously reported endpoint values for comparison only.
- Protein engagement, ligand identity and cell-intrinsic effects cannot be identified by these checks. The workflow starts at the processed archive. Original raw-read processing and the upstream species harmonization cannot be reconstructed from this package.
- The project also retains the scripts for recomputation of the training-source Moran sets, PSAPP spot scores, extraction of reference contrasts and manuscript assembly. These depend on the local analysis tree. The standalone commands above do not require that tree for the enclosed SHH demonstration.

