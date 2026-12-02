# Microenvironment-gated, cross-individual single-cell, and State capacity benchmarks

This directory provides the experiment pipelines and summary metric tables supporting **Figure 5** (`Figure5_generalization`) and **Supplementary Figure S18**:

1. **`niche_counterfactual/`** (**Figure 5a–c**, **Supplementary Table S7**): Dual-track ground-truth microenvironment-gated counterfactual benchmarks across real 10x Visium scaffolds and negative-binomial single-cell tissues ($\gamma \in \{0, 0.25, 0.5, 0.75, 1.0\}$; seeds 41/42/43).
2. **`cross_animal_visium/`** (**Figure 5d**, **Supplementary Table S8**): Strict cross-animal 6-fold evaluation across 12 coronal mouse brain Visium sections (`GSE203424`, WT and PSAPP genotypes) with zero target-tissue spot sharing.
3. **`singlecell_spatial/`** (**Figure 5e–h**, **Supplementary Table S8**): Cross-individual single-cell generalization on 19 mouse brains profiled by MERFISH under lipopolysaccharide neuroinflammation and clinical human basal cell carcinoma 10x Xenium biopsies under anti-PD-1 therapy (`GSE291246`), plus single-CPU runtime and peak-RSS scaling from 1,000 to 20,000 single cells.
4. **`state_decoder_capacity/`** (**Supplementary Figure S18**): Controlled comparison against uncompressed 256-dimensional and full 2,058-dimensional State foundation-model embeddings as well as multivariate energy-distance Set-Transformer decoders across all seven paired Visium datasets.
5. **`tables/`**: Precomputed per-run, per-fold, and across-cohort summary CSV tables backing Figure 5 and Supplementary Figure S18.
