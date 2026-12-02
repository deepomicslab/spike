# Spike manuscript figures

The notebooks display the finalized manuscript figures (`Figures 1–6` and `Supplementary Figures S1–S18`). Open a notebook in Jupyter to view its saved previews, or run its cells to verify and display the bundled images. Each image cell checks the SHA-256 digest of the full-resolution PNG before displaying a preview. [Full-resolution assets and checksums](../assets/manuscript/) are bundled with the notebooks. Run Jupyter from this repository so the notebooks can locate their figure assets.

| Notebook | Contents |
| --- | --- |
| [Manuscript overview](current_manuscript.ipynb) | Figures 1–6 overview |
| [Figure 1](figure1.ipynb) | Complete figure and individual panels (a–e) |
| [Figure 2](figure2.ipynb) | Complete figure and individual panels (a–e) |
| [Figure 3](figure3.ipynb) | Complete figure and individual panels (a–f) |
| [Figure 4](figure4.ipynb) | Complete figure and individual panels (a–i) |
| [Figure 5](figure5.ipynb) | Complete figure and individual panels (a–h) |
| [Figure 6](figure6.ipynb) | Complete figure and individual panels (a–i) |
| [Supplementary figures](supplementary_figures.ipynb) | Supplementary Figures S1–S18 |

Multi-panel figure generation scripts are provided in [`../plotting/`](../plotting/README.md), and evaluation pipelines and summary tables for the microenvironment-gated, cross-individual single-cell, and State decoder-capacity benchmarks are in [`../benchmarks/`](../benchmarks/README.md).
