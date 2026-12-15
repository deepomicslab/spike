# Published Spike model architecture (`perturb.models.spike_lrb`)

The published two-stage Spike model described in **Methods §4.1–4.2** is implemented in [`perturb/models/spike_lrb.py`](../perturb/models/spike_lrb.py) and requires only PyTorch and NumPy:

```python
from perturb.models.spike_lrb import (
    Stage1OwnResidual,
    Stage2LRChannelResidual,
    build_symmetrized_knn,
    build_threshold_positive_lr_flux,
    compute_intracellular_tf_support,
    fit_stage1,
    fit_stage2,
)
```

## Two-stage orthogonal decomposition

1. **Threshold-positive LR-channel flux bottleneck (`build_threshold_positive_lr_flux`)**:
   - Symmetrized $k=20$ nearest-neighbor graph ($a_{ij}\in\{0,1,2\}$).
   - Within-cell $q$th expression percentile cutoff $\tau_i = Q_q(x_i)$ ($q=0.98$ on Visium arrays; $q=0.92$ on targeted single-cell panels with $M<800$), with fallback $\tau_i=\max_g x_{i,g}$ whenever $Q_q(x_i)=\min_g x_{i,g}$ combined with strict positivity $x_{j,l_c}x_{i,r_c}>0$.
   - Aggregates incoming threshold-positive edges per receiver $i$ and curated CellNEST channel $c$ into $F_{i,c}=\sum_{(j\to i,c)\in E}(a_{ji}/40)\log(1+x_{j,l_c}x_{i,r_c})$.
2. **Stage 1 (`Stage1OwnResidual`, `fit_stage1`)**:
   - Anchors predictions to baseline expression $x_i$ and the training-population shift $\Delta\mu = \bar{y}_{\mathrm{train}}-\bar{x}_{\mathrm{train}}$ with a 32-unit `Linear -> LayerNorm -> GELU` own-cell encoder and zero-initialized residual head $\delta_i^{(1)}$.
3. **Stage 2 (`Stage2LRChannelResidual`, `fit_stage2`)**:
   - Freezes Stage 1, scales each LR channel by its training RMS $\sigma_c=\sqrt{\mathrm{mean}_i(F_{i,c}^2)+10^{-6}}$ with unseen-channel mask $m_c$, gates $\tanh(W_\phi \tilde{F}_i)$ by receiver context $1+\tanh(W_{\mathrm{ctx}}h_i^{\mathrm{own}}+b_{\mathrm{ctx}})$, pairs it with own-cell contrast calibration $W_{\mathrm{own}}h_i^{\mathrm{own}}$, and enforces section-wise zero-centering $\delta_i^{(2)}=d_i-\bar{d}$.
   - Setting `include_lr_branch=False` constructs the exact protocol-matched `No-graph` ablation (zero graph/flux parameters, $\delta^{(2)}_{\mathrm{LR}}\equiv 0$).

The legacy single-stage graph-attention module (`perturb/models/conditional_residual.py`) and October historical tables (`reproduction/`) are retained unchanged for archival provenance.
