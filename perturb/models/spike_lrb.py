"""Portable PyTorch implementation of the two-stage Spike conditional residual framework
with a curated ligand-receptor (LR) channel flux bottleneck (Methods §4.1-4.2).

Architecture summary:
  Stage 1 (`Stage1OwnResidual`):
    h_i^{own}     = GELU(LayerNorm(W_in x_i + b_in))
    b_i^{(1)}     = x_i + Delta_mu + (W_1 h_i^{own} + b_1)      [W_1, b_1 zero-initialized]
    y_hat_i^{(1)} = C(b_i^{(1)})

  Stage 2 (`Stage2LRChannelResidual`, with Stage 1 frozen):
    F_{i,c}       = sum_{e:(j->i,c) in E} (a_{ji} / 40) * log(1 + x_{j,l_c} * x_{i,r_c})
    F_tilde_{i,c} = m_c * tanh(F_{i,c} / (2 * sigma_c))
    h_i^{LR}      = tanh(W_phi F_tilde_i) * (1 + tanh(W_ctx h_i^{own} + b_ctx))
    d_i           = W_own h_i^{own} + W_2 h_i^{LR}
    delta_i^{(2)} = d_i - mean_n(d_n)                           [section-wise zero-centered]
    y_hat_i       = C(b_i^{(1)} + delta_i^{(2)})

Setting `include_lr_branch=False` yields the protocol-matched `No-graph` control
(retaining only the own-cell calibration branch `W_own h_i^{own}` with zero LR/graph parameters).
Requires only PyTorch and NumPy (no PyTorch Geometric dependency).
"""
from __future__ import annotations

import random
import numpy as np
import torch
import torch.nn as nn

from perturb.salience import ensemble_salience


def canonicalize_torch(x: torch.Tensor) -> torch.Tensor:
    """Clip to [0, 20], invert log1p, normalize library size to 10^4, and reapply log1p."""
    counts = torch.expm1(x.clamp(min=0.0, max=20.0))
    return torch.log1p(counts * (10000.0 / counts.sum(dim=1, keepdim=True).clamp_min(1e-12)))


def canonicalize_np(x: np.ndarray) -> np.ndarray:
    """NumPy equivalent of `canonicalize_torch`."""
    counts = np.expm1(np.clip(np.asarray(x, dtype=np.float64), 0.0, 20.0))
    mass = np.maximum(counts.sum(axis=1, keepdims=True), 1e-12)
    return np.log1p(counts * (10000.0 / mass)).astype(np.float32)


def build_symmetrized_knn(coords: np.ndarray, k: int = 20) -> np.ndarray:
    """Build symmetrized kNN adjacency weights a_{ij} in {0, 1, 2} (2 = mutual kNN, 1 = one-sided)."""
    pts = np.asarray(coords, dtype=np.float64)
    n = len(pts)
    if n <= 1:
        return np.zeros((n, n), dtype=np.float32)
    k_eff = min(k, n - 1)
    d2 = np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=-1)
    np.fill_diagonal(d2, np.inf)
    nn_idx = np.argpartition(d2, kth=k_eff - 1, axis=1)[:, :k_eff]
    directed = np.zeros((n, n), dtype=np.float32)
    rows = np.repeat(np.arange(n), k_eff)
    directed[rows, nn_idx.ravel()] = 1.0
    return directed + directed.T


def build_threshold_positive_lr_flux(
    x: np.ndarray,
    adjacency: np.ndarray,
    lr_pairs_idx: list[tuple[int, int]],
    quantile: float | None = None,
) -> tuple[np.ndarray, list[tuple[int, int, int, float]]]:
    """Construct sparse threshold-positive LR-channel flux matrix F in R^{N x C_LR} (Eqs. 1-2).

    Enforces within-cell quantile cutoff tau_i = Q_q(x_i) with fallback tau_i = max_g x_{i,g}
    whenever Q_q(x_i) == min_g x_{i,g}, combined with strict positivity x_{j,l} * x_{i,r} > 0
    so sparse or all-zero profiles cannot introduce spurious edges.
    """
    arr = np.asarray(x, dtype=np.float64)
    adj = np.asarray(adjacency, dtype=np.float64)
    n_cells, n_genes = arr.shape
    q = (0.98 if n_genes >= 800 else 0.92) if quantile is None else float(quantile)

    tau = np.quantile(arr, q, axis=1)
    row_min = arr.min(axis=1)
    row_max = arr.max(axis=1)
    fallback = np.isclose(tau, row_min, rtol=0.0, atol=1e-12)
    tau[fallback] = row_max[fallback]

    senders, receivers = np.nonzero(adj > 0)
    keep_neq = senders != receivers
    senders, receivers = senders[keep_neq], receivers[keep_neq]
    a_ji = adj[senders, receivers]

    flux = np.zeros((n_cells, len(lr_pairs_idx)), dtype=np.float32)
    edges: list[tuple[int, int, int, float]] = []
    for c_idx, (l_idx, r_idx) in enumerate(lr_pairs_idx):
        xl = arr[senders, l_idx]
        xr = arr[receivers, r_idx]
        prod = xl * xr
        mask = (xl >= tau[senders]) & (xr >= tau[receivers]) & (prod > 0.0)
        if np.any(mask):
            s_m = senders[mask]
            r_m = receivers[mask]
            w_m = (a_ji[mask] / 40.0) * np.log1p(prod[mask])
            np.add.at(flux[:, c_idx], r_m, w_m.astype(np.float32))
            for js, ir, wv in zip(s_m.tolist(), r_m.tolist(), w_m.tolist()):
                edges.append((js, ir, c_idx, float(wv)))
    return flux, edges


def compute_intracellular_tf_support(
    x: np.ndarray,
    pathway_adj: np.ndarray,
    receptor_indices: list[int],
    tf_indices: list[int],
    min_detected_cells: int = 5,
) -> np.ndarray:
    """Compute 1-to-3-hop unsigned intracellular receptor-TF path support S_{c,r,t} (Eq. 6).

    Restricts propagation to pathway genes with strictly positive expression in at least
    `min_detected_cells` cells, guaranteeing strictly positive cross-cell maxima and
    preventing undetected all-zero genes from being mapped to 1 after 1e-10 flooring.
    """
    arr = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    n_cells, n_genes = arr.shape
    lo = arr.min(axis=1, keepdims=True)
    span = arr.max(axis=1, keepdims=True) - lo
    scaled = np.divide(arr - lo, span, out=np.zeros_like(arr), where=span > 0.0)

    detected = (arr > 0.0).sum(axis=0) >= int(min_detected_cells)
    work = np.zeros_like(scaled)
    work[:, detected] = scaled[:, detected]

    totals = work.sum(axis=1, keepdims=True)
    pos_totals = totals[totals > 0.0]
    med_total = float(np.median(pos_totals)) if pos_totals.size > 0 else 1.0
    normed = np.divide(work * med_total, totals, out=np.zeros_like(work), where=totals > 0.0)

    floored = np.zeros_like(normed)
    floored[:, detected] = np.maximum(normed[:, detected], 1e-10)
    gmax = floored.max(axis=0, keepdims=True)
    xc = np.divide(floored, gmax, out=np.zeros_like(floored), where=(gmax > 0.0) & detected[None, :])

    A = (np.asarray(pathway_adj, dtype=np.float64) > 0).astype(np.float64)
    A2 = A @ A
    A3 = A2 @ A
    n_counts = [A, A2, A3]

    out = np.zeros((n_cells, len(receptor_indices), len(tf_indices)), dtype=np.float32)
    for ci in range(n_cells):
        d_vec = xc[ci]
        w1 = A * d_vec[None, :]
        w2 = (w1 @ A) * d_vec[None, :]
        w3 = (w2 @ A) * d_vec[None, :]
        s_mat = np.zeros((n_genes, n_genes), dtype=np.float64)
        for h, (wh, nh) in enumerate(zip((w1, w2, w3), n_counts), start=1):
            ratio = np.divide(wh, nh, out=np.zeros_like(wh), where=nh > 0.0)
            s_mat += np.power(np.maximum(ratio, 0.0), 1.0 / h)
        out[ci] = s_mat[np.ix_(receptor_indices, tf_indices)].astype(np.float32)
    return out


class Stage1OwnResidual(nn.Module):
    """Stage 1 own-cell encoder anchored to source expression and training mean shift (Eq. 3)."""

    def __init__(self, n_genes: int, shift: torch.Tensor, width: int = 32):
        super().__init__()
        self.register_buffer("shift", shift.detach().clone())
        self.own = nn.Sequential(nn.Linear(n_genes, width), nn.LayerNorm(width), nn.GELU())
        self.head = nn.Linear(width, n_genes)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def encode_and_logit(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.own(x)
        return h, x + self.shift + self.head(h)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.own(x)
        delta = self.head(h)
        return canonicalize_torch(x + self.shift + delta), delta


class Stage2DecomposedResidual(nn.Module):
    """Stage 2 section-wise zero-centered residual pairing own-cell calibration with
    receiver-context-gated LR-channel fluxes (Eq. 4).
    """

    def __init__(
        self,
        in_channels: int,
        n_genes: int,
        f_scale: torch.Tensor | None,
        seen_mask: torch.Tensor | None,
        width: int = 32,
        is_dense_knn: bool = False,
        include_lr_branch: bool = True,
    ):
        super().__init__()
        self.is_dense_knn = bool(is_dense_knn)
        self.include_lr_branch = bool(include_lr_branch)

        if self.include_lr_branch:
            assert f_scale is not None and seen_mask is not None
            self.register_buffer("f_scale", f_scale.detach().clone())
            self.register_buffer("seen_mask", seen_mask.detach().clone())
            self.phi = nn.Linear(in_channels, width, bias=False)
            nn.init.normal_(self.phi.weight, std=0.05 / max(1.0, (in_channels / 32.0) ** 0.5))
            self.ctx_gate = nn.Linear(width, width)
            nn.init.zeros_(self.ctx_gate.weight)
            nn.init.zeros_(self.ctx_gate.bias)
            self.niche_lr_out = nn.Linear(width, n_genes, bias=False)
            nn.init.zeros_(self.niche_lr_out.weight)

        self.own_contrast_out = nn.Linear(width, n_genes, bias=True)
        nn.init.zeros_(self.own_contrast_out.weight)
        nn.init.zeros_(self.own_contrast_out.bias)

    def normalize_flux(self, F_raw: torch.Tensor | None) -> torch.Tensor | None:
        if not self.include_lr_branch or F_raw is None:
            return None
        if self.is_dense_knn:
            return (F_raw / self.f_scale).clamp(-5.0, 5.0) * self.seen_mask
        return torch.tanh(F_raw / (2.0 * self.f_scale)) * self.seen_mask

    def forward_decomposed(
        self,
        base_logit: torch.Tensor,
        h_own: torch.Tensor,
        f_norm: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        d_own_raw = self.own_contrast_out(h_own)
        d2_own = d_own_raw - d_own_raw.mean(dim=0, keepdim=True)
        if self.include_lr_branch:
            assert f_norm is not None
            h_lr = torch.tanh(self.phi(f_norm)) * (1.0 + torch.tanh(self.ctx_gate(h_own)))
            d_lr_raw = self.niche_lr_out(h_lr)
            d2_lr = d_lr_raw - d_lr_raw.mean(dim=0, keepdim=True)
        else:
            d2_lr = torch.zeros_like(d2_own)
        d2 = d2_own + d2_lr
        return canonicalize_torch(base_logit + d2), d2, d2_own, d2_lr

    def forward_prenorm(
        self,
        base_logit: torch.Tensor,
        h_own: torch.Tensor,
        f_norm: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pred, d2, _, _ = self.forward_decomposed(base_logit, h_own, f_norm)
        return pred, d2

    def forward(
        self,
        base_logit: torch.Tensor,
        h_own: torch.Tensor,
        F_raw: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_prenorm(base_logit, h_own, self.normalize_flux(F_raw))

    @torch.no_grad()
    def raw_edge_salience(self, h_own: torch.Tensor,
                          edges: list[tuple[int, int, int, float]]) -> np.ndarray:
        """Return one raw score per (sender, receiver, channel, flux) tuple."""
        if not self.include_lr_branch or not edges:
            return np.zeros(len(edges), dtype=np.float32)
        if self.is_dense_knn:
            raise ValueError("Channel salience requires ligand–receptor features")
        c_norm = torch.linalg.vector_norm(self.niche_lr_out.weight, dim=0)
        gate = 1.0 + torch.tanh(self.ctx_gate(h_own))
        scores = np.empty(len(edges), dtype=np.float32)
        for start in range(0, len(edges), 65536):
            part = edges[start:start + 65536]
            sender, receiver, channel, flux = (np.asarray(col) for col in zip(*part))
            if (any(a.dtype.kind not in "iu" or (a < 0).any() for a in (sender, receiver, channel))
                    or (sender == receiver).any() or max(sender.max(), receiver.max()) >= len(h_own)
                    or channel.max() >= self.phi.in_features or not np.isfinite(flux).all()
                    or (flux < 0).any()):
                raise ValueError("Invalid non-self ligand–receptor edge")
            sensitivity = gate[receiver] * self.phi.weight.T[channel] * c_norm
            gain = torch.linalg.vector_norm(sensitivity, dim=1) + 1e-4
            scores[start:start + len(part)] = gain.cpu().numpy() * flux
        return scores

    @torch.no_grad()
    def compute_edge_salience(self, h_own: torch.Tensor,
                              edges: list[tuple[int, int, int, float]]) -> np.ndarray:
        """Single-fit score. Use ensemble_salience for the multi-seed analysis."""
        return ensemble_salience([(self, h_own)], edges)


Stage2LRChannelResidual = Stage2DecomposedResidual


def fit_stage1(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    seed: int = 42,
    steps: int = 200,
    lambda_res: float = 0.01,
) -> Stage1OwnResidual:
    """Optimize Stage 1 own-cell residual over 200 Adam updates (Eq. 5)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    shift = y_tr.mean(dim=0) - x_tr.mean(dim=0)
    t_mean_tr = y_tr.mean(dim=0)
    t_mean_va = y_va.mean(dim=0)

    model = Stage1OwnResidual(x_tr.shape[1], shift, width=32)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_val = float("inf")
    best_state = None
    for step in range(steps + 1):
        if step > 0:
            model.train()
            opt.zero_grad(set_to_none=True)
            pred, delta = model(x_tr)
            loss = (pred.mean(dim=0) - t_mean_tr).square().mean() + lambda_res * delta.square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        if step % 10 == 0:
            model.eval()
            with torch.no_grad():
                pv, _ = model(x_va)
                v_pop = float((pv.mean(dim=0) - t_mean_va).square().mean())
            if v_pop < best_val - 1e-12:
                best_val = v_pop
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    return model


def fit_stage2(
    stage1: Stage1OwnResidual,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    F_tr: torch.Tensor | None,
    F_va: torch.Tensor | None,
    mask: torch.Tensor,
    ws_grp_tr: torch.Tensor,
    wt_grp_tr: torch.Tensor,
    ws_grp_va: torch.Tensor,
    wt_grp_va: torch.Tensor,
    ws_lr_tr: torch.Tensor,
    wt_lr_tr: torch.Tensor,
    ws_lr_va: torch.Tensor,
    wt_lr_va: torch.Tensor,
    seed: int = 42,
    is_dense_knn: bool = False,
    include_lr_branch: bool = True,
    steps: int = 200,
    lambda_res: float = 0.01,
) -> Stage2DecomposedResidual:
    """Optimize Stage 2 zero-centered residual with Stage 1 frozen over 200 Adam updates (Eq. 5)."""
    random.seed(seed + 100)
    np.random.seed(seed + 100)
    torch.manual_seed(seed + 100)

    with torch.no_grad():
        h_tr, base_tr = stage1.encode_and_logit(x_tr)
        h_va, base_va = stage1.encode_and_logit(x_va)

    if include_lr_branch:
        assert F_tr is not None and F_va is not None
        if is_dense_knn:
            f_scale = F_tr.std(dim=0, unbiased=False).clamp_min(1e-3)
            seen = (F_tr.abs().max(dim=0).values > 1e-6).float()
        else:
            f_scale = torch.sqrt((F_tr ** 2).mean(dim=0) + 1e-6)
            seen = (F_tr.max(dim=0).values > 0).float()
        model = Stage2DecomposedResidual(
            in_channels=F_tr.shape[1],
            n_genes=x_tr.shape[1],
            f_scale=f_scale,
            seen_mask=seen,
            width=32,
            is_dense_knn=is_dense_knn,
            include_lr_branch=True,
        )
        with torch.no_grad():
            fn_tr = model.normalize_flux(F_tr)
            fn_va = model.normalize_flux(F_va)
    else:
        model = Stage2DecomposedResidual(
            in_channels=0,
            n_genes=x_tr.shape[1],
            f_scale=None,
            seen_mask=None,
            width=32,
            is_dense_knn=False,
            include_lr_branch=False,
        )
        fn_tr = fn_va = None

    t_mean_tr = y_tr.mean(dim=0)
    t_mean_va = y_va.mean(dim=0)
    y_tr_m = y_tr[:, mask]
    y_va_m = y_va[:, mask]

    t_grp_tr = (wt_grp_tr @ y_tr_m) if len(ws_grp_tr) > 0 else None
    t_grp_va = (wt_grp_va @ y_va_m) if len(ws_grp_va) > 0 else None
    t_lr_tr = (wt_lr_tr @ y_tr_m) if len(ws_lr_tr) > 0 else None
    t_lr_va = (wt_lr_va @ y_va_m) if len(ws_lr_va) > 0 else None

    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    best_val = float("inf")
    best_state = None
    for step in range(steps + 1):
        if step > 0:
            model.train()
            opt.zero_grad(set_to_none=True)
            pred, d2 = model.forward_prenorm(base_tr, h_tr, fn_tr)
            pred_m = pred[:, mask]
            pop_l = (pred.mean(dim=0) - t_mean_tr).square().mean()
            c_grp = (ws_grp_tr @ pred_m - t_grp_tr).square().mean() if t_grp_tr is not None else pop_l * 0.0
            c_lr = (ws_lr_tr @ pred_m - t_lr_tr).square().mean() if t_lr_tr is not None else pop_l * 0.0
            phi_reg = 1e-4 * model.phi.weight.square().mean() if model.include_lr_branch else 0.0
            loss = 5.0 * pop_l + c_grp + c_lr + lambda_res * d2.square().mean() + phi_reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        if step % 10 == 0:
            model.eval()
            with torch.no_grad():
                pv, _ = model.forward_prenorm(base_va, h_va, fn_va)
                pv_m = pv[:, mask]
                vp = float((pv.mean(dim=0) - t_mean_va).square().mean())
                vg = float((ws_grp_va @ pv_m - t_grp_va).square().mean()) if t_grp_va is not None else 0.0
                vl = float((ws_lr_va @ pv_m - t_lr_va).square().mean()) if t_lr_va is not None else 0.0
                v_obj = 5.0 * vp + vg + vl
            if v_obj < best_val - 1e-12:
                best_val = v_obj
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    return model


def branch_norm_stats(d2: torch.Tensor, d2_own: torch.Tensor, d2_lr: torch.Tensor) -> dict[str, float]:
    """Summarize total, own-cell, and LR-branch RMS magnitudes and LR variance share."""
    rms_tot = float(torch.sqrt(d2.square().mean()).item())
    rms_own = float(torch.sqrt(d2_own.square().mean()).item())
    rms_lr = float(torch.sqrt(d2_lr.square().mean()).item())
    v_own = float(d2_own.square().mean().item())
    v_lr = float(d2_lr.square().mean().item())
    return {
        "d2_rms": rms_tot,
        "d2_own_rms": rms_own,
        "d2_lr_rms": rms_lr,
        "d2_lr_energy_share": v_lr / max(v_own + v_lr, 1e-12),
    }
