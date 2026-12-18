"""Run a CPU smoke test on generated inputs, without reading or saving study results."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from perturb.models.spike_lrb import (
    build_symmetrized_knn,
    build_threshold_positive_lr_flux,
    canonicalize_np,
    compute_intracellular_tf_support,
    fit_stage1,
    fit_stage2,
)


def verify_edge_case_guards() -> dict:
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.0], [2.0, 1.0]])
    adj = build_symmetrized_knn(coords, k=3)
    # Cell 0 is all-zero; Cell 1 has a single non-zero non-LR gene
    x_edge = np.zeros((6, 20), dtype=np.float32)
    x_edge[1, 5] = 3.0
    flux, edges = build_threshold_positive_lr_flux(x_edge, adj, [(0, 1), (2, 3)], quantile=0.92)
    assert float(np.abs(flux).max()) == 0.0 and len(edges) == 0

    # Pathway graph: gene 3 is completely undetected (all-zero across all 6 cells)
    x_pw = np.zeros((6, 5), dtype=np.float32)
    for ci in range(6):
        x_pw[ci, [0, 1, 2, 4]] = [1.0 + 0.1 * ci, 2.0, 0.5 + 0.2 * ci, 3.0]
    pw_adj = np.zeros((5, 5), dtype=np.float64)
    pw_adj[0, 3] = 1.0  # receptor 0 -> undetected intermediate 3
    pw_adj[3, 4] = 1.0  # undetected intermediate 3 -> TF 4
    pw_adj[1, 2] = 1.0  # receptor 1 -> detected intermediate 2
    pw_adj[2, 4] = 1.0  # detected intermediate 2 -> TF 4
    support = compute_intracellular_tf_support(x_pw, pw_adj, receptor_indices=[0, 1], tf_indices=[4], min_detected_cells=5)
    assert float(support[:, 0, 0].max()) == 0.0, "Undetected pathway node leaked nonzero support!"
    assert float(support[:, 1, 0].min()) > 0.0, "Detected pathway failed to propagate!"
    return {"zero_cell_spurious_edges": 0, "undetected_gene_max_support": 0.0}


def run_synthetic_paracrine_panel() -> dict:
    n_genes = 64
    lr_pairs = [(0, 4), (1, 5), (2, 6), (3, 7)]  # Axis 1: pairs 0,1 -> mod_a; Axis 2: pairs 2,3 -> mod_b
    mod_a = np.arange(10, 25)
    mod_b = np.arange(25, 40)

    def make_section(n_cells: int, treated: bool, seed_off: int):
        r = np.random.default_rng(seed_off)
        coords = r.uniform(0.0, 100.0, size=(n_cells, 2))
        raw = r.gamma(shape=1.2, scale=1.2, size=(n_cells, n_genes))
        # Disjoint paracrine cell types: Sender A (left niches), Sender B (right niches), Receiver (ubiquitous, zero own ligand)
        u = r.uniform(size=n_cells)
        recv = u < 0.55
        send_a = (~recv) & (coords[:, 0] < 45.0)
        send_b = (~recv) & (coords[:, 0] > 55.0)
        raw[:, 0:4] = 0.0
        raw[:, 4:8] = 0.0
        for g_l in (0, 1):
            raw[:, g_l] = np.where(send_a, r.uniform(45.0, 70.0, size=n_cells), 0.0)
        for g_l in (2, 3):
            raw[:, g_l] = np.where(send_b, r.uniform(45.0, 70.0, size=n_cells), 0.0)
        for g_r in (4, 5, 6, 7):
            raw[:, g_r] = np.where(recv, r.uniform(40.0, 65.0, size=n_cells), 0.0)
        x_base = canonicalize_np(np.log1p(raw))
        adj = build_symmetrized_knn(coords, k=16)
        flux, edges = build_threshold_positive_lr_flux(x_base, adj, lr_pairs, quantile=0.85)
        if not treated:
            return x_base, coords, flux, edges, recv, x_base
        logit = x_base.astype(np.float64).copy()
        logit[:, 8:] += 0.12
        eng_a = np.tanh((flux[:, 0] + flux[:, 1]) * 1.8)
        eng_b = np.tanh((flux[:, 2] + flux[:, 3]) * 1.8)
        logit[:, mod_a] += 1.50 * eng_a[:, None]
        logit[:, mod_b] += 1.50 * eng_b[:, None]
        y_true = canonicalize_np(logit)
        return x_base, coords, flux, edges, recv, y_true

    x_tr, _, F_tr, e_tr, recv_tr, _ = make_section(320, False, 11)
    _, _, F_trt, _, recv_trt, y_tr = make_section(320, True, 12)
    x_va, _, F_va, e_va, recv_va, _ = make_section(160, False, 21)
    _, _, F_vat, _, recv_vat, y_va = make_section(160, True, 22)
    x_te, _, F_te, e_te, recv_te, _ = make_section(260, False, 31)
    _, _, F_tet, _, recv_tet, y_te_obs = make_section(260, True, 32)
    _, _, _, _, _, y_te_truth = make_section(260, True, 31)

    def lr_contrast_weights(F_mat: np.ndarray, recv_mask: np.ndarray) -> np.ndarray:
        rows = []
        for ch in range(F_mat.shape[1]):
            pos = recv_mask & (F_mat[:, ch] > 0)
            cut = float(np.median(F_mat[pos, ch])) if pos.sum() >= 12 else 0.0
            hi = recv_mask & (F_mat[:, ch] >= max(cut, 1e-6))
            lo = recv_mask & (F_mat[:, ch] <= 1e-8)
            assert hi.sum() >= 8 and lo.sum() >= 8, (ch, int(hi.sum()), int(lo.sum()))
            rows.append((hi / hi.sum() - lo / lo.sum()).astype(np.float32))
        return np.stack(rows, axis=0)

    ws_tr, wt_tr = torch.from_numpy(lr_contrast_weights(F_tr, recv_tr)), torch.from_numpy(lr_contrast_weights(F_trt, recv_trt))
    ws_va, wt_va = torch.from_numpy(lr_contrast_weights(F_va, recv_va)), torch.from_numpy(lr_contrast_weights(F_vat, recv_vat))
    ws_te, wt_te = lr_contrast_weights(F_te, recv_te), lr_contrast_weights(F_tet, recv_tet)
    empty = torch.zeros((0, len(x_tr)), dtype=torch.float32)
    empty_t = torch.zeros((0, len(y_tr)), dtype=torch.float32)
    empty_va = torch.zeros((0, len(x_va)), dtype=torch.float32)
    empty_vat = torch.zeros((0, len(y_va)), dtype=torch.float32)
    mask = torch.ones(n_genes, dtype=torch.bool)

    x_tr_t, y_tr_t = torch.from_numpy(x_tr), torch.from_numpy(y_tr)
    x_va_t, y_va_t = torch.from_numpy(x_va), torch.from_numpy(y_va)
    x_te_t = torch.from_numpy(x_te)

    s1 = fit_stage1(x_tr_t, y_tr_t, x_va_t, y_va_t, seed=42)
    s2_spike = fit_stage2(s1, x_tr_t, y_tr_t, x_va_t, y_va_t, torch.from_numpy(F_tr), torch.from_numpy(F_va), mask, empty, empty_t, empty_va, empty_vat, ws_tr, wt_tr, ws_va, wt_va, seed=42, include_lr_branch=True)
    s2_nograph = fit_stage2(s1, x_tr_t, y_tr_t, x_va_t, y_va_t, None, None, mask, empty, empty_t, empty_va, empty_vat, ws_tr, wt_tr, ws_va, wt_va, seed=42, include_lr_branch=False)

    # LR-shuffled control: randomly permute channel identities across threshold-positive edges
    def shuffle_edge_flux(n_cells_sec: int, edge_list: list[tuple[int, int, int, float]], n_ch: int, seed_shuf: int) -> np.ndarray:
        r_sh = np.random.default_rng(seed_shuf)
        chs = r_sh.permutation([e[2] for e in edge_list])
        out_f = np.zeros((n_cells_sec, n_ch), dtype=np.float32)
        for (_, ir, _, wv), c_new in zip(edge_list, chs):
            out_f[ir, int(c_new)] += float(wv)
        return out_f

    F_tr_shuf = shuffle_edge_flux(len(x_tr), e_tr, len(lr_pairs), 901)
    F_va_shuf = shuffle_edge_flux(len(x_va), e_va, len(lr_pairs), 902)
    F_te_shuf = shuffle_edge_flux(len(x_te), e_te, len(lr_pairs), 903)
    s2_shuf = fit_stage2(s1, x_tr_t, y_tr_t, x_va_t, y_va_t, torch.from_numpy(F_tr_shuf), torch.from_numpy(F_va_shuf), mask, empty, empty_t, empty_va, empty_vat, ws_tr, wt_tr, ws_va, wt_va, seed=42, include_lr_branch=True)

    with torch.no_grad():
        p_nonsp_t, _ = s1(x_te_t)
        h_te, base_te = s1.encode_and_logit(x_te_t)
        p_spike_t, d2_sp, d2_own, d2_lr = s2_spike.forward_decomposed(base_te, h_te, s2_spike.normalize_flux(torch.from_numpy(F_te)))
        p_ng_t, d2_ng, _, d2_ng_lr = s2_nograph.forward_decomposed(base_te, h_te, None)
        p_sh_t, _ = s2_shuf(base_te, h_te, torch.from_numpy(F_te_shuf))

    assert float(d2_sp.mean(dim=0).abs().max().item()) < 1e-6, "Stage 2 residual violated zero-centering!"
    assert float(d2_ng_lr.abs().max().item()) == 0.0, "No-graph leaked nonzero LR residual!"

    preds = {
        "Spike": p_spike_t.numpy(),
        "LR-shuffled": p_sh_t.numpy(),
        "No-graph": p_ng_t.numpy(),
        "Non-spatial": p_nonsp_t.numpy(),
        "Mean-shift": canonicalize_np(x_te + (y_tr.mean(0) - x_tr.mean(0))),
    }
    obs_con = wt_te @ y_te_obs
    true_diff = ((y_te_truth[:, mod_a].mean(1) - x_te[:, mod_a].mean(1)) - (y_te_truth[:, mod_b].mean(1) - x_te[:, mod_b].mean(1)))[recv_te]

    summary = {}
    for name, mat in preds.items():
        c_rmse = float(np.sqrt(np.mean((ws_te @ mat - obs_con) ** 2)))
        pred_diff = ((mat[:, mod_a].mean(1) - x_te[:, mod_a].mean(1)) - (mat[:, mod_b].mean(1) - x_te[:, mod_b].mean(1)))[recv_te]
        if np.std(pred_diff) > 1e-5 and np.std(true_diff) > 1e-5:
            spec_r = float(np.corrcoef(pred_diff, true_diff)[0, 1])
        else:
            spec_r = 0.0
        summary[name] = {"contrast_rmse": round(c_rmse, 4), "dual_axis_specificity_r": round(spec_r, 4)}

    assert summary["Spike"]["contrast_rmse"] < summary["No-graph"]["contrast_rmse"], summary
    assert summary["Spike"]["contrast_rmse"] < summary["Non-spatial"]["contrast_rmse"], summary
    assert summary["Spike"]["dual_axis_specificity_r"] > 0.70, summary
    assert summary["Spike"]["dual_axis_specificity_r"] > summary["LR-shuffled"]["dual_axis_specificity_r"] + 0.35, summary
    assert abs(summary["No-graph"]["dual_axis_specificity_r"]) < 0.25, summary
    return summary


if __name__ == "__main__":
    torch.set_num_threads(1)
    verify_edge_case_guards()
    print(json.dumps(run_synthetic_paracrine_panel(), indent=2))
