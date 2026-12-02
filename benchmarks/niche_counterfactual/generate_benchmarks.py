#!/usr/bin/env python3
"""Generate Dual-Track Ground-Truth Spatial Microenvironment Perturbation Benchmarks (Key Experiment 1).

Track 1A: RealTissue-SemiSynth (PSAPP and brain_sleep1 scaffolds, 5,000 genes, two distinct physical sections S and T).
Track 1B: DeNovo-SingleCell-NB (sim_tissue_1 and sim_tissue_2, 2,000 genes, single-cell spatial Cox-hub + Negative Binomial counts).

All unpaired training/validation/test inputs are stored separately from the vaulted spot-level counterfactual test truth.
"""
from __future__ import annotations
import os

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

DRUG_ROOT = Path(os.environ.get("SPIKE_DATA_ROOT", "./data")).expanduser().resolve()
EXP_DIR = DRUG_ROOT / "experiments/key_exp1_spatial_niche_benchmark_20261130"
DATA_DIR = EXP_DIR / "prepared_data"
VAULT_DIR = EXP_DIR / "counterfactual_vault"

GAMMAS = [0.0, 0.25, 0.50, 0.75, 1.0]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_np(x: np.ndarray) -> np.ndarray:
    counts = np.expm1(np.clip(np.asarray(x, dtype=np.float64), 0.0, 20.0))
    mass = np.maximum(counts.sum(axis=1, keepdims=True), 1e-12)
    return np.log1p(counts * (10000.0 / mass)).astype(np.float32)


def nearest_k20(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    assert len(coords) > 20, f"Section has too few nodes ({len(coords)}) for k=20"
    dists, idxs = NearestNeighbors(n_neighbors=21, n_jobs=1).fit(coords).kneighbors(coords)
    nn = np.empty((len(coords), 20), dtype=np.int64)
    dd = np.empty((len(coords), 20), dtype=np.float64)
    for i, (row_idx, row_d) in enumerate(zip(idxs, dists)):
        keep = row_idx != i
        nn[i] = row_idx[keep][:20]
        dd[i] = row_d[keep][:20]
    return nn, dd


def build_lr_graph(x: np.ndarray, coords: np.ndarray, pairs: list[tuple[str, str]], lookup: dict[str, int]):
    """Exact Spike frozen 98th-percentile symmetric k=20 CellNEST LR graph construction."""
    n = len(x)
    nn, _ = nearest_k20(coords)
    adj = sparse.csr_matrix(
        (np.ones(n * 20, dtype=np.float32), (np.repeat(np.arange(n), 20), nn.ravel())),
        shape=(n, n),
    )
    adj = adj + adj.T
    rr, cc = adj.nonzero()
    av = np.asarray(adj[rr, cc]).ravel()
    threshold = np.percentile(x, 98.0, axis=1)
    bad = threshold == x.min(axis=1)
    threshold[bad] = x.max(axis=1)[bad]

    edges, attrs = [], []
    for lr_id, (lig, rec) in enumerate(pairs):
        li, ri = lookup[lig], lookup[rec]
        prod = x[rr, li] * x[cc, ri]
        keep = (x[rr, li] >= threshold[rr]) & (x[cc, ri] >= threshold[cc]) & (prod > 0)
        if keep.any():
            edges.append(np.stack([rr[keep], cc[keep]]))
            attrs.append(
                np.column_stack([av[keep], prod[keep], np.full(int(keep.sum()), lr_id, dtype=np.float32)]).astype(
                    np.float32
                )
            )
    assert edges, "No active LR edges constructed"
    ei = np.concatenate(edges, axis=1).astype(np.int64)
    ea = np.concatenate(attrs, axis=0).astype(np.float32)
    order = np.lexsort((ea[:, 2], ei[1], ei[0]))
    return ei[:, order], ea[order]


def fit_groups_and_contrasts(
    splits_source: dict[str, dict],
    splits_target: dict[str, dict],
):
    """Training-only PCA+KMeans grouping and high-vs-low neighbor tertile contrast weights (exact Spike recipe)."""
    tr_x = splits_source["train"]["x"]
    genes = splits_source["train"]["genes"]
    n_genes = len(genes)
    n_cov = min(1000, n_genes // 4)
    variance = tr_x.astype(np.float64).var(axis=0)
    cov_idx = np.lexsort((genes, -variance))[:n_cov]
    pca = PCA(n_components=20, svd_solver="randomized", random_state=42)
    emb_tr = pca.fit_transform(tr_x[:, cov_idx].astype(np.float64))
    km = KMeans(n_clusters=4, n_init=10, random_state=42).fit(emb_tr)
    outcome_mask = np.ones(n_genes, dtype=bool)
    outcome_mask[cov_idx] = False

    ann = {}
    for split_name, role_dict, role in [
        ("train", splits_source, "source"),
        ("validation", splits_source, "source"),
        ("test", splits_source, "source"),
        ("train", splits_target, "target"),
        ("validation", splits_target, "target"),
        ("test", splits_target, "target"),
    ]:
        d = role_dict[split_name]
        labels = km.predict(pca.transform(d["x"][:, cov_idx].astype(np.float64)))
        nn, _ = nearest_k20(d["coords"])
        scores = np.zeros((len(labels), 4), dtype=np.float64)
        for k in range(4):
            scores[:, k] = (labels[nn] == k).mean(axis=1)
        ann[(split_name, role)] = (labels, scores)

    weights = {"train": {"source": [], "target": [], "names": []}, "validation": {"source": [], "target": [], "names": []}}
    src_tr_labels, src_tr_scores = ann[("train", "source")]
    for focal in range(4):
        fmask = src_tr_labels == focal
        if fmask.sum() < 60:
            continue
        for nb in range(4):
            lo, hi = np.quantile(src_tr_scores[fmask, nb], [1.0 / 3.0, 2.0 / 3.0])
            if hi - lo < 1e-10:
                continue
            per = {}
            ok_train = True
            ok_val = True
            for sp, min_count in [("train", 25), ("validation", 8)]:
                for role in ("source", "target"):
                    lbl, sc = ann[(sp, role)]
                    m_lo = (lbl == focal) & (sc[:, nb] <= lo + 1e-12)
                    m_hi = (lbl == focal) & (sc[:, nb] >= hi - 1e-12)
                    if m_lo.sum() < min_count or m_hi.sum() < min_count or (m_lo & m_hi).any():
                        if sp == "train":
                            ok_train = False
                        else:
                            ok_val = False
                    per[(sp, role)] = (m_lo, m_hi)
            if not ok_train:
                continue
            name = f"group{focal}_neighbor{nb}"
            weights["train"]["names"].append(name)
            for role in ("source", "target"):
                m_lo, m_hi = per[("train", role)]
                weights["train"][role].append(
                    (m_hi.astype(np.float64) / m_hi.sum() - m_lo.astype(np.float64) / m_lo.sum()).astype(np.float32)
                )
            if ok_val:
                weights["validation"]["names"].append(name)
                for role in ("source", "target"):
                    m_lo, m_hi = per[("validation", role)]
                    weights["validation"][role].append(
                        (m_hi.astype(np.float64) / m_hi.sum() - m_lo.astype(np.float64) / m_lo.sum()).astype(np.float32)
                    )

    for sp in ("train", "validation"):
        assert weights[sp]["names"], f"No eligible {sp} neighborhood contrasts"
        weights[sp]["source"] = np.asarray(weights[sp]["source"], dtype=np.float32)
        weights[sp]["target"] = np.asarray(weights[sp]["target"], dtype=np.float32)
        weights[sp]["names"] = np.asarray(weights[sp]["names"], dtype=str)

    return outcome_mask, weights, ann


def spatial_strip_split(coords: np.ndarray) -> dict[str, np.ndarray]:
    """Contiguous spatial strip partition (70% train, 10% validation, 20% test) preserving physical spot density."""
    # Sort along primary spatial axis into 10 contiguous tiles: tiles [0,1,2,3,5,6,8] -> train, [4] -> val, [7,9] -> test
    order = np.argsort(coords[:, 0] + 1e-6 * coords[:, 1])
    tiles = np.array_split(order, 10)
    train_idx = np.sort(np.concatenate([tiles[i] for i in (0, 1, 2, 3, 5, 6, 8)]))
    val_idx = np.sort(tiles[4])
    test_idx = np.sort(np.concatenate([tiles[i] for i in (7, 9)]))
    assert len(train_idx) + len(val_idx) + len(test_idx) == len(coords)
    assert set(train_idx).isdisjoint(val_idx) and set(train_idx).isdisjoint(test_idx) and set(val_idx).isdisjoint(test_idx)
    return {"train": train_idx, "validation": val_idx, "test": test_idx}


def compute_paracrine_drive(
    x: np.ndarray,
    coords: np.ndarray,
    pairs_axis1: list[tuple[str, str]],
    pairs_axis2: list[tuple[str, str]],
    lookup: dict[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    nn, _ = nearest_k20(coords)
    threshold = np.percentile(x, 98.0, axis=1)
    bad = threshold == x.min(axis=1)
    threshold[bad] = x.max(axis=1)[bad]

    drives = []
    for axis_pairs in (pairs_axis1, pairs_axis2):
        raw = np.zeros(len(x), dtype=np.float64)
        for lig, rec in axis_pairs:
            li, ri = lookup[lig], lookup[rec]
            rec_active = (x[:, ri] >= threshold) & (x[:, ri] > 0)
            lig_nb = x[nn, li]
            thr_nb = threshold[nn]
            lig_active = (lig_nb >= thr_nb) & (lig_nb > 0)
            msg = (lig_active * lig_nb).mean(axis=1) * x[:, ri] * rec_active
            raw += msg
        raw /= max(len(axis_pairs), 1)
        pos = raw[raw > 0]
        scale = float(np.percentile(pos, 90.0)) if len(pos) > 0 else 1.0
        drives.append(np.clip(raw / max(scale, 1e-8), 0.0, 1.5))
    return drives[0], drives[1]


def load_cellnest_vocab(genes: np.ndarray) -> tuple[list[tuple[str, str]], dict[str, int]]:
    upper = pd.Series([str(g).upper() for g in genes])
    dup = set(upper[upper.duplicated(keep=False)])
    lookup = {sym: i for i, sym in enumerate(upper) if sym not in dup}
    prior = pd.read_csv(DRUG_ROOT / "configs/lib/CellNEST_database.csv")
    pairs = sorted(
        {
            (str(r.Ligand).upper(), str(r.Receptor).upper())
            for r in prior.itertuples()
            if str(r.Ligand).upper() in lookup
            and str(r.Receptor).upper() in lookup
            and str(r.Ligand).upper() != str(r.Receptor).upper()
        }
    )
    assert len(pairs) >= 20, f"Too few LR pairs ({len(pairs)})"
    return pairs, lookup


def prepare_track_1a_scaffold(ds: str, seed_offset: int, provenance: dict):
    """Prepare RealTissue-SemiSynth scaffold from real Visium dataset (PSAPP or brain_sleep1)."""
    mapping_path = DRUG_ROOT / "experiments/direction_correction_20261103/corrected_population_mapping.csv"
    provenance[str(mapping_path.relative_to(DRUG_ROOT))] = sha256_file(mapping_path)
    mapping = pd.read_csv(mapping_path)

    obs_path = DRUG_ROOT / f"DrugPerturb_S4_S5_State_data_addendum_20261001/S4/{ds}/observations.csv"
    provenance[str(obs_path.relative_to(DRUG_ROOT))] = sha256_file(obs_path)
    obs = pd.read_csv(obs_path).set_index("spot_id")

    # Reassemble full Section S (source) and full Section T (target)
    sec_data = {}
    genes_ref = None
    for role in ("source", "target"):
        xs, ids_list = [], []
        for sp in ("train", "validation", "test"):
            row = mapping[(mapping.dataset == ds) & (mapping.split == sp) & (mapping.role == role)].iloc[0]
            p = DRUG_ROOT / row.path
            assert sha256_file(p) == row.sha256
            provenance[row.path] = row.sha256
            with np.load(p, allow_pickle=False) as z:
                if genes_ref is None:
                    genes_ref = z["genes"].astype(str)
                else:
                    np.testing.assert_array_equal(genes_ref, z["genes"].astype(str))
                xs.append(z["x"].astype(np.float32))
                ids_list.append(z["ids"].astype(str))
        ids_all = np.concatenate(ids_list)
        x_all = np.concatenate(xs, axis=0)
        coords_all = obs.loc[ids_all, ["x", "y"]].to_numpy(dtype=np.float64)
        sec_data[role] = {"x": x_all, "ids": ids_all, "coords": coords_all, "genes": genes_ref}

    rng = np.random.default_rng(20261130 + seed_offset)
    pairs, lookup = load_cellnest_vocab(genes_ref)

    # Cluster Section S baseline expression into 4 anatomical/transcriptomic clusters
    x_s_raw = sec_data["source"]["x"].copy()
    coords_s = sec_data["source"]["coords"]
    var_s = x_s_raw.astype(np.float64).var(axis=0)
    cov_idx = np.lexsort((genes_ref, -var_s))[:1000]
    pca0 = PCA(n_components=20, svd_solver="randomized", random_state=42)
    km0 = KMeans(n_clusters=4, n_init=10, random_state=42).fit(pca0.fit_transform(x_s_raw[:, cov_idx]))
    lbl_s = km0.predict(pca0.transform(x_s_raw[:, cov_idx]))
    lbl_t = km0.predict(pca0.transform(sec_data["target"]["x"][:, cov_idx]))

    # Choose Receiver cluster r_star and two Sender clusters s1, s2 with highest spatial contact variation
    nn_s, _ = nearest_k20(coords_s)
    nb_frac = np.stack([(lbl_s[nn_s] == k).mean(axis=1) for k in range(4)], axis=1)
    best_score = -1.0
    r_star, s1, s2 = 0, 1, 2
    for r_cand in range(4):
        if (lbl_s == r_cand).sum() < 350 or (lbl_t == r_cand).sum() < 350:
            continue
        other = [c for c in range(4) if c != r_cand and (lbl_s == c).sum() >= 200 and (lbl_t == c).sum() >= 200]
        if len(other) < 2:
            continue
        iqrs = [(float(np.quantile(nb_frac[lbl_s == r_cand, c], 0.85) - np.quantile(nb_frac[lbl_s == r_cand, c], 0.15)), c) for c in other]
        iqrs.sort(reverse=True)
        sc = iqrs[0][0] + iqrs[1][0]
        if sc > best_score:
            best_score = sc
            r_star, s1, s2 = r_cand, iqrs[0][1], iqrs[1][1]

    # Build genuinely unpaired pre-perturbation scaffold X_T0 on Section T's real spatial cluster layout
    x_t0 = np.empty_like(sec_data["target"]["x"])
    for k in range(4):
        pool_idx = np.flatnonzero(lbl_s == k)
        tgt_idx = np.flatnonzero(lbl_t == k)
        sampled = rng.choice(pool_idx, size=len(tgt_idx), replace=True)
        base_profiles = x_s_raw[sampled].copy()
        nz = base_profiles > 0
        jitter = rng.normal(0.0, 0.04, size=base_profiles.shape).astype(np.float32) * nz
        x_t0[tgt_idx] = np.maximum(base_profiles + jitter, 0.0)
    x_s0 = x_s_raw.copy()

    # Select 4 causal LR pairs for Axis 1 (s1 -> r_star) and 4 disjoint LR pairs for Axis 2 (s2 -> r_star)
    used_lr_genes = set()
    axis1_pairs, axis2_pairs = [], []
    # Rank candidate pairs by natural expression in sender & receiver
    scored_p1 = sorted(
        pairs,
        key=lambda p: float(x_s0[lbl_s == s1, lookup[p[0]]].mean() + x_s0[lbl_s == r_star, lookup[p[1]]].mean()),
        reverse=True,
    )
    for lig, rec in scored_p1:
        if lig not in used_lr_genes and rec not in used_lr_genes:
            axis1_pairs.append((lig, rec))
            used_lr_genes.update([lig, rec])
        if len(axis1_pairs) == 4:
            break

    scored_p2 = sorted(
        pairs,
        key=lambda p: float(x_s0[lbl_s == s2, lookup[p[0]]].mean() + x_s0[lbl_s == r_star, lookup[p[1]]].mean()),
        reverse=True,
    )
    for lig, rec in scored_p2:
        if lig not in used_lr_genes and rec not in used_lr_genes:
            axis2_pairs.append((lig, rec))
            used_lr_genes.update([lig, rec])
        if len(axis2_pairs) == 4:
            break

    assert len(axis1_pairs) == 4 and len(axis2_pairs) == 4

    # Ensure causal ligands in s1/s2 and cognate receptors in ALL r_star cells exceed the 98th cell percentile
    for mat, lbl in [(x_s0, lbl_s), (x_t0, lbl_t)]:
        q99 = np.percentile(mat, 99.0, axis=1) + 0.35
        for lig, rec in axis1_pairs:
            li, ri = lookup[lig], lookup[rec]
            mat[lbl == s1, li] = np.maximum(mat[lbl == s1, li], q99[lbl == s1])
            mat[lbl != s1, li] *= 0.15
            mat[lbl == r_star, ri] = np.maximum(mat[lbl == r_star, ri], q99[lbl == r_star])
        for lig, rec in axis2_pairs:
            li, ri = lookup[lig], lookup[rec]
            mat[lbl == s2, li] = np.maximum(mat[lbl == s2, li], q99[lbl == s2])
            mat[lbl != s2, li] *= 0.15
            mat[lbl == r_star, ri] = np.maximum(mat[lbl == r_star, ri], q99[lbl == r_star])

    # Choose 100 Axis-1 target genes, 100 Axis-2 target genes, and 200 Global shift genes outside cov_idx and LR genes
    all_lr_idx = {lookup[g] for p in pairs for g in p}
    forbidden = set(cov_idx.tolist()) | all_lr_idx
    mean_expr = x_s0.mean(axis=0)
    # Pick moderately expressed genes (0.3 <= mean <= 2.2) so both up- and down-regulation are clean and dynamic
    candidates = [i for i in range(len(genes_ref)) if i not in forbidden and 0.25 <= mean_expr[i] <= 2.2]
    assert len(candidates) >= 450, f"Too few candidate response genes ({len(candidates)})"
    chosen = rng.choice(np.array(candidates, dtype=int), size=400, replace=False)
    g_resp1 = np.sort(chosen[:100])
    g_resp2 = np.sort(chosen[100:200])
    g_global = np.sort(chosen[200:400])

    # Remove any pre-perturbation spatial correlation on g_resp1 & g_resp2 within Receiver cluster r_star
    resp_all = np.concatenate([g_resp1, g_resp2])
    for mat, lbl in [(x_s0, lbl_s), (x_t0, lbl_t)]:
        r_idx = np.flatnonzero(lbl == r_star)
        perm = rng.permutation(len(r_idx))
        mat[np.ix_(r_idx, resp_all)] = mat[np.ix_(r_idx[perm], resp_all)]

    x_s0 = canonical_np(x_s0)
    x_t0 = canonical_np(x_t0)

    # Effect-size vectors (signed: 70% upregulated, 30% downregulated)
    signs1 = rng.choice([1.0, -0.7], size=len(g_resp1), p=[0.75, 0.25])
    beta1 = signs1 * rng.uniform(1.25, 1.85, size=len(g_resp1))
    signs2 = rng.choice([1.0, -0.7], size=len(g_resp2), p=[0.75, 0.25])
    beta2 = signs2 * rng.uniform(1.25, 1.85, size=len(g_resp2))
    signs_g = rng.choice([1.0, -0.8], size=len(g_global), p=[0.6, 0.4])
    alpha_glob = signs_g * rng.uniform(0.65, 1.05, size=len(g_global))

    splits_s_idx = spatial_strip_split(coords_s)
    splits_t_idx = spatial_strip_split(sec_data["target"]["coords"])

    return {
        "track": "track_1a_realtissue",
        "scaffold": f"1A_{ds}",
        "genes": genes_ref,
        "pairs": pairs,
        "lookup": lookup,
        "axis1_pairs": axis1_pairs,
        "axis2_pairs": axis2_pairs,
        "r_star": int(r_star),
        "s1": int(s1),
        "s2": int(s2),
        "g_resp1": g_resp1,
        "g_resp2": g_resp2,
        "g_global": g_global,
        "beta1": beta1,
        "beta2": beta2,
        "alpha_glob": alpha_glob,
        "source": {"x0": x_s0, "coords": coords_s, "ids": sec_data["source"]["ids"], "lbl": lbl_s, "splits": splits_s_idx},
        "target": {
            "x0": x_t0,
            "coords": sec_data["target"]["coords"],
            "ids": sec_data["target"]["ids"],
            "lbl": lbl_t,
            "splits": splits_t_idx,
        },
    }


def prepare_track_1b_scaffold(sim_name: str, seed_offset: int, master_genes: np.ndarray):
    """Prepare DeNovo-SingleCell-NB scaffold with spatial sender hubs and Negative Binomial single-cell UMI counts."""
    rng = np.random.default_rng(20261200 + seed_offset)
    # Pick 2,000 real mouse gene symbols preserving dense CellNEST LR coverage
    prior = pd.read_csv(DRUG_ROOT / "configs/lib/CellNEST_database.csv")
    lr_syms = set(prior.Ligand.astype(str).str.upper()) | set(prior.Receptor.astype(str).str.upper())
    in_lr = [g for g in master_genes if str(g).upper() in lr_syms]
    non_lr = [g for g in master_genes if str(g).upper() not in lr_syms]
    chosen_genes = np.array(sorted(in_lr[:450] + list(rng.choice(non_lr, size=2000 - len(in_lr[:450]), replace=False))), dtype=str)
    assert len(chosen_genes) == 2000
    pairs, lookup = load_cellnest_vocab(chosen_genes)

    axis1_pairs, axis2_pairs = [], []
    used = set()
    for lig, rec in pairs:
        if lig not in used and rec not in used:
            if len(axis1_pairs) < 4:
                axis1_pairs.append((lig, rec))
                used.update([lig, rec])
            elif len(axis2_pairs) < 4:
                axis2_pairs.append((lig, rec))
                used.update([lig, rec])
            else:
                break

    all_lr_idx = {lookup[g] for p in pairs for g in p}
    # 400 cell-type marker genes (100 per cell type) so PCA+KMeans cleanly identifies the 4 cell types
    free_idx = [i for i in range(2000) if i not in all_lr_idx]
    marker_idx = free_idx[:400]
    remaining = free_idx[400:]
    g_resp1 = np.array(remaining[:80], dtype=int)
    g_resp2 = np.array(remaining[80:160], dtype=int)
    g_global = np.array(remaining[160:320], dtype=int)

    # Baseline gene rates across 4 cell types: 0=Sender1, 1=Receiver(r_star), 2=Sender2, 3=Bystander
    base_rates = rng.gamma(shape=1.6, scale=0.8, size=(4, 2000))
    for ct in range(4):
        m_slice = marker_idx[ct * 100 : (ct + 1) * 100]
        base_rates[ct, m_slice] *= 8.5
    # Causal ligands highly expressed in Sender1 (ct=0) and Sender2 (ct=2); cognate receptors in Receiver (ct=1)
    for lig, rec in axis1_pairs:
        base_rates[:, lookup[lig]] = 0.15
        base_rates[0, lookup[lig]] = 22.0
        base_rates[1, lookup[rec]] = 18.0
    for lig, rec in axis2_pairs:
        base_rates[:, lookup[lig]] = 0.15
        base_rates[2, lookup[lig]] = 22.0
        base_rates[1, lookup[rec]] = 18.0

    # Ensure response modules have moderate baseline expression in Receiver cells
    base_rates[1, g_resp1] = rng.uniform(1.2, 2.5, size=len(g_resp1))
    base_rates[1, g_resp2] = rng.uniform(1.2, 2.5, size=len(g_resp2))
    base_rates[:, g_global] = rng.uniform(1.0, 2.2, size=(4, len(g_global)))
    dispersions = rng.lognormal(mean=np.log(3.5), sigma=0.3, size=2000)

    signs1 = rng.choice([1.0, -0.65], size=len(g_resp1), p=[0.75, 0.25])
    beta1 = signs1 * rng.uniform(1.35, 1.95, size=len(g_resp1))
    signs2 = rng.choice([1.0, -0.65], size=len(g_resp2), p=[0.75, 0.25])
    beta2 = signs2 * rng.uniform(1.35, 1.95, size=len(g_resp2))
    signs_g = rng.choice([1.0, -0.75], size=len(g_global), p=[0.6, 0.4])
    alpha_glob = signs_g * rng.uniform(0.7, 1.1, size=len(g_global))

    def sample_section(n_cells: int, sec_prefix: str, sec_rng: np.random.Generator):
        coords = sec_rng.uniform(0.0, 1000.0, size=(n_cells, 2))
        # Place 5 Sender-1 hubs and 5 Sender-2 hubs across tissue
        hubs1 = sec_rng.uniform(120.0, 880.0, size=(5, 2))
        hubs2 = sec_rng.uniform(120.0, 880.0, size=(5, 2))
        d1 = np.min(np.linalg.norm(coords[:, None, :] - hubs1[None, :, :], axis=2), axis=1)
        d2 = np.min(np.linalg.norm(coords[:, None, :] - hubs2[None, :, :], axis=2), axis=1)

        lbl = np.zeros(n_cells, dtype=int)
        for i in range(n_cells):
            w0 = 3.8 * np.exp(-((d1[i] / 85.0) ** 2)) + 0.08
            w2 = 3.8 * np.exp(-((d2[i] / 85.0) ** 2)) + 0.08
            w1 = 1.65  # Plastic Receivers distributed across hubs AND non-hub parenchyma!
            w3 = 0.85  # Bystander stromal/vascular cells
            probs = np.array([w0, w1, w2, w3], dtype=np.float64)
            probs /= probs.sum()
            lbl[i] = sec_rng.choice(4, p=probs)

        lib_size = sec_rng.lognormal(mean=np.log(5500.0), sigma=0.28, size=n_cells)
        rates = base_rates[lbl]
        rel = rates / rates.sum(axis=1, keepdims=True)
        mu = lib_size[:, None] * rel
        # Sample NB counts via Gamma-Poisson mixture
        gamma_rate = sec_rng.gamma(shape=dispersions[None, :], scale=mu / dispersions[None, :])
        counts = sec_rng.poisson(gamma_rate).astype(np.float64)
        mass = np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
        x0 = np.log1p(counts * (10000.0 / mass)).astype(np.float32)
        ids = np.array([f"{sec_prefix}_cell_{i:04d}" for i in range(n_cells)], dtype=str)
        return {"x0": x0, "coords": coords, "ids": ids, "lbl": lbl, "splits": spatial_strip_split(coords)}

    sec_s = sample_section(2400, f"{sim_name}_src", np.random.default_rng(20261210 + seed_offset * 10))
    sec_t = sample_section(2400, f"{sim_name}_tgt", np.random.default_rng(20261215 + seed_offset * 10))

    return {
        "track": "track_1b_singlecell_nb",
        "scaffold": f"1B_{sim_name}",
        "genes": chosen_genes,
        "pairs": pairs,
        "lookup": lookup,
        "axis1_pairs": axis1_pairs,
        "axis2_pairs": axis2_pairs,
        "r_star": 1,
        "s1": 0,
        "s2": 2,
        "g_resp1": g_resp1,
        "g_resp2": g_resp2,
        "g_global": g_global,
        "beta1": beta1,
        "beta2": beta2,
        "alpha_glob": alpha_glob,
        "source": sec_s,
        "target": sec_t,
    }


def apply_perturbation_and_save(scaf: dict, gamma: float) -> dict:
    """Apply controlled perturbation T_gamma independently to each split of S (vaulted truth) and T (observed unpaired target)."""
    tag = f"{scaf['scaffold']}__gamma_{int(round(gamma * 100)):03d}"
    out_folder = DATA_DIR / tag
    vault_folder = VAULT_DIR / tag
    out_folder.mkdir(parents=True, exist_ok=True)
    vault_folder.mkdir(parents=True, exist_ok=True)

    genes = scaf["genes"]
    pairs = scaf["pairs"]
    lookup = scaf["lookup"]

    splits_source, splits_target = {}, {}
    cf_splits = {}

    for role, sec in [("source", scaf["source"]), ("target", scaf["target"])]:
        for sp_name, idx in sec["splits"].items():
            x0 = sec["x0"][idx].copy()
            coords = sec["coords"][idx].copy()
            ids = sec["ids"][idx].copy()
            lbl = sec["lbl"][idx].copy()

            u1, u2 = compute_paracrine_drive(x0, coords, scaf["axis1_pairs"], scaf["axis2_pairs"], lookup)
            # Only Receiver cells (r_star) execute the receptor-to-TF target modules
            is_rec = (lbl == scaf["r_star"]).astype(np.float64)
            u1_eff = u1 * is_rec
            u2_eff = u2 * is_rec

            log_perturbed = x0.astype(np.float64).copy()
            if gamma < 1.0:
                log_perturbed[:, scaf["g_global"]] = np.clip(
                    log_perturbed[:, scaf["g_global"]] + (1.0 - gamma) * scaf["alpha_glob"][None, :],
                    0.0,
                    20.0,
                )
            if gamma > 0.0:
                log_perturbed[:, scaf["g_resp1"]] = np.clip(
                    log_perturbed[:, scaf["g_resp1"]] + gamma * u1_eff[:, None] * scaf["beta1"][None, :],
                    0.0,
                    20.0,
                )
                log_perturbed[:, scaf["g_resp2"]] = np.clip(
                    log_perturbed[:, scaf["g_resp2"]] + gamma * u2_eff[:, None] * scaf["beta2"][None, :],
                    0.0,
                    20.0,
                )
            y_true = canonical_np(log_perturbed)

            if role == "source":
                ei, ea = build_lr_graph(x0, coords, pairs, lookup)
                splits_source[sp_name] = {
                    "x": x0,
                    "coords": coords,
                    "ids": ids,
                    "genes": genes,
                    "edge_index": ei,
                    "edge_attr": ea,
                }
                if sp_name == "test":
                    cf_splits["test"] = {
                        "y_counterfactual": y_true,
                        "x_source": x0,
                        "ids": ids,
                        "genes": genes,
                        "true_cluster": lbl,
                        "is_receiver": lbl == scaf["r_star"],
                        "u1_drive": u1_eff.astype(np.float32),
                        "u2_drive": u2_eff.astype(np.float32),
                        "total_niche_drive": (u1_eff + u2_eff).astype(np.float32),
                    }
            else:
                # Unpaired observed target section only exposes perturbed expression y_true
                splits_target[sp_name] = {
                    "x": y_true,
                    "coords": coords,
                    "ids": ids,
                    "genes": genes,
                }

    outcome_mask, weights, _ = fit_groups_and_contrasts(splits_source, splits_target)

    # Save unpaired inputs
    for sp_name in ("train", "validation", "test"):
        s = splits_source[sp_name]
        np.savez_compressed(
            out_folder / f"{sp_name}.source.npz",
            x=s["x"],
            coords=s["coords"],
            ids=s["ids"],
            genes=s["genes"],
            edge_index=s["edge_index"],
            edge_attr=s["edge_attr"],
        )
        t = splits_target[sp_name]
        np.savez_compressed(
            out_folder / f"{sp_name}.target.npz",
            x=t["x"],
            coords=t["coords"],
            ids=t["ids"],
            genes=t["genes"],
        )

    np.savez_compressed(
        out_folder / "contrasts_and_masks.npz",
        outcome_mask=outcome_mask,
        ws_train=weights["train"]["source"],
        wt_train=weights["train"]["target"],
        train_names=weights["train"]["names"],
        ws_val=weights["validation"]["source"],
        wt_val=weights["validation"]["target"],
        val_names=weights["validation"]["names"],
        n_lr=np.int64(len(pairs)),
    )

    pd.DataFrame(pairs, columns=["ligand", "receptor"]).assign(lr_id=np.arange(len(pairs))).to_csv(
        out_folder / "lr_vocabulary.csv", index=False
    )

    # Save vaulted counterfactual ground truth strictly in counterfactual_vault/
    cf = cf_splits["test"]
    vault_file = vault_folder / "test_counterfactual_truth.npz"
    np.savez_compressed(
        vault_file,
        **cf,
        g_resp1=scaf["g_resp1"],
        g_resp2=scaf["g_resp2"],
        g_global=scaf["g_global"],
        causal_lr_ids=np.array([pairs.index(p) for p in (scaf["axis1_pairs"] + scaf["axis2_pairs"])], dtype=np.int64),
    )

    meta = {
        "tag": tag,
        "track": scaf["track"],
        "scaffold": scaf["scaffold"],
        "gamma": gamma,
        "n_genes": int(len(genes)),
        "n_lr_pairs": int(len(pairs)),
        "axis1_pairs": scaf["axis1_pairs"],
        "axis2_pairs": scaf["axis2_pairs"],
        "n_train_contrasts": int(len(weights["train"]["names"])),
        "n_val_contrasts": int(len(weights["validation"]["names"])),
        "n_test_source": int(len(splits_source["test"]["x"])),
        "n_test_receivers": int(cf["is_receiver"].sum()),
        "n_test_engaged_receivers": int(((cf["total_niche_drive"] > 0.15) & cf["is_receiver"]).sum()),
        "n_test_isolated_receivers": int(((cf["total_niche_drive"] <= 1e-6) & cf["is_receiver"]).sum()),
        "vault_sha256": sha256_file(vault_file),
    }
    (out_folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    VAULT_DIR.mkdir(parents=True, exist_ok=True)
    provenance = {}
    scaf_psapp = prepare_track_1a_scaffold("PSAPP", seed_offset=1, provenance=provenance)
    scaf_rhy1 = prepare_track_1a_scaffold("brain_sleep1", seed_offset=2, provenance=provenance)
    scaf_sim1 = prepare_track_1b_scaffold("sim_tissue_1", seed_offset=1, master_genes=scaf_psapp["genes"])
    scaf_sim2 = prepare_track_1b_scaffold("sim_tissue_2", seed_offset=2, master_genes=scaf_psapp["genes"])

    manifest_rows = []
    for scaf in (scaf_psapp, scaf_rhy1, scaf_sim1, scaf_sim2):
        for gamma in GAMMAS:
            meta = apply_perturbation_and_save(scaf, gamma)
            manifest_rows.append(meta)
            print(
                f"Prepared {meta['tag']}: genes={meta['n_genes']}, LR={meta['n_lr_pairs']}, "
                f"contrasts={meta['n_train_contrasts']}, engaged_rec={meta['n_test_engaged_receivers']}, "
                f"isolated_rec={meta['n_test_isolated_receivers']}",
                flush=True,
            )

    (EXP_DIR / "benchmark_manifest.json").write_text(
        json.dumps({"provenance_sha256": provenance, "benchmarks": manifest_rows}, indent=2) + "\n"
    )
    print(f"Generated {len(manifest_rows)} benchmark datasets -> {DATA_DIR}", flush=True)


if __name__ == "__main__":
    main()
