#!/usr/bin/env python3
"""Stage Single-Cell Spatial Datasets (Allen Cell 2023 Mouse Brain MERFISH LPS + GSE291246 Human BCC 10x Xenium PD-1)
from /Volumes/WD into compact per-fold inputs inside DrugPerturb workspace.

All temporary extraction happens strictly on /Volumes/WD so local SSD space stays untouched.
"""
from __future__ import annotations

import hashlib
import json
import os
import tarfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
import zarr

DRUG_ROOT = Path(os.environ.get("SPIKE_DATA_ROOT", "./data")).expanduser().resolve()
EXP_DIR = DRUG_ROOT / "experiments/key_exp2b_singlecell_spatial_20261130"
IN_DIR = EXP_DIR / "inputs"

WD_ROOT = Path("/Volumes/WD/DrugPerturb_KeyExp_20261130")
MERFISH_CTRL_H5AD = WD_ROOT / "MERFISH_MouseBrain_LPS/BrainAgingSpatialAtlas_MERFISH_Control.h5ad"
MERFISH_H5AD = WD_ROOT / "MERFISH_MouseBrain_LPS/BrainAgingSpatialAtlas_MERFISH_LPS.h5ad"
XENIUM_RAW_DIR = WD_ROOT / "GSE291246_Human_BCC_Xenium/raw"
XENIUM_EXT_DIR = WD_ROOT / "GSE291246_Human_BCC_Xenium/extracted"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def to_log1p_cpm10k(mat) -> np.ndarray:
    if sparse.issparse(mat):
        arr = mat.toarray().astype(np.float64)
    else:
        arr = np.asarray(mat, dtype=np.float64)
    arr = np.maximum(arr, 0.0)
    # Detect whether matrix is already log-transformed (max <= 20 and non-integer values)
    frac_nonint = np.mean(np.abs(arr[arr > 0] - np.round(arr[arr > 0])) > 1e-4) if (arr > 0).any() else 0.0
    if arr.max() <= 22.0 and frac_nonint > 0.25:
        counts = np.expm1(np.clip(arr, 0.0, 20.0))
    else:
        counts = arr
    mass = counts.sum(axis=1, keepdims=True)
    valid = (mass.ravel() > 0)
    out = np.zeros_like(counts, dtype=np.float32)
    out[valid] = np.log1p(counts[valid] * (10000.0 / mass[valid])).astype(np.float32)
    return out, valid


def nearest_k20(coords: np.ndarray) -> np.ndarray:
    assert len(coords) > 20, f"Too few single cells ({len(coords)}) for k=20"
    _, idxs = NearestNeighbors(n_neighbors=21, n_jobs=1).fit(coords).kneighbors(coords)
    nn = np.empty((len(coords), 20), dtype=np.int64)
    for i, r in enumerate(idxs):
        nn[i] = r[r != i][:20]
    return nn


def build_sc_lr_graph(x: np.ndarray, coords: np.ndarray, sections: np.ndarray, symbols: np.ndarray):
    upper = pd.Series([str(s).upper() for s in symbols])
    ambiguous = set(upper[upper.duplicated(keep=False)])
    lookup = {sym: i for i, sym in enumerate(upper) if sym not in ambiguous}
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
    assert pairs, f"No CellNEST LR pairs matched among {len(symbols)} panel genes"

    # Use 98th percentile by default; for compact targeted panels (<800 genes), check if 95th is needed for >=1 edge/cell
    pct_used = 98.0 if x.shape[1] >= 800 else 92.0
    edges, attrs = [], []
    for sec_id in sorted(set(sections)):
        ix = np.flatnonzero(sections == sec_id)
        xs = x[ix]
        nn = nearest_k20(coords[ix])
        adj = sparse.csr_matrix(
            (np.ones(len(ix) * 20, dtype=np.float32), (np.repeat(np.arange(len(ix)), 20), nn.ravel())),
            shape=(len(ix), len(ix)),
        )
        adj = adj + adj.T
        rr, cc = adj.nonzero()
        av = np.asarray(adj[rr, cc]).ravel()
        thr = np.percentile(xs, pct_used, axis=1)
        bad = thr == xs.min(axis=1)
        thr[bad] = xs.max(axis=1)[bad]
        for lr_id, (lig, rec) in enumerate(pairs):
            li, ri = lookup[lig], lookup[rec]
            prod = xs[rr, li] * xs[cc, ri]
            keep = (xs[rr, li] >= thr[rr]) & (xs[cc, ri] >= thr[cc]) & (prod > 0)
            if keep.any():
                edges.append(np.stack([ix[rr[keep]], ix[cc[keep]]]))
                attrs.append(np.column_stack([av[keep], prod[keep], np.full(int(keep.sum()), lr_id, dtype=np.float32)]).astype(np.float32))
    assert edges, "No active single-cell LR edges built"
    ei = np.concatenate(edges, axis=1).astype(np.int64)
    ea = np.concatenate(attrs, axis=0).astype(np.float32)
    order = np.lexsort((ea[:, 2], ei[1], ei[0]))
    return ei[:, order], ea[order], pairs, pct_used


def fit_sc_contrasts(pop: dict):
    tr_s = pop[("train", "source")]
    n_genes = tr_s["x"].shape[1]
    n_cov = min(1000, max(60, n_genes // 4))
    variance = tr_s["x"].astype(np.float64).var(axis=0)
    cov_idx = np.lexsort((tr_s["genes"], -variance))[:n_cov]
    n_pcs = min(20, n_cov - 1)
    pca = PCA(n_components=n_pcs, svd_solver="randomized", random_state=42)
    km = KMeans(n_clusters=4, n_init=10, random_state=42).fit(pca.fit_transform(tr_s["x"][:, cov_idx].astype(np.float64)))
    outcome_mask = np.ones(n_genes, dtype=bool)
    outcome_mask[cov_idx] = False

    ann = {}
    for sp in ("train", "validation", "test"):
        for role in ("source", "target"):
            d = pop[(sp, role)]
            lbl = km.predict(pca.transform(d["x"][:, cov_idx].astype(np.float64)))
            scores = np.zeros((len(lbl), 4), dtype=np.float64)
            for sec_id in sorted(set(d["sections"])):
                ix = np.flatnonzero(d["sections"] == sec_id)
                nn = nearest_k20(d["coords"][ix])
                for k in range(4):
                    scores[ix, k] = (lbl[ix][nn] == k).mean(axis=1)
            ann[(sp, role)] = (lbl, scores)

    weights = {sp: {"source": [], "target": [], "names": []} for sp in ("train", "validation", "test")}
    lbl0, sc0 = ann[("train", "source")]
    for focal in range(4):
        fmask = lbl0 == focal
        if fmask.sum() < 60:
            continue
        for nb in range(4):
            lo, hi = np.quantile(sc0[fmask, nb], [1.0 / 3.0, 2.0 / 3.0])
            if hi - lo < 1e-10:
                continue
            per = {}
            ok = {"train": True, "validation": True, "test": True}
            for sp, min_n in [("train", 25), ("validation", 8), ("test", 12)]:
                for role in ("source", "target"):
                    l_cur, s_cur = ann[(sp, role)]
                    m_lo = (l_cur == focal) & (s_cur[:, nb] <= lo + 1e-12)
                    m_hi = (l_cur == focal) & (s_cur[:, nb] >= hi - 1e-12)
                    if m_lo.sum() < min_n or m_hi.sum() < min_n:
                        ok[sp] = False
                    per[(sp, role)] = (m_lo, m_hi)
            if not ok["train"]:
                continue
            for sp in ("train", "validation", "test"):
                if not ok[sp]:
                    continue
                weights[sp]["names"].append(f"group{focal}_neighbor{nb}")
                for role in ("source", "target"):
                    m_lo, m_hi = per[(sp, role)]
                    weights[sp][role].append(
                        (m_hi.astype(np.float64) / m_hi.sum() - m_lo.astype(np.float64) / m_lo.sum()).astype(np.float32)
                    )
    for sp in ("train", "validation", "test"):
        weights[sp]["source"] = np.asarray(weights[sp]["source"], dtype=np.float32)
        weights[sp]["target"] = np.asarray(weights[sp]["target"], dtype=np.float32)
        weights[sp]["names"] = np.asarray(weights[sp]["names"], dtype=str)
    return outcome_mask, weights


def select_contiguous_fov(coords: np.ndarray, max_cells: int = 4000) -> np.ndarray:
    """Select a contiguous anatomical window of up to max_cells preserving physical cell-to-cell distances."""
    if len(coords) <= max_cells:
        return np.arange(len(coords), dtype=np.int64)
    center = np.median(coords, axis=0)
    d2 = np.sum((coords - center[None, :]) ** 2, axis=1)
    return np.sort(np.argsort(d2)[:max_cells])


def split_train_val_spatial(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(coords[:, 0] + 1e-6 * coords[:, 1])
    n_val = max(200, int(round(0.15 * len(order))))
    v_start = int(0.60 * len(order))
    val_idx = np.sort(order[v_start : v_start + n_val])
    tr_mask = np.ones(len(order), dtype=bool)
    tr_mask[val_idx] = False
    return np.flatnonzero(tr_mask), val_idx


def stage_merfish_lps(raw_hashes: dict) -> list[dict]:
    print("Reading MERFISH Control & LPS .h5ad files from /Volumes/WD ...", flush=True)
    raw_hashes["BrainAgingSpatialAtlas_MERFISH_Control.h5ad"] = sha256_file(MERFISH_CTRL_H5AD)
    raw_hashes["BrainAgingSpatialAtlas_MERFISH_LPS.h5ad"] = sha256_file(MERFISH_H5AD)

    ad_ctrl = ad.read_h5ad(MERFISH_CTRL_H5AD)
    ad_lps = ad.read_h5ad(MERFISH_H5AD)

    def extract_meta_and_matrix(a: ad.AnnData):
        var_df = a.raw.var if a.raw is not None else a.var
        mat = a.raw.X if a.raw is not None else a.X
        if "feature_name" in var_df.columns:
            syms = var_df["feature_name"].astype(str).to_numpy()
        else:
            syms = var_df.index.astype(str).to_numpy()
        c = None
        for k in ("X_spatial", "spatial"):
            if k in a.obsm:
                c = np.asarray(a.obsm[k], dtype=np.float64)[:, :2]
                break
        if c is None:
            c = a.obs[["center_x", "center_y"]].to_numpy(dtype=np.float64)
        return a.obs.copy(), syms, mat, c, a.obs_names.astype(str).to_numpy()

    obs_c, sym_c, mat_c, coords_c, names_c = extract_meta_and_matrix(ad_ctrl)
    obs_l, sym_l, mat_l, coords_l, names_l = extract_meta_and_matrix(ad_lps)
    np.testing.assert_array_equal(sym_c, sym_l)
    symbols = sym_c

    ctrl_raw = sorted(obs_c["donor_id"].astype(str).unique())
    lps_raw = sorted(obs_l["donor_id"].astype(str).unique())
    overlap = set(ctrl_raw) & set(lps_raw)
    print(f"MERFISH raw donor sets: AgingAtlas={ctrl_raw}, LPS_Atlas={lps_raw}, overlap={sorted(overlap)}", flush=True)

    # Compute acute-phase LPS inflammatory marker panel across every donor in both files
    marker_panel = [g for g in ("Lcn2", "C3", "Icam1", "Ifitm3", "Stat3", "Gfap", "Ccl2", "Cdkn1a", "Socs3", "Cebpb", "Ccl5") if g in set(symbols)]
    assert len(marker_panel) >= 3, f"Expected canonical LPS markers in panel, got {marker_panel} from {symbols[:30]}"
    m_idx_g = [int(np.where(symbols == g)[0][0]) for g in marker_panel]

    def donor_marker_means(o_df: pd.DataFrame, m_sp) -> dict[str, float]:
        out = {}
        d_col = o_df["donor_id"].astype(str).to_numpy()
        for d_id in sorted(set(d_col)):
            r_ix = np.flatnonzero(d_col == d_id)
            x_n, vm = to_log1p_cpm10k(m_sp[r_ix][:, m_idx_g])
            # Normalize marker log1p counts on full transcriptome scale
            full_sum = np.maximum(np.asarray(m_sp[r_ix].sum(axis=1)).ravel(), 1.0)
            sub_cnt = m_sp[r_ix][:, m_idx_g].toarray() if sparse.issparse(m_sp) else np.asarray(m_sp[r_ix][:, m_idx_g])
            log_m = np.log1p(np.maximum(sub_cnt, 0.0) * (10000.0 / full_sum[:, None]))
            out[d_id] = float(log_m.mean())
        return out

    scores_ctrl_file = donor_marker_means(obs_c, mat_c)
    scores_lps_file = donor_marker_means(obs_l, mat_l)
    print(f"LPS marker panel {marker_panel} mean log1p(CPM10k):", flush=True)
    print("  AgingAtlas donors:", {k: round(v, 4) for k, v in scores_ctrl_file.items()}, flush=True)
    print("  LPS_Atlas donors: ", {k: round(v, 4) for k, v in scores_lps_file.items()}, flush=True)

    # Donors in AgingAtlas have baseline unperturbed brain expression; determine which LPS_Atlas-exclusive donors are true LPS vs Saline
    ctrl_baseline_max = max(scores_ctrl_file.values())
    lps_exclusive = [d for d in lps_raw if d not in set(ctrl_raw)]
    # Check if LPS_Atlas contains both Saline-like and LPS-elevated donors, or if all LPS_exclusive donors are LPS-elevated
    true_lps = [d for d in lps_exclusive if scores_lps_file[d] > np.median(list(scores_ctrl_file.values())) * 1.15]
    internal_sal = [d for d in lps_raw if d not in set(true_lps)]
    if len(internal_sal) >= 3 and len(true_lps) >= 3:
        print(f"Using internal MERFISH_LPS cohort split: Saline={internal_sal}, LPS={true_lps}", flush=True)
        obs_c, mat_c, coords_c, names_c = obs_l, mat_l, coords_l, names_l
        ctrl_samples = sorted(internal_sal)
        lps_samples = sorted(true_lps)
    else:
        ctrl_samples = sorted(ctrl_raw)
        lps_samples = sorted(lps_exclusive)
    assert len(ctrl_samples) >= 3 and len(lps_samples) >= 3, (ctrl_samples, lps_samples)
    assert set(ctrl_samples).isdisjoint(lps_samples), "Disjoint donor invariant violated!"
    print(f"FINAL DISJOINT MERFISH COHORTS: Control ({len(ctrl_samples)})={ctrl_samples}, LPS ({len(lps_samples)})={lps_samples}", flush=True)

    # Save Scalability full-section bundle (up to 20,000 single cells) from largest Control & LPS donors
    largest_ctrl = obs_c["donor_id"].astype(str).value_counts().index[0]
    largest_lps = obs_l["donor_id"].astype(str).value_counts().index[0]
    scale_dir = IN_DIR / "MERFISH_Scalability"
    scale_dir.mkdir(parents=True, exist_ok=True)
    for tag_role, samp, o_df, m_s, crd, nms in [
        ("source", largest_ctrl, obs_c, mat_c, coords_c, names_c),
        ("target", largest_lps, obs_l, mat_l, coords_l, names_l),
    ]:
        m_idx = np.flatnonzero(o_df["donor_id"].astype(str).to_numpy() == samp)
        sel = select_contiguous_fov(crd[m_idx], max_cells=20000)
        g_idx = m_idx[sel]
        x_norm, vmask = to_log1p_cpm10k(m_s[g_idx])
        np.savez_compressed(
            scale_dir / f"full_{tag_role}.npz",
            x=x_norm[vmask],
            coords=crd[g_idx][vmask],
            ids=nms[g_idx][vmask],
            genes=symbols,
            sample=np.repeat(samp, int(vmask.sum())),
        )

    # Pre-extract up to 3,000 contiguous single cells per independent donor mouse
    per_sample = {}
    for s_list, o_df, m_s, crd, nms in [
        (ctrl_samples, obs_c, mat_c, coords_c, names_c),
        (lps_samples, obs_l, mat_l, coords_l, names_l),
    ]:
        d_arr = o_df["donor_id"].astype(str).to_numpy()
        for samp in s_list:
            m_idx = np.flatnonzero(d_arr == samp)
            if len(m_idx) < 250:
                continue
            sel = select_contiguous_fov(crd[m_idx], max_cells=3000)
            g_idx = m_idx[sel]
            x_norm, vmask = to_log1p_cpm10k(m_s[g_idx])
            c_sub = crd[g_idx][vmask]
            tr_l, va_l = split_train_val_spatial(c_sub)
            per_sample[samp] = {
                "x": x_norm[vmask],
                "coords": c_sub,
                "ids": np.array([f"{samp}::{cid}" for cid in nms[g_idx][vmask]], dtype=str),
                "tr_local": tr_l,
                "val_local": va_l,
            }

    # Partition Control donors and LPS donors into 3 disjoint cross-animal folds
    ctrl_groups = np.array_split([s for s in ctrl_samples if s in per_sample], 3)
    lps_groups = np.array_split([s for s in lps_samples if s in per_sample], 3)

    fold_defs = [
        ("F1", [0, 1], 2),
        ("F2", [0, 2], 1),
        ("F3", [1, 2], 0),
    ]
    summaries = []
    for fname, tv_g, te_g in fold_defs:
        def pack(group_ids, is_target: bool, split_mode: str, with_graph: bool):
            samps = [s for g in group_ids for s in (lps_groups[g] if is_target else ctrl_groups[g]) if s in per_sample]
            xs, cs, ids_l, secs_l = [], [], [], []
            for s in samps:
                d = per_sample[s]
                idx = np.arange(len(d["x"])) if split_mode == "all" else d[f"{split_mode}_local"]
                xs.append(d["x"][idx])
                cs.append(d["coords"][idx])
                ids_l.append(d["ids"][idx])
                secs_l.append(np.repeat(s, len(idx)))
            x_cat = np.concatenate(xs, axis=0)
            c_cat = np.concatenate(cs, axis=0)
            i_cat = np.concatenate(ids_l, axis=0)
            s_cat = np.concatenate(secs_l, axis=0)
            res = {"x": x_cat, "coords": c_cat, "ids": i_cat, "sections": s_cat, "genes": symbols}
            if with_graph:
                ei, ea, pairs, pct_u = build_sc_lr_graph(x_cat, c_cat, s_cat, symbols)
                res["edge_index"] = ei
                res["edge_attr"] = ea
                return res, pairs, pct_u
            return res, None, None

        pop = {}
        pop[("train", "source")], lr_pairs, pct_u = pack(tv_g, False, "tr", True)
        pop[("train", "target")], _, _ = pack(tv_g, True, "tr", False)
        pop[("validation", "source")], _, _ = pack(tv_g, False, "val", True)
        pop[("validation", "target")], _, _ = pack(tv_g, True, "val", False)
        pop[("test", "source")], _, _ = pack([te_g], False, "all", True)
        pop[("test", "target")], _, _ = pack([te_g], True, "all", False)

        outcome_mask, weights = fit_sc_contrasts(pop)
        fdir = IN_DIR / "MERFISH_MouseBrain_LPS" / fname
        fdir.mkdir(parents=True, exist_ok=True)
        for (sp, role), d in pop.items():
            np.savez_compressed(fdir / f"{sp}.{role}.npz", **d)
        np.savez_compressed(
            fdir / "contrasts.npz",
            outcome_mask=outcome_mask,
            ws_train=weights["train"]["source"],
            wt_train=weights["train"]["target"],
            ws_val=weights["validation"]["source"],
            wt_val=weights["validation"]["target"],
            ws_test=weights["test"]["source"],
            wt_test=weights["test"]["target"],
            n_lr=np.int64(len(lr_pairs)),
        )
        rec = {
            "dataset": "MERFISH_MouseBrain_LPS",
            "fold": fname,
            "n_genes": int(len(symbols)),
            "n_lr_pairs": int(len(lr_pairs)),
            "active_percentile": pct_u,
            "n_train_source": int(len(pop[("train", "source")]["x"])),
            "n_test_source": int(len(pop[("test", "source")]["x"])),
            "n_test_target": int(len(pop[("test", "target")]["x"])),
            "n_train_contrasts": int(len(weights["train"]["names"])),
        }
        summaries.append(rec)
        print("STAGED MERFISH:", rec, flush=True)
    return summaries


def find_anndata_zarr_dir(root: Path) -> Path:
    # SpatialData zarr stores AnnData table at tables/table or table/table
    for p in sorted(root.rglob(".zattrs")):
        parent = p.parent
        if (parent / "X").exists() and (parent / "var").exists():
            return parent
    for p in sorted(root.rglob("zarr.json")):
        parent = p.parent
        if (parent / "X").exists() and (parent / "var").exists():
            return parent
    raise FileNotFoundError(f"Could not find AnnData table inside {root}")


def load_xenium_zarr_tar(tar_path: Path, gsm: str) -> dict:
    dest = XENIUM_EXT_DIR / gsm
    if not dest.exists():
        dest.mkdir(parents=True, exist_ok=True)
        extracted_any = False
        with tarfile.open(tar_path, "r|gz") as tf:
            for member in tf:
                if ("table" in member.name.lower()) and not member.name.startswith("/") and ".." not in member.name:
                    tf.extract(member, path=dest)
                    extracted_any = True
        if not extracted_any:
            with tarfile.open(tar_path, "r:gz") as tf:
                tf.extractall(path=dest)

    table_dir = find_anndata_zarr_dir(dest)
    adata = ad.read_zarr(table_dir)
    obs = adata.obs.copy()
    var = adata.var.copy()

    # Robustly pick human HGNC gene symbol column
    prior_df = pd.read_csv(DRUG_ROOT / "configs/lib/CellNEST_database.csv")
    hgnc_vocab = {str(g).upper() for g in pd.concat([prior_df["Ligand"], prior_df["Receptor"]])}
    best_syms = np.asarray(var.index.to_list(), dtype=np.str_)
    best_hits = sum(1 for g in best_syms if str(g).upper() in hgnc_vocab)
    for col in var.columns:
        cand = np.asarray(var[col].astype(str).to_list(), dtype=np.str_)
        hits = sum(1 for g in cand if str(g).upper() in hgnc_vocab)
        if hits > best_hits:
            best_hits = hits
            best_syms = cand
    symbols = best_syms

    coords = None
    for k in ("spatial", "X_spatial"):
        if k in adata.obsm:
            coords = np.asarray(adata.obsm[k], dtype=np.float64)[:, :2]
            break
    if coords is None:
        for xk, yk in [("x_centroid", "y_centroid"), ("centroid_x", "centroid_y"), ("x", "y")]:
            if xk in obs.columns and yk in obs.columns:
                coords = obs[[xk, yk]].to_numpy(dtype=np.float64)
                break
    assert coords is not None, f"Missing coords in {gsm}: obsm={list(adata.obsm.keys())}, obs={list(obs.columns)}"

    mat = adata.layers["counts"] if "counts" in adata.layers else adata.X
    sel = select_contiguous_fov(coords, max_cells=4500)
    x_norm, vmask = to_log1p_cpm10k(mat[sel])
    c_sub = coords[sel][vmask]
    ids = np.array([f"{gsm}::{cid}" for cid in adata.obs_names.astype(str).to_numpy()[sel][vmask]], dtype=str)
    tr_l, va_l = split_train_val_spatial(c_sub)
    return {"gsm": gsm, "x": x_norm[vmask], "coords": c_sub, "ids": ids, "genes": symbols, "tr_local": tr_l, "val_local": va_l}


def stage_xenium_human_bcc(raw_hashes: dict) -> list[dict]:
    patients = {
        "su001": {"source": "GSM8831625", "target": "GSM8831620"},
        "su002": {"source": "GSM8831639", "target": "GSM8831646"},
        "su007": {"source": "GSM8831647", "target": "GSM8831638"},
    }
    loaded = {}
    common_genes = None
    for pt, roles in patients.items():
        for role, gsm in roles.items():
            matches = list(XENIUM_RAW_DIR.glob(f"{gsm}_*.zarr.tar.gz"))
            assert len(matches) == 1, (gsm, matches)
            raw_hashes[matches[0].name] = sha256_file(matches[0])
            d = load_xenium_zarr_tar(matches[0], gsm)
            loaded[(pt, role)] = d
            common_genes = set(d["genes"]) if common_genes is None else (common_genes & set(d["genes"]))
            print(f"Loaded Xenium {pt} {role} ({gsm}): cells={len(d['x'])}, genes={len(d['genes'])}", flush=True)

    shared_genes = np.array(sorted(common_genes), dtype=str)
    assert len(shared_genes) >= 200, f"Too few shared Xenium genes: {len(shared_genes)}"
    for k, d in loaded.items():
        g_map = {g: i for i, g in enumerate(d["genes"])}
        idx = [g_map[g] for g in shared_genes]
        # Re-normalize on shared gene axis
        x_sub, _ = to_log1p_cpm10k(np.expm1(d["x"][:, idx]))
        d["x"] = x_sub
        d["genes"] = shared_genes

    folds = [
        ("F1_test_su007", ["su001", "su002"], "su007"),
        ("F2_test_su002", ["su001", "su007"], "su002"),
        ("F3_test_su001", ["su002", "su007"], "su001"),
    ]
    summaries = []
    for fname, tv_pts, te_pt in folds:
        def pack(pts_list, role: str, mode: str, with_graph: bool):
            xs, cs, ids_l, secs_l = [], [], [], []
            for pt in pts_list:
                d = loaded[(pt, role)]
                ix = np.arange(len(d["x"])) if mode == "all" else d[f"{mode}_local"]
                xs.append(d["x"][ix])
                cs.append(d["coords"][ix])
                ids_l.append(d["ids"][ix])
                secs_l.append(np.repeat(d["gsm"], len(ix)))
            x_cat = np.concatenate(xs, axis=0)
            c_cat = np.concatenate(cs, axis=0)
            i_cat = np.concatenate(ids_l, axis=0)
            s_cat = np.concatenate(secs_l, axis=0)
            res = {"x": x_cat, "coords": c_cat, "ids": i_cat, "sections": s_cat, "genes": shared_genes}
            if with_graph:
                ei, ea, pairs, pct_u = build_sc_lr_graph(x_cat, c_cat, s_cat, shared_genes)
                res["edge_index"] = ei
                res["edge_attr"] = ea
                return res, pairs, pct_u
            return res, None, None

        pop = {}
        pop[("train", "source")], lr_pairs, pct_u = pack(tv_pts, "source", "tr", True)
        pop[("train", "target")], _, _ = pack(tv_pts, "target", "tr", False)
        pop[("validation", "source")], _, _ = pack(tv_pts, "source", "val", True)
        pop[("validation", "target")], _, _ = pack(tv_pts, "target", "val", False)
        pop[("test", "source")], _, _ = pack([te_pt], "source", "all", True)
        pop[("test", "target")], _, _ = pack([te_pt], "target", "all", False)

        outcome_mask, weights = fit_sc_contrasts(pop)
        fdir = IN_DIR / "Xenium_HumanBCC_PD1" / fname
        fdir.mkdir(parents=True, exist_ok=True)
        for (sp, role), d in pop.items():
            np.savez_compressed(fdir / f"{sp}.{role}.npz", **d)
        np.savez_compressed(
            fdir / "contrasts.npz",
            outcome_mask=outcome_mask,
            ws_train=weights["train"]["source"],
            wt_train=weights["train"]["target"],
            ws_val=weights["validation"]["source"],
            wt_val=weights["validation"]["target"],
            ws_test=weights["test"]["source"],
            wt_test=weights["test"]["target"],
            n_lr=np.int64(len(lr_pairs)),
        )
        rec = {
            "dataset": "Xenium_HumanBCC_PD1",
            "fold": fname,
            "n_genes": int(len(shared_genes)),
            "n_lr_pairs": int(len(lr_pairs)),
            "active_percentile": pct_u,
            "n_train_source": int(len(pop[("train", "source")]["x"])),
            "n_test_source": int(len(pop[("test", "source")]["x"])),
            "n_test_target": int(len(pop[("test", "target")]["x"])),
            "n_train_contrasts": int(len(weights["train"]["names"])),
        }
        summaries.append(rec)
        print("STAGED XENIUM:", rec, flush=True)
    return summaries


def main():
    IN_DIR.mkdir(parents=True, exist_ok=True)
    raw_hashes = {}
    merfish_folds = stage_merfish_lps(raw_hashes)
    xenium_folds = stage_xenium_human_bcc(raw_hashes)
    (IN_DIR / "staging_manifest.json").write_text(
        json.dumps({"raw_wd_sha256": raw_hashes, "merfish_folds": merfish_folds, "xenium_folds": xenium_folds}, indent=2) + "\n"
    )
    print("ALL SINGLE-CELL SPATIAL DATASETS STAGED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
