#!/usr/bin/env python3
"""Stage GSE203424 all 12 Visium sections from SPIKE_RAW_DATA_ROOT into compact, zero-leakage 3-fold cross-animal inputs."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

DRUG_ROOT = Path(os.environ.get("SPIKE_DATA_ROOT", "./data")).expanduser().resolve()
EXP_DIR = DRUG_ROOT / "experiments/key_exp2a_gse203424_cross_animal_20261130"
IN_DIR = EXP_DIR / "inputs"
WD_GSE_RAW = Path(os.environ.get("SPIKE_RAW_DATA_ROOT", "./raw_data")) / "GSE203424/raw"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_10x_h5(h5_path: Path):
    with h5py.File(h5_path, "r") as f:
        grp = f["matrix"]
        data = grp["data"][:]
        indices = grp["indices"][:]
        indptr = grp["indptr"][:]
        shape = tuple(grp["shape"][:])
        # 10x h5 is [n_features, n_barcodes] in CSC; transpose to [n_barcodes, n_features] CSR
        mat_csc = sparse.csc_matrix((data, indices, indptr), shape=shape)
        mat_csr = mat_csc.T.tocsr()
        barcodes = np.array([b.decode("utf-8") for b in grp["barcodes"][:]], dtype=str)
        gene_ids = np.array([g.decode("utf-8") for g in grp["features/id"][:]], dtype=str)
        symbols = np.array([s.decode("utf-8") for s in grp["features/name"][:]], dtype=str)
    return mat_csr, barcodes, gene_ids, symbols


def read_visium_positions(pos_gz: Path) -> pd.DataFrame:
    with gzip.open(pos_gz, "rt") as f:
        first_line = f.readline().strip()
    has_header = "in_tissue" in first_line
    if has_header:
        df = pd.read_csv(pos_gz)
        df = df.rename(
            columns={
                df.columns[0]: "barcode",
                "pxl_row_in_fullres": "pixel_row",
                "pxl_col_in_fullres": "pixel_col",
            }
        )
    else:
        df = pd.read_csv(
            pos_gz,
            header=None,
            names=["barcode", "in_tissue", "array_row", "array_col", "pixel_row", "pixel_col"],
        )
    return df.set_index("barcode")


def normalized_counts_csr(counts_csr: sparse.csr_matrix) -> sparse.csr_matrix:
    x = counts_csr.astype(np.float64).tocsr()
    mass = np.asarray(x.sum(axis=1)).ravel()
    assert (mass > 0).all()
    x = x.multiply((10000.0 / mass)[:, None]).tocsr()
    x.data = np.log1p(x.data)
    return x


def load_section_qc(gsm: str, title: str, raw_hashes: dict) -> dict:
    h5_file = WD_GSE_RAW / f"{gsm}_{title}_filtered_feature_bc_matrix.h5"
    pos_file = WD_GSE_RAW / f"{gsm}_{title}_tissue_positions_list.csv.gz"
    assert h5_file.is_file() and pos_file.is_file(), f"Missing raw files for {gsm}_{title}"
    raw_hashes[h5_file.name] = sha256_file(h5_file)
    raw_hashes[pos_file.name] = sha256_file(pos_file)

    counts, barcodes, gene_ids, symbols = read_10x_h5(h5_file)
    pos = read_visium_positions(pos_file)
    common_bc = [bc for bc in barcodes if bc in pos.index]
    bc_idx = pd.Index(barcodes).get_indexer(common_bc)
    counts = counts[bc_idx]
    pos_sub = pos.loc[common_bc]

    in_tissue = pos_sub["in_tissue"].to_numpy(int) == 1
    tot_counts = np.asarray(counts.sum(axis=1)).ravel()
    n_det = np.diff(counts.indptr)
    keep = in_tissue & (tot_counts > 0) & (n_det >= 500)

    counts_qc = counts[keep].tocsr()
    bc_qc = np.array(common_bc, dtype=str)[keep]
    coords_qc = pos_sub.loc[bc_qc, ["pixel_row", "pixel_col"]].to_numpy(dtype=np.float64)
    array_rc = pos_sub.loc[bc_qc, ["array_row", "array_col"]].to_numpy(dtype=np.int64)

    # Deterministic 85% train / 15% contiguous spatial validation strip for when this section is in train_val_pairs
    order = np.argsort(coords_qc[:, 0] + 1e-6 * coords_qc[:, 1])
    n_val = max(220, int(round(0.15 * len(order))))
    # Take central-offset strip [60%..75%] as validation so both sides remain contiguous
    v_start = int(0.60 * len(order))
    val_local = np.sort(order[v_start : v_start + n_val])
    tr_mask = np.ones(len(order), dtype=bool)
    tr_mask[val_local] = False
    tr_local = np.flatnonzero(tr_mask)

    return {
        "gsm": gsm,
        "title": title,
        "counts": counts_qc,
        "barcodes": bc_qc,
        "coords": coords_qc,
        "array_rc": array_rc,
        "gene_ids": gene_ids,
        "symbols": symbols,
        "tr_local": tr_local,
        "val_local": val_local,
    }


def select_5000_genes_animal_balanced(train_co_sections: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact animal-equalized dispersion gene selection on training CO animals (matching prepare_folds.py)."""
    means, seconds, freqs, det_animals = [], [], [], []
    gene_ids = train_co_sections[0]["gene_ids"]
    symbols = train_co_sections[0]["symbols"]
    for sec in train_co_sections:
        np.testing.assert_array_equal(gene_ids, sec["gene_ids"])
        c_sub = sec["counts"][sec["tr_local"]]
        x = normalized_counts_csr(c_sub)
        n = x.shape[0]
        m1 = np.asarray(x.sum(axis=0)).ravel() / n
        m2 = np.asarray(x.multiply(x).sum(axis=0)).ravel() / n
        nz = x.getnnz(axis=0) / n
        means.append(m1)
        seconds.append(m2)
        freqs.append(nz)
        det_animals.append(nz > 0)

    mean = np.mean(means, axis=0)
    var = np.maximum(np.mean(seconds, axis=0) - mean ** 2, 0.0)
    freq = np.mean(freqs, axis=0)
    anim_cnt = np.sum(det_animals, axis=0)
    eligible = (freq >= 0.01) & (anim_cnt >= len(train_co_sections)) & (mean > 0) & (var > 0)
    assert eligible.sum() >= 5000, f"Only {eligible.sum()} eligible genes"

    logdisp = np.log(np.maximum(var, 1e-300) / np.maximum(mean, 1e-300))
    bins = np.full(len(mean), -1, dtype=int)
    bins[eligible] = pd.cut(mean[eligible], bins=20, labels=False, duplicates="drop")
    score = np.full(len(mean), -1e100)
    for b in sorted(set(bins[eligible])):
        m = eligible & (bins == b)
        sd = np.std(logdisp[m], ddof=1) if m.sum() > 1 else 0.0
        score[m] = (logdisp[m] - logdisp[m].mean()) / sd if sd > 0 else 0.0
    order = np.lexsort((gene_ids, -score))[:5000]
    return order, gene_ids[order], symbols[order]


def nearest_k20(coords: np.ndarray):
    assert len(coords) > 20, f"Too few spots ({len(coords)}) for k=20"
    dists, idxs = NearestNeighbors(n_neighbors=21, n_jobs=1).fit(coords).kneighbors(coords)
    nn = np.empty((len(coords), 20), dtype=np.int64)
    for i, r in enumerate(idxs):
        nn[i] = r[r != i][:20]
    return nn


def build_section_local_lr_graph(x: np.ndarray, coords: np.ndarray, sections: np.ndarray, symbols: np.ndarray):
    upper = pd.Series([str(s).upper() for s in symbols])
    ambiguous = set(upper[upper.duplicated(keep=False)])
    lookup = {sym: i for i, sym in enumerate(upper) if sym not in ambiguous}
    prior = pd.read_csv(DRUG_ROOT / "configs/lib/CellNEST_database.csv")
    pairs = sorted(
        {
            (str(r.Ligand).upper(), str(r.Receptor).upper())
            for r in prior.itertuples()
            if str(r.Ligand).upper() in lookup and str(r.Receptor).upper() in lookup
        }
    )
    assert pairs, "No CellNEST LR pairs matched"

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
        thr = np.percentile(xs, 98.0, axis=1)
        bad = thr == xs.min(axis=1)
        thr[bad] = xs.max(axis=1)[bad]
        for lr_id, (lig, rec) in enumerate(pairs):
            li, ri = lookup[lig], lookup[rec]
            prod = xs[rr, li] * xs[cc, ri]
            keep = (xs[rr, li] >= thr[rr]) & (xs[cc, ri] >= thr[cc]) & (prod > 0)
            if keep.any():
                edges.append(np.stack([ix[rr[keep]], ix[cc[keep]]]))
                attrs.append(np.column_stack([av[keep], prod[keep], np.full(int(keep.sum()), lr_id, dtype=np.float32)]).astype(np.float32))
    ei = np.concatenate(edges, axis=1).astype(np.int64)
    ea = np.concatenate(attrs, axis=0).astype(np.float32)
    order = np.lexsort((ea[:, 2], ei[1], ei[0]))
    ei, ea = ei[:, order], ea[order]
    assert (sections[ei[0]] == sections[ei[1]]).all(), "Cross-section edge detected!"
    return ei, ea, pairs


def assemble_split(sec_list: list[tuple[dict, np.ndarray]], gene_idx: np.ndarray, gene_ids: np.ndarray, symbols: np.ndarray, build_graph: bool):
    xs, ids, secs, coords_list = [], [], [], []
    for sec, row_idx in sec_list:
        c_sub = sec["counts"][row_idx][:, gene_idx]
        # Exclude any spot with 0 counts on the selected 5000 genes
        row_mass = np.asarray(c_sub.sum(axis=1)).ravel()
        nz_rows = row_mass > 0
        c_sub = c_sub[nz_rows]
        r_valid = row_idx[nz_rows]
        x_norm = normalized_counts_csr(c_sub).toarray().astype(np.float32)
        xs.append(x_norm)
        ids.append(np.array([f"{sec['gsm']}::{bc}" for bc in sec["barcodes"][r_valid]], dtype=str))
        secs.append(np.repeat(sec["gsm"], len(r_valid)))
        coords_list.append(sec["coords"][r_valid])

    x_all = np.concatenate(xs, axis=0)
    ids_all = np.concatenate(ids, axis=0)
    secs_all = np.concatenate(secs, axis=0)
    coords_all = np.concatenate(coords_list, axis=0)
    out = {
        "x": x_all,
        "ids": ids_all,
        "sections": secs_all,
        "coords": coords_all,
        "gene_ids": gene_ids,
        "genes": symbols,
    }
    if build_graph:
        ei, ea, pairs = build_section_local_lr_graph(x_all, coords_all, secs_all, symbols)
        out["edge_index"] = ei
        out["edge_attr"] = ea
        return out, pairs
    return out, None


def fit_fold_contrasts(pop: dict):
    tr_s = pop[("train", "source")]
    variance = tr_s["x"].astype(np.float64).var(axis=0)
    cov_idx = np.lexsort((tr_s["gene_ids"], -variance))[:1000]
    pca = PCA(n_components=20, svd_solver="randomized", random_state=42)
    km = KMeans(n_clusters=4, n_init=10, random_state=42).fit(pca.fit_transform(tr_s["x"][:, cov_idx].astype(np.float64)))
    outcome_mask = np.ones(5000, dtype=bool)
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
        if fmask.sum() < 80:
            continue
        for nb in range(4):
            lo, hi = np.quantile(sc0[fmask, nb], [1.0 / 3.0, 2.0 / 3.0])
            if hi - lo < 1e-10:
                continue
            per = {}
            ok = {"train": True, "validation": True, "test": True}
            for sp, min_n in [("train", 35), ("validation", 8), ("test", 15)]:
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


def main():
    proto = json.loads((EXP_DIR / "protocol.json").read_text())
    IN_DIR.mkdir(parents=True, exist_ok=True)
    raw_hashes = {}
    fold_summaries = []

    for genotype, pairs_cfg in proto["genotypes"].items():
        secs = {}
        for pkey, pinfo in pairs_cfg.items():
            secs[(pkey, "source")] = load_section_qc(pinfo["source_gsm"], pinfo["source_title"], raw_hashes)
            secs[(pkey, "target")] = load_section_qc(pinfo["target_gsm"], pinfo["target_title"], raw_hashes)
            print(
                f"Loaded {genotype} {pkey}: CO={len(secs[(pkey, 'source')]['barcodes'])} spots, "
                f"TAM={len(secs[(pkey, 'target')]['barcodes'])} spots",
                flush=True,
            )

        for fold_name, fcfg in proto["folds"].items():
            tv_pairs = fcfg["train_val_pairs"]
            te_pair = fcfg["test_pair"]
            gene_idx, gene_ids, symbols = select_5000_genes_animal_balanced([secs[(p, "source")] for p in tv_pairs])

            pop = {}
            pop[("train", "source")], lr_pairs = assemble_split(
                [(secs[(p, "source")], secs[(p, "source")]["tr_local"]) for p in tv_pairs],
                gene_idx,
                gene_ids,
                symbols,
                build_graph=True,
            )
            pop[("train", "target")], _ = assemble_split(
                [(secs[(p, "target")], secs[(p, "target")]["tr_local"]) for p in tv_pairs],
                gene_idx,
                gene_ids,
                symbols,
                build_graph=False,
            )
            pop[("validation", "source")], _ = assemble_split(
                [(secs[(p, "source")], secs[(p, "source")]["val_local"]) for p in tv_pairs],
                gene_idx,
                gene_ids,
                symbols,
                build_graph=True,
            )
            pop[("validation", "target")], _ = assemble_split(
                [(secs[(p, "target")], secs[(p, "target")]["val_local"]) for p in tv_pairs],
                gene_idx,
                gene_ids,
                symbols,
                build_graph=False,
            )
            pop[("test", "source")], _ = assemble_split(
                [(secs[(te_pair, "source")], np.arange(len(secs[(te_pair, "source")]["barcodes"])))],
                gene_idx,
                gene_ids,
                symbols,
                build_graph=True,
            )
            pop[("test", "target")], _ = assemble_split(
                [(secs[(te_pair, "target")], np.arange(len(secs[(te_pair, "target")]["barcodes"])))],
                gene_idx,
                gene_ids,
                symbols,
                build_graph=False,
            )

            outcome_mask, weights = fit_fold_contrasts(pop)
            fdir = IN_DIR / genotype / fold_name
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
            pd.DataFrame(lr_pairs, columns=["ligand", "receptor"]).to_csv(fdir / "lr_pairs.csv", index=False)

            rec = {
                "genotype": genotype,
                "fold": fold_name,
                "train_val_pairs": tv_pairs,
                "test_pair": te_pair,
                "n_train_source": int(len(pop[("train", "source")]["x"])),
                "n_train_target": int(len(pop[("train", "target")]["x"])),
                "n_val_source": int(len(pop[("validation", "source")]["x"])),
                "n_test_source": int(len(pop[("test", "source")]["x"])),
                "n_test_target": int(len(pop[("test", "target")]["x"])),
                "n_lr_pairs": int(len(lr_pairs)),
                "n_train_contrasts": int(len(weights["train"]["names"])),
                "n_test_contrasts": int(len(weights["test"]["names"])),
            }
            fold_summaries.append(rec)
            print("STAGED 2A:", rec, flush=True)

    (IN_DIR / "staging_manifest.json").write_text(
        json.dumps({"raw_wd_sha256": raw_hashes, "folds": fold_summaries}, indent=2) + "\n"
    )
    print("ALL 6 GSE203424 CROSS-ANIMAL FOLDS STAGED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
