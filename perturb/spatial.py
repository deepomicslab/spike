"""Training-only contrast definitions and sparse ligand–receptor graph construction.

The group and flux contrasts follow the spatial holdout training implementation.
Each source and target split has its own graph. No test profiles enter fitting.
"""
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

ROLES = ("source", "target")


def groups(x,genes):
    variance=x.var(0,dtype=np.float64)
    columns=np.lexsort((genes,-variance))[:1000]
    pca=PCA(20,svd_solver='randomized',random_state=42)
    km=KMeans(4,n_init=10,random_state=42).fit(pca.fit_transform(x[:,columns]))
    return columns,pca,km

def make_contrasts(data,genes):
    columns,pca,km=groups(data['train','source'][0],genes)
    mask=np.ones(len(genes),bool); mask[columns]=False
    ann={}
    for key,(x,xy) in data.items():
        labels=km.predict(pca.transform(x[:,columns]))
        neighbors=cKDTree(xy).query(xy,k=21)[1][:,1:]
        ann[key]=(labels,np.column_stack([(labels[neighbors]==i).mean(1) for i in range(4)]))
    weights={key:[] for key in data}
    train_groups,train_scores=ann['train','source']
    for focal in range(4):
        if (train_groups==focal).sum()<80: continue
        for neighbor in range(4):
            lo,hi=np.quantile(train_scores[train_groups==focal,neighbor],[1/3,2/3])
            if hi-lo<1e-12: continue
            for split,minimum in [('train',40),('validation',10)]:
                vectors=[]
                for role in ROLES:
                    labels,scores=ann[split,role]
                    low=(labels==focal)&(scores[:,neighbor]<=lo)
                    high=(labels==focal)&(scores[:,neighbor]>=hi)
                    if min(low.sum(),high.sum())<minimum: break
                    vectors.append(high/high.sum()-low/low.sum())
                if len(vectors)!=2: break
                for role,w in zip(ROLES,vectors): weights[split,role].append(w)
    return dict(mask=mask,**{s+'_'+r:np.asarray(ws,dtype=np.float32).reshape(-1,len(data[s,r][0]))
                              for (s,r),ws in weights.items()})

def rebuild(x, xy, pairs, genes, percentile, k):
    neighbors = NearestNeighbors(n_neighbors=k+1).fit(xy).kneighbors(xy, return_distance=False)[:,1:]
    nodes = np.repeat(np.arange(len(x)), k)
    adj = sparse.csr_matrix((np.ones(len(nodes)), (nodes, neighbors.ravel())), shape=(len(x),len(x)))
    adj = adj + adj.T
    sender, receiver = adj.nonzero()
    weight = np.asarray(adj[sender,receiver]).ravel()
    cut = np.percentile(x, percentile, axis=1)
    bad = cut == x.min(1)
    cut[bad] = x.max(1)[bad]
    active = (x >= cut[:,None]) & (x > 0)
    lookup = {str(g).upper(): i for i,g in enumerate(genes)}
    assert len(lookup)==len(genes)
    edges, attrs = [], []
    for identity,(ligand,receptor) in enumerate(pairs):
        li,ri = lookup[ligand],lookup[receptor]
        keep = active[sender,li] & active[receiver,ri]
        if keep.any():
            i,j = sender[keep],receiver[keep]
            edges.append(np.column_stack([i,j]))
            attrs.append(np.column_stack([weight[keep],x[i,li]*x[j,ri],np.full(len(i),identity)]))
    if not edges:
        return np.empty((2,0),np.int64), np.empty((0,3),np.float32)
    edges,attrs = np.concatenate(edges).T,np.concatenate(attrs).astype(np.float32)
    order = np.lexsort((attrs[:,2],edges[1],edges[0]))
    return edges[:,order],attrs[order]

def compute_channel_flux_matrix(n_cells: int, ei: np.ndarray, ea: np.ndarray, n_lr: int) -> np.ndarray:
    F = np.zeros((n_cells, n_lr), dtype=np.float32)
    if ei.shape[1] == 0:
        return F
    keep = ei[0] != ei[1]
    dst = ei[1, keep]
    ch = ea[keep, 2].astype(np.int64)
    psi = (ea[keep, 0] / 40.0) * np.log1p(np.maximum(ea[keep, 1], 0.0))
    np.add.at(F, (dst, ch), psi.astype(np.float32))
    return F


def build_flux_contrasts(
    x_tr_s: np.ndarray,
    F_tr_s: np.ndarray,
    y_tr_t: np.ndarray,
    F_tr_t: np.ndarray,
    x_va_s: np.ndarray,
    F_va_s: np.ndarray,
    y_va_t: np.ndarray,
    F_va_t: np.ndarray,
    genes: np.ndarray,
    outcome_mask: np.ndarray,
    max_contrasts: int = 48,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build unpaired within-cell-group LR-channel engaged vs isolated contrasts from precomputed flux F."""
    n_genes = x_tr_s.shape[1]
    cov_idx = np.flatnonzero(~outcome_mask)
    if len(cov_idx) < 20:
        n_cov = min(1000, max(40, n_genes // 4))
        variance = x_tr_s.astype(np.float64).var(axis=0)
        cov_idx = np.lexsort((genes.astype(str), -variance))[:n_cov]

    n_pcs = min(20, len(cov_idx) - 1)
    pca = PCA(n_components=n_pcs, svd_solver="randomized", random_state=42)
    emb_tr = pca.fit_transform(x_tr_s[:, cov_idx].astype(np.float64))
    km = KMeans(n_clusters=4, n_init=10, random_state=42).fit(emb_tr)

    g_tr_s = km.predict(emb_tr)
    g_tr_t = km.predict(pca.transform(y_tr_t[:, cov_idx].astype(np.float64)))
    g_va_s = km.predict(pca.transform(x_va_s[:, cov_idx].astype(np.float64)))
    g_va_t = km.predict(pca.transform(y_va_t[:, cov_idx].astype(np.float64)))

    ws_list, wt_list, va_meta = [], [], []
    for f in range(4):
        ms_f = g_tr_s == f
        mt_f = g_tr_t == f
        if ms_f.sum() < 40 or mt_f.sum() < 40:
            continue
        qs_s = np.quantile(F_tr_s[ms_f], [0.35, 0.70], axis=0)
        qs_t = np.quantile(F_tr_t[mt_f], [0.35, 0.70], axis=0)
        lo_s, hi_s = qs_s[0], np.maximum(qs_s[1], 1e-5)
        lo_t, hi_t = qs_t[0], np.maximum(qs_t[1], 1e-5)
        valid_c = np.flatnonzero((hi_s > lo_s + 1e-6) & (hi_t > lo_t + 1e-6))
        if len(valid_c) == 0:
            continue
        vs_f = g_va_s == f
        vt_f = g_va_t == f
        for c in valid_c:
            s_lo = ms_f & (F_tr_s[:, c] <= lo_s[c] + 1e-12)
            s_hi = ms_f & (F_tr_s[:, c] >= hi_s[c] - 1e-12)
            t_lo = mt_f & (F_tr_t[:, c] <= lo_t[c] + 1e-12)
            t_hi = mt_f & (F_tr_t[:, c] >= hi_t[c] - 1e-12)
            ns_lo, ns_hi, nt_lo, nt_hi = int(s_lo.sum()), int(s_hi.sum()), int(t_lo.sum()), int(t_hi.sum())
            if min(ns_lo, ns_hi, nt_lo, nt_hi) < 15:
                continue
            w_s = (s_hi.astype(np.float32) / ns_hi) - (s_lo.astype(np.float32) / ns_lo)
            w_t = (t_hi.astype(np.float32) / nt_hi) - (t_lo.astype(np.float32) / nt_lo)

            vs_lo = vs_f & (F_va_s[:, c] <= lo_s[c] + 1e-12)
            vs_hi = vs_f & (F_va_s[:, c] >= hi_s[c] - 1e-12)
            vt_lo = vt_f & (F_va_t[:, c] <= lo_t[c] + 1e-12)
            vt_hi = vt_f & (F_va_t[:, c] >= hi_t[c] - 1e-12)
            nvs_lo, nvs_hi, nvt_lo, nvt_hi = int(vs_lo.sum()), int(vs_hi.sum()), int(vt_lo.sum()), int(vt_hi.sum())
            if min(nvs_lo, nvs_hi, nvt_lo, nvt_hi) >= 5:
                w_vs = (vs_hi.astype(np.float32) / nvs_hi) - (vs_lo.astype(np.float32) / nvs_lo)
                w_vt = (vt_hi.astype(np.float32) / nvt_hi) - (vt_lo.astype(np.float32) / nvt_lo)
            else:
                w_vs, w_vt = None, None
            ws_list.append(w_s)
            wt_list.append(w_t)
            va_meta.append((w_vs, w_vt))

    if not ws_list:
        return (
            np.zeros((0, len(x_tr_s)), dtype=np.float32),
            np.zeros((0, len(y_tr_t)), dtype=np.float32),
            np.zeros((0, len(x_va_s)), dtype=np.float32),
            np.zeros((0, len(y_va_t)), dtype=np.float32),
        )
    W_s_all = np.stack(ws_list, axis=0)
    W_t_all = np.stack(wt_list, axis=0)
    shift_mat = (W_t_all @ y_tr_t[:, outcome_mask]) - (W_s_all @ x_tr_s[:, outcome_mask])
    scores = np.sqrt(np.mean(shift_mat ** 2, axis=1))
    top_idx = np.argsort(-scores)[:max_contrasts]

    ws_lr_tr = W_s_all[top_idx]
    wt_lr_tr = W_t_all[top_idx]
    va_kept = [va_meta[i] for i in top_idx if va_meta[i][0] is not None]
    if va_kept:
        ws_lr_va = np.stack([v[0] for v in va_kept], axis=0)
        wt_lr_va = np.stack([v[1] for v in va_kept], axis=0)
    else:
        ws_lr_va = np.zeros((0, len(x_va_s)), dtype=np.float32)
        wt_lr_va = np.zeros((0, len(y_va_t)), dtype=np.float32)
    return ws_lr_tr, wt_lr_tr, ws_lr_va, wt_lr_va
