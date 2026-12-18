"""Recompute the spatial sensitivity analysis from processed archives. See protocol.md."""
import os,sys,hashlib,zipfile,io,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
for var in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']: os.environ[var]='1'
import numpy as np,pandas as pd,torch
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score
import spike_lrb as model
HERE=Path(__file__).resolve().parent
ROLES=['source','target']
SPLITS=['train','validation','test']
DS=['RHY_1','RHY_2','RHY_3','RHY_4','WT','PSAPP','SHH']
torch.set_num_threads(1)
def assign(xy):
    tree = cKDTree(xy)
    distances = tree.query(xy,k=21)[0]
    assert np.all(distances[:,1]>0)
    spacing = np.median(distances[:,1])
    radius = np.median(distances[:,-1])
    conn = tree.sparse_distance_matrix(tree,1.55*spacing,output_type='coo_matrix').tocsr()
    _,labels = connected_components(conn)
    component = np.flatnonzero(labels==np.bincount(labels).argmax())
    center = component[np.argmin(np.linalg.norm(xy[component]-np.median(xy[component],axis=0),axis=1))]
    def grow(seed,count,allowed):
        subset = np.flatnonzero(allowed)
        distance = dijkstra(conn[subset][:,subset],indices=np.flatnonzero(subset==seed)[0])
        order = np.argsort(distance,kind='stable')[:count]
        assert np.isfinite(distance[order]).all() and len(order)==count
        return subset[order]
    core = grow(center,round(.2*len(xy)),np.ones(len(xy),bool))
    to_core = cKDTree(xy[core]).query(xy)[0]
    allowed = to_core>radius
    idx = np.flatnonzero(allowed)
    _,group = connected_components(conn[idx][:,idx])
    sizes = np.bincount(group)
    eligible = idx[sizes[group]>=round(.1*len(xy))]
    val = grow(eligible[to_core[eligible].argmax()],round(.1*len(xy)),allowed)
    to_val = cKDTree(xy[val]).query(xy)[0]
    train = np.flatnonzero((to_core>radius)&(to_val>radius))
    rng = np.random.default_rng(42)
    reserve,test = np.array_split(rng.permutation(core),2)
    eligible_reserve = reserve[to_val[reserve]>radius]
    assert len(reserve)==len(eligible_reserve) and len(train)>len(reserve)
    blocked = np.full(len(xy),'unused',dtype='<U12')
    blocked[train]='train'; blocked[val]='validation'; blocked[test]='test'
    seen = blocked.copy()
    seen[rng.choice(train,len(reserve),replace=False)]='unused'
    seen[reserve]='train'
    return pd.DataFrame(dict(exposed=seen,buffered=blocked,test_core=np.isin(np.arange(len(xy)),core),
                             distance_test_core=to_core,distance_validation=to_val,buffer_width=radius))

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


def loadzip(data,ds):
    arc=Path(data)/(ds+'.zip')
    assert hashlib.sha256(arc.read_bytes()).hexdigest()+'  '+arc.name in (HERE/'SHA256SUMS.txt').read_text()
    with zipfile.ZipFile(arc) as z:
        spots=pd.read_csv(z.open('spots.csv')).set_index('spot_id',verify_integrity=True)
        vocab=pd.read_csv(z.open('graphs_5000/lr_identity_order.csv'))
        np.testing.assert_array_equal(vocab.lr_id,np.arange(len(vocab)))
        pairs=list(zip(vocab.ligand,vocab.receptor))
        parts=[]; genes=None; matrices_all={}
        for role in ROLES:
            matrices=[]; names=[]
            for s in SPLITS:
                with np.load(io.BytesIO(z.read(f'expression/5000/{s}.{role}.npz'))) as a:
                    matrices.append(a['x'].astype(np.float32)); names.extend(a['ids'].astype(str))
                    if genes is None: genes=a['genes'].astype(str)
                    np.testing.assert_array_equal(genes,a['genes'].astype(str))
            idx=np.argsort(names); names=np.array(names)[idx]
            frame=spots.loc[names,['role','condition','sample','x','y']].copy()
            assert (frame.role==role).all() and len(names)==len(set(names))
            layout=assign(frame[['x','y']].to_numpy())
            layout.index=frame.index
            assert all((layout.buffered==s).equals(layout.exposed==s) for s in ('validation','test'))
            b=layout.buffered=='train'
            assert b.sum()==(layout.exposed=='train').sum() and (layout.distance_test_core[b]>layout.buffer_width[b]).all()
            parts.append(frame.join(layout))
            matrices_all[role]=np.concatenate(matrices)[idx]
    return pd.concat(parts),genes,pairs,matrices_all

def run(job):
    data,out,ds,arm=job
    out=Path(out)
    frame,genes,pairs,mat=loadzip(data,ds)
    if arm=='buffered':frame.to_csv(out/f'{ds}_geometry.csv')
    x={};f={};inputs={};ten=torch.from_numpy
    for role in ROLES:
        meta=frame[frame.role==role]
        for s in SPLITS:
            take=meta[arm].eq(s)
            xy=meta.loc[take,['x','y']].to_numpy()
            a=mat[role][take.to_numpy()]
            x[s,role]=ten(a)
            if s!='test':inputs[s,role]=(a,xy)
            if s=='test' and role=='target':continue
            ei,ea=rebuild(a,xy,pairs,genes,98,20)
            f[s,role]=ten(compute_channel_flux_matrix(len(a),ei,ea,len(pairs)))
    c=make_contrasts(inputs,genes)
    keys=[(s,r) for s in SPLITS[:2] for r in ROLES]
    base=[x[k] for k in keys]
    lr=build_flux_contrasts(*[v.numpy() for k in keys for v in (x[k],f[k])],genes,c['mask'])
    extra=[ten(c['mask'])]+[ten(c[s+'_'+r]) for s,r in keys]+[ten(a) for a in lr]
    models=[]
    for seed in (41,42,43):
        s1=model.fit_stage1(*base,seed)
        ms=[model.fit_stage2(s1,*base,*([f['train','source'],f['validation','source']] if full else [None,None]),*extra,seed=seed,include_lr_branch=full) for full in (True,False)]
        models.append((seed,s1,*ms))
    test=x['test','source'];y=x['test','target'].double().mean(0).numpy()
    src=test.double().mean(0).numpy();v=np.abs(y-src)>1e-8
    rows=[]
    def score(method,seed,p,d=None,b=None):
        u=p.double().mean(0).numpy()
        rows.append(dict(dataset=ds,arm=arm,method=method,seed=seed,rmse=np.sqrt(np.mean((u-y)**2)),auc=roc_auc_score(y[v]>src[v],(u-src)[v]),n_test=len(test),n_train=len(base[0]),pre_max=0 if d is None else d.double().mean(0).abs().max().item(),post_rms=0 if b is None else np.sqrt(np.mean((u-b)**2))))
    with torch.no_grad():
        score('Identity',0,test)
        score('Mean-shift',0,model.canonicalize_torch(test+(base[1].mean(0)-base[0].mean(0))))
        for seed,s1,full,ng in models:
            h,l=s1.encode_and_logit(test);p1=model.canonicalize_torch(l)
            score('Non-spatial',seed,p1)
            for name,net,flux in [('Spike',full,f['test','source']),('No-graph',ng,None)]:
                pred,d=net(l,h,flux)
                score(name,seed,pred,d,p1.double().mean(0).numpy())
    df=pd.DataFrame(rows); assert np.isfinite(df[['rmse','auc']]).all().all()
    df.to_csv(out/f'{ds}_{arm}_scores.csv',index=False)
    print(ds,arm,time.ctime(),flush=True)
if __name__=='__main__':
    data,out=sys.argv[1:3];Path(out).mkdir(exist_ok=True,parents=True)
    jobs=[(data,out,d,a) for d in DS for a in ('buffered','exposed')]
    with ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv)>3 else 2) as pool:
        list(pool.map(run,jobs))
