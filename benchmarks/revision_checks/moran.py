"""Rank on training source, score held-out profiles. Reproduce cached test statistics with frozen matrices."""
import sys,io,zipfile,types
from pathlib import Path
import numpy as np,pandas as pd,scipy.sparse as sp
R=Path(__file__).resolve().parents[2];O=R/'outputs/review_revision_20261215/checks'
V=R/'experiments/partial_fixes_group2_20261214/vendor/spatialdm'
sys.path.insert(0,str(V))
from stats import rbfweight
lrdir=V/'datasets/LR_data'
it=pd.read_csv(lrdir/'mouse-interaction_input_CellChatDB.csv.gz',index_col=0).sort_values('annotation')
cm=pd.read_csv(lrdir/'mouse-complex_input_CellChatDB.csv',index_col=0)
comp={r[0]:[a for a in r[1:] if pd.notna(a)] for r in cm.itertuples(name=None)}
old=R/'outputs/partial_fixes_group2_20261214/moran'
rows=[]
for ds in ['SHH','brain_sleep1','brain_sleep2','brain_sleep3','brain_sleep4','WT','PSAPP']:
    z=zipfile.ZipFile(R/('outputs/zenodo_datasets_20261122/'+ds.replace('brain_sleep','RHY_')+'.zip'))
    obs=pd.read_csv(R/f'DrugPerturb_S4_S5_State_data_addendum_20261001/S4/{ds}/observations.csv').set_index('spot_id')
    fd=R/f'outputs/manuscript_downstream_update_20261113/server_evidence/downstream/scgen_native_5k_moran/{ds}'
    def profile(s):
        d=np.load(io.BytesIO(z.read(f'expression/5000/{s}.source.npz')))
        ids=d['ids'].astype(str);x=d['x'].astype('float32');gi={v:i for i,v in enumerate(d['genes'].astype(str))}
        xy=obs.loc[ids,['array_row','array_col']].to_numpy()
        if s=='train':
            w,n=rbfweight(xy,l=1.2,cutoff=0.2,single_cell=False)
        else:
            lookup=pd.read_csv(fd/'source_coordinates.csv',index_col=0)
            ii=lookup.index.get_indexer(ids);assert ii.min()>=0
            np.testing.assert_array_equal(xy,lookup.loc[ids,['array_row','array_col']].to_numpy())
            w,n=[sp.load_npz(fd/f'source_{k}.npz').tocsr()[ii,:][:,ii] for k in ['weight','nearest_neighbors']]
        vals={}
        def expr(key):
            if key not in vals:
                cols=[gi[t] for t in comp.get(key,[key]) if t in gi]
                u=None if not cols else x[:,cols].mean(axis=1)
                vals[key]=None if u is None or np.sum(u>0)<3 else (u.astype(float) if len(cols)==1 else u)
            return vals[key]
        ids=[];L=[];B=[];short=0
        for k,l,r,an in it[['ligand','receptor','annotation']].itertuples(name=None):
            a=expr(l);b=expr(r)
            if a is None or b is None:continue
            ids.append(k);L.append(a);B.append(b);short+=int(an!='Secreted Signaling')
        def norm(arr):
            a=np.asarray(arr).T;a=a-a.mean(0);return a/np.sqrt((a*a).sum(0))
        A=norm(L);C=norm(B);k=short
        return pd.Series(np.concatenate([((n@A[:,:k])*C[:,:k]).sum(0),((w@A[:,k:])*C[:,k:]).sum(0)]),index=ids)
    train=profile('train')
    if ds=='SHH':
        orig=pd.read_csv(O/'SHH_train_moran.csv',index_col=0).iloc[:,0]
        np.testing.assert_allclose(train.reindex(orig.index),orig,rtol=0,atol=1e-6)
    idx=train[train>=train.quantile(.75)].index
    train.to_csv(O/f'{ds}_eligibility.csv')
    def read(p):return pd.read_csv(p,index_col=0).iloc[:,0]
    tgt=read(fd/'target_moran.csv');src=read(old/f'{ds}_Identity_0.csv')
    test=profile('test');assert set(src.index)==set(test.index)
    e=np.max(np.abs(test.loc[src.index]-src));print(ds,len(idx),e,flush=True)
    assert e<1e-4
    for m in ['Spike','Mean-shift','Identity','State','CellOT','scGen','scGPT']:
        for seed in ([0] if m in ('Mean-shift','Identity') else [41,42,43]):
            pred=read(old/f'{ds}_{m}_{seed}.csv')
            y,b,p=[a.reindex(idx).fillna(0).to_numpy() for a in [tgt,src,pred]]
            rows.append(dict(dataset=ds,method=m,seed=seed,pairs=len(idx),absent_target=len(idx.difference(tgt.index)),r=np.corrcoef(y,p)[0,1],change=np.corrcoef(y-b,p-b)[0,1] if np.std(p-b)>0 else np.nan,replay_max=e))
    pd.DataFrame(rows).to_csv(O/'moran_train_pairs.csv',index=False)
print(pd.DataFrame(rows).groupby(['dataset','method']).mean().groupby('method').mean().to_string())
