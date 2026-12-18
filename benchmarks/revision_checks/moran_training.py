"""Project adapter: LR eligibility from training source only. Reuse current held-out evaluation profiles."""
import sys,io,zipfile,types,importlib.util
import numpy as np,pandas as pd
from pathlib import Path
import scipy.sparse as sp,anndata as ad
if not hasattr(sp.spmatrix,'A'):sp.spmatrix.A=property(lambda x:x.toarray())
R=Path(__file__).resolve().parents[2];O=R/'outputs/review_revision_20261215/checks'
sys.path.insert(0,str(R/'outputs/wt_psapp_figure_update_20261110/runtime/deps'))
pkg=types.ModuleType('spatialdm');pkg.__path__=[str(R/'experiments/partial_fixes_group2_20261214/vendor/spatialdm')];sys.modules['spatialdm']=pkg
import spatialdm.main as dm
old=R/'outputs/partial_fixes_group2_20261214/moran'
rows=[]
for ds in ['SHH','brain_sleep1','brain_sleep2','brain_sleep3','brain_sleep4','WT','PSAPP']:
    z=zipfile.ZipFile(R/('outputs/zenodo_datasets_20261122/'+ds.replace('brain_sleep','RHY_')+'.zip'))
    obs=pd.read_csv(R/f'DrugPerturb_S4_S5_State_data_addendum_20261001/S4/{ds}/observations.csv').set_index('spot_id')
    def profile(s):
        d=np.load(io.BytesIO(z.read(f'expression/5000/{s}.source.npz')))
        a=ad.AnnData(d['x'].astype('float32'),obs=obs.loc[d['ids'].astype(str)].copy(),var=pd.DataFrame(index=d['genes'].astype(str)))
        a.obsm['spatial']=a.obs[['array_row','array_col']].to_numpy()
        dm.weight_matrix(a,l=1.2,cutoff=0.2,single_cell=False)
        dm.extract_lr(a,'mouse',min_cell=3,datahost='package');dm.spatialdm_global(a,method='z-score',nproc=1)
        return pd.Series(np.asarray(a.uns['global_I']),index=a.uns['global_res'].index)
    train=profile('train')
    idx=train[train>=train.quantile(.75)].index
    train.to_csv(O/f'{ds}_train_moran.csv')
    def read(p):return pd.read_csv(p,index_col=0).iloc[:,0]
    tgt=read(R/f'outputs/manuscript_downstream_update_20261113/server_evidence/downstream/scgen_native_5k_moran/{ds}/target_moran.csv')
    src=read(old/f'{ds}_Identity_0.csv')
    test=profile('test');assert set(src.index)==set(test.index)
    e=np.max(np.abs(test.loc[src.index]-src));print(ds,len(idx),e,flush=True)
    assert e<1e-4
    for m in ['Spike','Mean-shift','Identity','State','CellOT','scGen','scGPT']:
        for seed in ([0] if m in ['Mean-shift','Identity'] else [41,42,43]):
            pred=read(old/f'{ds}_{m}_{seed}.csv')
            y,b,p=[a.reindex(idx).fillna(0).to_numpy() for a in [tgt,src,pred]]
            rows.append(dict(dataset=ds,method=m,seed=seed,pairs=len(idx),absent_target=len(idx.difference(tgt.index)),r=np.corrcoef(y,p)[0,1],change=np.corrcoef(y-b,p-b)[0,1] if np.std(p-b)>0 else np.nan,replay_max=e))
    pd.DataFrame(rows).to_csv(O/'moran_train_pairs.csv',index=False)
print(pd.DataFrame(rows).groupby(['dataset','method']).mean().groupby('method').mean().to_string())
