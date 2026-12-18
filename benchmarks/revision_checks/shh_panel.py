"""Recalculate the three SHH program shifts from the deposited test expression and fixed spot predictions."""
from pathlib import Path
import hashlib,sys,json,io,zipfile
import numpy as np,pandas as pd
home=Path(__file__).resolve().parent
data=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
arc=data/'SHH.zip'
assert hashlib.sha256(arc.read_bytes()).hexdigest()+'  SHH.zip' in (home/'SHA256SUMS.txt').read_text()
z=zipfile.ZipFile(arc)
def obs(role):
    d=np.load(io.BytesIO(z.read('expression/5000/test.'+role+'.npz')))
    return pd.DataFrame(d['x'].astype(float),index=d['ids'].astype(str),columns=d['genes'].astype(str))
src,tgt=obs('source'),obs('target')
zone=pd.read_csv(home/'inputs/zones.csv',index_col=0).zone
pg=json.loads((home/'inputs/programs.json').read_text())
order=['human_core','human_rim','mix','mouse_border','mouse_distal']
rows=[]
for seed in [41,42,43]:
    f=home/'inputs'/f'SHH_fixed_{seed}.npz';d=np.load(f)
    pred=pd.DataFrame(d['x'].astype(float),index=d['ids'],columns=d['genes'])
    assert pred.index.equals(src.index) and src.columns.equals(tgt.columns)
    for k,n in zip(pg,[6,9,8,3,47,85],strict=True):
        selected=[x for x in src.columns if x.upper() in set(v.upper() for v in pg[k])]
        assert len(selected)==n and all(x in pred.columns for x in selected)
        def scores(frame):
            a=frame[selected].mean(1)
            return a.groupby(zone.reindex(a.index)).mean().loc[order]
        a,b,p=scores(src),scores(tgt),scores(pred)
        for group in order:rows.append(dict(seed=seed,program=k,zone=group,observed=b[group]-a[group],predicted=p[group]-a[group]))
df=pd.DataFrame(rows)
df.to_csv(out/'shh_fixed_shifts.csv',index=False)
summary=df.groupby(['program','zone'],sort=False)[['observed','predicted']].mean().reset_index()
summary['sq_error']=(summary.predicted-summary.observed)**2
rmse=summary.groupby('program').sq_error.mean().pow(.5)
print(rmse)
rmse.rename('rmse_5zone').to_csv(out/'shh_fixed_RMSE.csv')
for k,y in zip(pg,[.3344,.0330,.0256,.7540,.0344,.0553]):
    assert abs(rmse[k]-y)<.00005
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,3,figsize=(10.4,3.45),layout='constrained')
for ax,k,title in zip(axs,['Vo_Mitotic_E2F','Vo_SHH_Prog','Vo_NeuroDiff'],['Mitotic / E2F','SHH progenitor','Neuronal differentiation']):
    by=df[df.program==k].groupby('zone',sort=False)
    ax.axvspan(1.6,2.4,color='#F9EED9');ax.axhline(0,color='#9AACC1',lw=.8)
    ax.plot(by['observed'].mean().values,'o-',color='#232F47',label='Observed',lw=1.8,ms=5)
    ax.errorbar(range(5),by.predicted.mean().values,yerr=by.predicted.std().values,fmt='o-',color='#1275AF',label='Spike',capsize=3,lw=1.8,ms=5)
    ax.set_title(title,fontsize=12,fontweight='bold',pad=10)
    ax.set_xticks(range(5),['Core','Rim','Mix','Border','Distal']);ax.set_xlabel('Five-zone RMSE %.4f'%rmse[k],labelpad=10)
    ax.spines[['top','right']].set_visible(False)
axs[0].set_ylabel('Program shift (A1 − C1)');axs[2].legend(frameon=False,fontsize=9)
fig.savefig(out/'SHH-fixed.png',dpi=185)

