"""Exploratory animal-level reanalysis of observed MC38 biopsies. No inferred response labels."""
import numpy as np, pandas as pd, itertools,zipfile,sys,hashlib,io,json
from pathlib import Path
from scipy import sparse
from sklearn.neighbors import NearestNeighbors
HERE=Path(__file__).resolve().parent
arc=Path(sys.argv[1])/'MC38.zip';out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
with arc.open('rb') as fin:assert hashlib.file_digest(fin,'sha256').hexdigest()+'  MC38.zip' in (HERE/'SHA256SUMS.txt').read_text()
z=zipfile.ZipFile(arc);features=pd.read_csv(z.open('qc/probe_features.csv')).set_index('gene_id').symbol.str.upper()
samples=pd.read_csv(HERE/'samples.csv').query('dataset=="MC38"').set_index('accession_or_section')
# GSE284989 GSM8694501–506 are NR; 507–511 are R. Base protocol 512 excluded.
markers=dict(stroma='COL1A1 COL1A2 COL3A1 DCN LUM PDGFRA',immune='PTPRC CD3E LST1 CD68 CD74')
rows=[];per=[]
for j in range(1,5):
    for role in ['source','target']:
        a=np.load(io.BytesIO(z.read(f'F{j}/test.{role}.npz')))
        x=a['x'];sym=features.loc[a['genes']].tolist()
        def idx(g):
            assert sym.count(g)==1
            return sym.index(g)
        for sec in sorted(set(a['sections'])):
            ix=np.flatnonzero(a['sections']==sec);pts=a['coords'][ix];animal=np.unique(a['animals'][ix]).item()
            assert samples.loc[sec].animal_id==animal and samples.loc[sec].role==role
            i=int(sec[-3:]);label='R' if 507<=i<=511 else 'NR' if 501<=i<=506 else 'IgG'
            assert (label=='R')==(animal in ('m15','m16'))
            kn=NearestNeighbors(n_neighbors=21).fit(pts).kneighbors(pts,return_distance=False)
            nn=np.stack([v[v!=u][:20] for u,v in enumerate(kn)])
            w=sparse.csr_matrix((np.ones(nn.size),(np.arange(len(ix)).repeat(20),nn.ravel())),shape=(len(ix),)*2)
            w=w.maximum(w.T);w=sparse.diags(1/np.asarray(w.sum(1)).ravel())@w
            lig=x[ix,idx('FN1')];rec=x[ix,idx('SDC2')]
            values={'support':(w@lig)*rec,'reversed':(w@rec)*lig}
            for k,gs in markers.items():values[k]=x[ix][:,[idx(g) for g in gs.split()]].mean(1,dtype=float)
            per.append(dict(fold=j,animal=animal,section=sec,group=label,n=len(ix),**{k:v.mean() for k,v in values.items()}))
sec=pd.DataFrame(per);assert sec.section.nunique()==len(sec)==21
sec.to_csv(out/'mc38_sections.csv',index=False)
cols=['support','reversed','stroma','immune']
for (j,m,l),g in sec.groupby(['fold','animal','group']):
    rows.append(dict(fold=j,animal=m,group=l,n_sections=len(g),**{k:np.average(g[k],weights=g.n) for k in cols},equal_section=g.support.mean()))
df=pd.DataFrame(rows);assert df.animal.nunique()==len(df)==16
df.to_csv(out/'mc38_animals.csv',index=False)
shifts=[]
for j,g in df.groupby('fold'):
    diff=g[g.group!='IgG'][cols].mean()-g[g.group=='IgG'][cols].mean()
    shifts.append(diff.to_dict())
print(shifts)
np.testing.assert_allclose([r['support'] for r in shifts],[-1.0898,-1.3894,-3.5193,-2.5244],rtol=0,atol=5.1e-5)
t=df.loc[df.group!='IgG'].copy();r=t.group.eq('R').to_numpy()
assert sum(r)==2 and len(t)==8
def contrast(v,mask):return float(v[mask].mean()-v[~mask].mean())
def absolute_test(v):
    d=contrast(v,r);perm=[contrast(v,np.isin(np.arange(8),s)) for s in itertools.combinations(range(8),2)]
    return {'difference':d,'p_descriptive':sum(abs(z)>=abs(d)-1e-12 for z in perm)/28}
a=np.column_stack([np.ones(8),t.stroma,t.immune]);v=t.support.to_numpy()
res=v-a@np.linalg.lstsq(a,v,rcond=None)[0]
summary=dict(fold_deltas=shifts,markers=markers,group_means=t.groupby('group')[cols].mean().to_dict(),raw=absolute_test(v),residual=absolute_test(res),equal_sections=absolute_test(t.equal_section.to_numpy()),leave_one_out=[contrast(np.delete(v,i),np.delete(r,i)) for i in range(8)])
print(summary);(out/'mc38.json').write_text(json.dumps(summary,indent=2))
