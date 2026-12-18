"""Run the two-stage fit from a processed split-42 Visium archive and fixed contrasts."""
from blocked import *
import json
def replay(job):
    data,folder,ds=job
    out=Path(folder);out.mkdir(exist_ok=True,parents=True)
    arc=Path(data)/(ds+'.zip')
    assert hashlib.sha256(arc.read_bytes()).hexdigest()+'  '+arc.name in (HERE/'SHA256SUMS.txt').read_text()
    ref=pd.read_csv(HERE/'inputs/reference.csv')
    ref=ref[ref.dataset==ds.replace('RHY_','brain_sleep')].set_index('seed')
    c=np.load(HERE/'inputs'/f'{ds}.npz')
    z=zipfile.ZipFile(arc);x={};f={};names={};genes=None
    meta=pd.read_csv(z.open('spots.csv')).set_index('spot_id')
    samples=pd.read_csv(HERE/'samples.csv');expected=samples[samples.dataset==ds]
    for s in SPLITS:
        for r in ROLES:
            m=np.load(io.BytesIO(z.read(f'expression/5000/{s}.{r}.npz')))
            a=m['x'].astype('float32');ids=m['ids'].astype(str);names[s,r]=ids
            if genes is None:genes=m['genes'].astype(str)
            np.testing.assert_array_equal(genes,m['genes'].astype(str))
            assert (meta.loc[ids,'split']==s).all() and (meta.loc[ids,'role']==r).all()
            x[s,r]=torch.from_numpy(a)
            if s=='test' and r=='target':continue
            g=np.load(io.BytesIO(z.read(f'graphs_5000/{s}.{r}.npz')))
            np.testing.assert_array_equal(g['ids'].astype(str),ids)
            f[s,r]=torch.from_numpy(compute_channel_flux_matrix(len(a),g['edge_index'],g['edge_attr'],int(c['nlr'])))
    for r in ROLES:
        assert sum(len(names[s,r]) for s in SPLITS)==int(expected[expected.role==r].spots.iloc[0])
    keys=[(s,r) for s in SPLITS[:2] for r in ROLES]
    base=[x[k] for k in keys]
    lr=build_flux_contrasts(*[a.numpy() for k in keys for a in (x[k],f[k])],genes,c['mask'])
    ex=[torch.from_numpy(a) for a in [c['mask']]+[c[s+str(i)] for s in SPLITS[:2] for i in range(2)]+list(lr)]
    rows=[];zones=[]
    for seed in (41,42,43):
        s1=model.fit_stage1(*base,seed)
        s2=model.fit_stage2(s1,*base,f['train','source'],f['validation','source'],*ex,seed=seed)
        with torch.no_grad():
            src=x['test','source'];tgt=x['test','target'];h,l=s1.encode_and_logit(src)
            pred,d=s2(l,h,f['test','source'])
            before=model.canonicalize_torch(l).double().mean(0).numpy()
            u=pred.double().mean(0).numpy(); y=tgt.double().mean(0).numpy();b=src.double().mean(0).numpy();v=np.abs(y-b)>1e-8
            auc=roc_auc_score(y[v]>b[v],(u-b)[v]);rmse=np.sqrt(np.mean((u-y)**2))
            rows.append(dict(dataset=ds,seed=seed,rmse=rmse,auc=auc,rmse_error=rmse-ref.loc[seed,'expression_rmse'],auc_error=auc-ref.loc[seed,'response_auc'],pre_max=d.double().mean(0).abs().max().item(),post_rms=np.sqrt(np.mean((u-before)**2)),post_max=abs(u-before).max()))
            if ds=='SHH':
                labels=pd.read_csv(HERE/'inputs/zones.csv').set_index('spot_id').zone
                a1=labels.reindex(names['test','target']).to_numpy();c1=labels.reindex(names['test','source']).to_numpy()
                for (pg,gs),ng in zip(json.loads((HERE/'inputs/programs.json').read_text()).items(),[6,9,8,3,47,85],strict=True):
                    idx=np.isin(np.char.upper(genes),[t.upper() for t in gs]);assert idx.sum()==ng,(pg,idx.sum(),ng)
                    for zone in ['human_core','human_rim','mix','mouse_border','mouse_distal']:
                        def avg(t,m):return t.numpy()[m==zone][:,idx].mean(dtype=float)
                        zero=avg(src,c1)
                        zones.append(dict(program=pg,zone=zone,seed=seed,observed=avg(tgt,a1)-zero,predicted=avg(pred,c1)-zero))
        print(ds,seed,rows[-1],flush=True)
    pd.DataFrame(rows).to_csv(out/f'{ds}_replay.csv',index=False)
    if zones:
        pd.DataFrame(zones).to_csv(out/'SHH_zones.csv',index=False)
        draw(out)
def draw(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    df=pd.read_csv(out/'SHH_zones.csv')
    fig,ax=plt.subplots(1,3,figsize=(10,3.5),sharex=True,layout='constrained')
    for a,k,t in zip(ax,['Vo_Mitotic_E2F','Vo_SHH_Prog','Vo_NeuroDiff'],['Mitotic / E2F','SHH progenitor','Neuronal differentiation']):
        v=df[df.program==k].groupby('zone',sort=False);y=v['observed'].mean().values;p=v.predicted.mean().values
        a.axvspan(1.6,2.4,color='#F9EED9');a.axhline(0,lw=.7,color='#8C95A5')
        a.plot(y,'o-',color='#20283B',label='Observed');a.errorbar(range(5),p,yerr=v.predicted.std(),fmt='o-',color='#1468A1',label='Spike',capsize=3)
        a.set_xticks(range(5),['Core','Rim','Mix','Border','Distal']);a.set_title(t);a.spines[['top','right']].set_visible(False)
        a.set_xlabel('Five-zone RMSE %.4f'%np.sqrt(np.mean((p-y)**2)))
    ax[0].set_ylabel('Program shift (A1 − C1)');ax[2].legend(frameon=False,fontsize=9)
    fig.savefig(out/'SHH-replay.png',dpi=180)
if __name__=='__main__':
    jobs=[(sys.argv[1],sys.argv[2],d) for d in (['SHH'] if len(sys.argv)<4 else ['SHH']+DS[:-1])]
    with ProcessPoolExecutor(2) as pool:list(pool.map(replay,jobs))
