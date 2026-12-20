"""Cross-check numerical inputs, keep evaluation and data-dependent illustrations separate."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, hypergeom
from study_data import (CURRENT, SEEDS, VISIUM, SYNC, population, mc38_folds, require)
from perturb.salience import normalize_salience


def training_pairs(x, catalog):
    """Rank distinct ligands and receptors using only training target absolute covariance."""
    genes = {g.upper(): g for g in x.columns}
    require(len(genes) == len(x.columns), 'Case collision in panel')
    available = sorted((l,r) for l,r in catalog if l in genes and r in genes and l != r)
    cols = x.columns.get_indexer
    a = cols([genes[l] for l,r in available])
    b = cols([genes[r] for l,r in available])
    arr = x.to_numpy(dtype=float, copy=True)
    arr -= arr.mean(0)
    std = arr.std(0)
    rows = []
    for first in range(0, len(a), 256):
        block = slice(first, first+256)
        cov = np.einsum('ij,ij->j', arr[:,a[block]], arr[:,b[block]])/len(x)
        for ix, v in enumerate(cov, first):
            if min(std[a[ix]],std[b[ix]]) > 1e-10:
                rows.append((abs(v),*available[ix]))
    top = sorted(rows, key=lambda r:(-r[0],r[1],r[2]))[:10]
    require(len(top) == 10, 'Insufficient LR pairs')
    return [(genes[l],genes[r],score) for score,l,r in top]


def lr_check(root, charts, out):
    prior = pd.read_csv(root/'configs/lib/CellNEST_database.csv')
    catalog = set(zip(prior.Ligand.str.upper(), prior.Receptor.str.upper()))
    rows = []
    for ds in VISIUM:
        chosen = training_pairs(population(root, ds, 'train', 'target'), catalog)
        src = population(root,ds,'test','source')
        obs = population(root,ds,'test','target')
        preds = []
        for seed in SEEDS:
            with np.load(root/CURRENT/ds/f'seed_{seed}_pred.npz',allow_pickle=False) as p:
                require(np.array_equal(src.columns, p['genes']) and np.array_equal(src.index, p['obs_names']),
                        f'Unaligned predictions for {ds} seed {seed}')
                preds.append(pd.DataFrame(p['X'],columns=src.columns))
        for l,r,score in chosen:
            def corr(q):
                a,b = q[l].to_numpy(float), q[r].to_numpy(float)
                if min(a.std(),b.std()) <= 1e-10:
                    return np.nan
                return np.corrcoef(a,b)[0,1]
            vals = [corr(x) for x in preds]
            rows.append([ds,l.upper()+'–'+r.upper(),score,corr(obs),*vals,np.mean(vals),np.std(vals,ddof=1)])
        if ds in ('WT','brain_sleep4','SHH'):
            with np.load(charts/'inputs'/f'S18_{ds}.npz',allow_pickle=False) as ref:
                names = ref['genes']
                require(len(names)==len(set(names))==len(ref['labels']), 'S18 modules misaligned')
                np.testing.assert_allclose(obs[names].values, ref['obs'], atol=1e-7,rtol=0)
                np.testing.assert_allclose(np.mean([q[names].values for q in preds],axis=0),
                                           ref['pred'],atol=1e-6,rtol=0)
    pts = pd.DataFrame(rows, columns=['dataset','pair','train_abs_cov','obs','s41','s42','s43','pred','sd'])
    old = pd.read_csv(charts/'checks/S7_points.csv')
    def report(ds):
        full = pts[pts.dataset==ds]
        u = full.dropna()
        return dict(dataset=ds, selected=len(full), evaluable=len(u),
                    overlap_previous=len(set(full.pair) & set(old[old.dataset==ds].pair)),
                    r=u.obs.corr(u.pred), mae=(u.pred - u.obs).abs().mean(), zero_mae=u.obs.abs().mean())
    summary = pd.DataFrame([report(ds) for ds in VISIUM])
    pts.to_csv(out/'S7_train_selected_pairs.csv',index=False)
    summary.to_csv(out/'S7_train_summary.csv',index=False)
    return pts,summary


def sensitivity(charts, out):
    runs = pd.read_csv(charts/'checks/sweep_per_seed.csv').query('panel == "S11"')
    keys = ['dataset','percentile','k']
    settings = [(90,20),(95,20),(98,20),(99,20),(98,10),(98,30)]
    expected = {(d,q,k,s) for d in VISIUM for q,k in settings for s in SEEDS}
    require(len(runs)==len(expected) and set(map(tuple, runs[keys+['seed']].values)) == expected
            and (runs.model=='Spike-LRB').all() and (runs.split==42).all(), 'Invalid S11 coverage or model')
    metrics = ['expression_rmse','neighborhood_rmse','edges','expression_r','isolated_spots_percent','direction_auc']
    require(np.isfinite(runs[metrics]).all().all(), 'Invalid S11 metric')
    avg = runs.groupby(keys)[metrics].mean().sort_index()
    saved = pd.read_csv(charts/'inputs/graph_sweep.csv').set_index(keys).sort_index()
    pd.testing.assert_frame_equal(avg, saved[metrics],check_dtype=False,atol=1e-10,rtol=0)
    s = avg.groupby(level=[1,2]).mean()
    s.to_csv(out/'S11_means.csv')
    return s,avg.reset_index()


def check_auxiliary(root, charts, out):
    checks = charts/'checks'
    # Panel-size series. A missing scGen observation does not affect the Spike checks.
    fitted = pd.read_csv(checks/'LRB_recalculation.csv')
    require(len(fitted)==84 and set(map(tuple,fitted[['dataset','genes','seed']].values))
            == {(ds,g,s) for ds in VISIUM for g in [1000,2000,5000,10000] for s in SEEDS}
            and (fitted.method=='Spike-LRB').all() and (fitted.split_seed==42).all(), 'Tier coverage')
    q = fitted.groupby(['dataset','genes'])[['response_r','expression_r','expression_rmse']].mean()
    baseline = pd.read_csv(root/SYNC/'figure2/benchmark_all_methods_by_dataset.csv')
    ref = baseline[baseline.method=='Spike'].set_index('dataset').sort_index()
    np.testing.assert_allclose(q.xs(5000,level='genes'),ref[q.columns],rtol=0,atol=1e-6)
    for fn, col in [('S6_points','value'),('S9_series','mean')]:
        z = pd.read_csv(checks/(fn+'.csv')).query("method=='Spike'")
        t = z.pivot(index=['dataset','genes'],columns='metric',values=col)
        pd.testing.assert_frame_equal(q,t[q.columns],check_names=False,atol=1e-8,rtol=0)
    s15,s16 = [pd.read_csv(checks/f) for f in ['S15_edges.csv','S16_top50.csv']]
    for ds in VISIUM:
        e = pd.read_csv(root/'outputs/full_unification_20261206/salience_edges'/f'{ds}_edges_lrb.csv.gz')
        if 'raw_salience' in e:
            np.testing.assert_allclose(normalize_salience(e.raw_salience,e.target_id),e.attention,
                                       atol=2e-6,rtol=0)
        keys = ['ligand','receptor']
        pairs = e.groupby(keys).attention.mean().nlargest(50)
        sel = s16[s16.dataset==ds].set_index(keys)
        require(set(sel.index)==set(pairs.index) and len(sel)==50, f'S16 ranking {ds}')
        np.testing.assert_allclose(sel.loc[pairs.index,'mean'],pairs,atol=1e-7,rtol=0)
        v = s15[s15.dataset==ds]
        if ds != 'PSAPP':
            require(len(v[keys].drop_duplicates())==1,'S15 pair')
            l,r = v[keys].iloc[0]
            top = e[(e.ligand==l)&(e.receptor==r)].nlargest(200,'attention')
            require(set(zip(top.source_id,top.target_id))==set(zip(v.source_id,v.target_id)), f'S15 {ds}')
    # Recheck both enrichment backgrounds, the listed bubbles and the displayed cascade weights.
    terms = pd.read_csv(charts/'inputs/S18_enrichment.csv.gz')
    for _,group in terms.groupby(['dataset','background']):
        p = hypergeom.sf(group.k-1,group.N,group.K,group.n)
        np.testing.assert_allclose(p,group.p,atol=1e-12)
        np.testing.assert_allclose(false_discovery_control(p),group.q,atol=1e-12)
    bubbles = pd.read_csv(checks/'S19_bubbles.csv')
    cascades = pd.read_csv(checks/'S20_edges.csv')
    for name, keys, view, columns in [
            ('S19_support',['receptor','tf'],bubbles,['mean','size']),
            ('S20_receptor_tf',['receptor','tf'],cascades[cascades.stage==0],['value']),
            ('S20_tf_target',['tf','target'],cascades[cascades.stage==1],['value'])]:
        v = view.rename(columns=dict(zip(['source','destination'],keys)))
        ix = ['dataset',*keys]
        ref = pd.read_csv(charts/'inputs'/(name+'.csv')).set_index(ix)
        require(set(v.dataset)==set(VISIUM) and ref.index.is_unique, name)
        subset = v.set_index(ix)
        np.testing.assert_allclose(subset[columns],ref.loc[subset.index,columns],atol=1e-10)
    folds = mc38_folds(root)
    saved = pd.read_csv(checks/'MC38_crosscheck.csv')
    keys = ['fold','key']
    np.testing.assert_allclose(folds.set_index(keys)[['predicted','observed']].sort_index(),
                               saved.set_index(keys)[['predicted','observed']].sort_index(),atol=5.1e-5,rtol=0)
    folds.to_csv(out/'MC38_current.csv',index=False)
    v = pd.read_csv(root/'outputs/spike_lrb_vB_manuscript_sync_20261204/exp2b_vB_stratified.csv')
    m = v[v.dataset=='MERFISH_MouseBrain_LPS'].pivot(index='fold',columns='method',
                                                      values='train_high_gamma_contrast_rmse')
    require(len(m)==3 and m[['Spike','No-Graph']].notna().all().all(),'Incomplete donor folds')
    m.to_csv(out/'MERFISH_top_quartile.csv')
    return m


def render_s7(points, summary, directory, export_axes=None):
    """Plot the training-selected pairs. Undefined correlations stay explicitly missing."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from nb_drawio_utils import apply_nature_style
    apply_nature_style()
    labels = [f"RHY {j}" for j in range(1,5)] + ["WT","SHH","PSAPP"]
    fig, axes = plt.subplots(2,4,figsize=(8.5,4.65),layout='constrained')
    for i,(dataset,name,ax) in enumerate(zip(VISIUM,labels,axes.flat)):
        x = points[points.dataset == dataset].dropna()
        row = summary[summary.dataset == dataset].iloc[0]
        lim = np.ceil(10*max(.2,abs(x.obs).max(),(abs(x.pred)+x.sd).max()))/10
        ax.plot([-lim,lim],[-lim,lim],ls='--',lw=.8,color='#9BA6B1')
        ax.errorbar(x.obs,x.pred,yerr=x.sd,fmt='o',ms=4,elinewidth=.65,capsize=1.5,
                    color='#3177A5',mfc='#C4DDF0',mew=.75)
        ax.set(xlim=(-lim,lim),ylim=(-lim,lim))
        ax.set_box_aspect(1)
        for axis in [ax.xaxis,ax.yaxis]:
            axis.set_major_locator(MaxNLocator(nbins=4,symmetric=True))
        ax.set_title(f'{name}   r = {row.r:.2f}   n = {row.evaluable}',fontsize=8)
        if i in (0,4):
            ax.set_ylabel('Predicted correlation')
        if i in (3,4,5,6):
            ax.set_xlabel('Observed correlation')
    ax=axes.flat[-1]
    y=np.arange(len(labels))
    ax.barh(y-.17, summary.mae, height=.32, color='#518CB6',label='Spike')
    ax.barh(y+.17, summary.zero_mae, height=.32, color='#C1C8CD',label='Zero')
    ax.set_yticks(y,labels)
    ax.invert_yaxis()
    ax.set_xlabel('Mean absolute error')
    ax.legend(ncol=2,loc='lower left',bbox_to_anchor=(0,1.00),frameon=False)
    ax.set_box_aspect(1)
    for i,ax in enumerate(axes.flat):
        ax.spines[['right','top']].set_visible(False)
        ax.text(-.21,1.08,chr(97+i),transform=ax.transAxes,fontsize=10,weight='bold')
    for ext in ['pdf','png']:
        metadata = {'CreationDate': None, 'ModDate': None} if ext == 'pdf' else None
        fig.savefig(directory/f'FigureS07.{ext}',dpi=350,bbox_inches='tight',metadata=metadata)
    if export_axes is not None:
        export_axes(fig, axes)
    plt.close(fig)


def audit(root, charts, out):
    from hashlib import sha256
    out.mkdir(exist_ok=True, parents=True)
    hashes = pd.read_csv(charts/'checks/clean_inputs.csv').set_index('input')
    files = ['S18_SHH.npz','S18_WT.npz','S18_brain_sleep4.npz','S18_enrichment.csv.gz',
             'S19_support.csv','S20_receptor_tf.csv','S20_tf_target.csv','graph_sweep.csv']
    for name in files:
        key = sha256((charts/'inputs'/name).read_bytes()).hexdigest()
        require(key == hashes.loc[name,'clean_sha256'] == hashes.loc[name,'delivered_sha256'],
                f'Mismatched supplementary input {name}')
    means, individual = sensitivity(charts, out)
    individual.to_csv(out/'S11_dataset_means.csv',index=False)
    donors = check_auxiliary(root, charts, out)
    pts, summary = lr_check(root, charts, out)
    render_s7(pts,summary,out)
    return means, donors, summary
