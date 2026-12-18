from pathlib import Path
import numpy as np,pandas as pd,zipfile,io,json
R=Path(__file__).resolve().parents[2];O=R/'outputs/review_revision_20261215/checks'
prior=R/'outputs'
z=zipfile.ZipFile(prior/'zenodo_datasets_20261122/PSAPP.zip')
terms=(R/'spike_fixed_graph_sync_20261005/payload/resources/gene_sets/GO_BP.gmt').read_text().splitlines()
gs=set(next(x.split('\t')[2:] for x in terms if x.split('\t')[0]=='GOBP_ACTIN_FILAMENT_BASED_PROCESS'))
tg=set(pd.read_csv(prior/'spike_lrb_fig234_sync_20261203/figure4/PSAPP_Spike_tf_target_links.csv').target)
hit=sorted(x for x in tg if x.upper() in {g.upper() for g in gs});print(hit,flush=True)
assert len(hit)==10
folder=R/'DrugPerturb_S4_S5_State_data_addendum_20261001/S4'
mgs=json.loads((folder/'method_config.json').read_text())['marker_panels']['Microglia / macrophage']
assert not set(mgs)&set(hit)
markers=pd.read_csv(folder/'PSAPP/signature_scores.csv',index_col=0)
p={}
for role in ('source','target'):
    d=np.load(io.BytesIO(z.read('expression/5000/test.'+role+'.npz')))
    gl=d['genes'].tolist();t=d['x'][:,[gl.index(x) for x in hit]].mean(1,dtype=float)
    a=markers.loc[d['ids'].astype(str)]
    p[role]={'n':len(t),'score':float(t.mean()),'correlations':{k:float(np.corrcoef(t,a[k])[0,1]) for k in ['Microglia / macrophage','Neuron','Astrocyte','Oligodendrocyte']}}
p.update(actin_targets=hit,markers=mgs)
print(p);(O/'psapp.json').write_text(json.dumps(p,indent=2))
b=pd.read_csv('/Users/jasmine/Documents/GitHub/spike/benchmarks/tables/singlecell_vB_per_fold_tableS3.csv')
sel=b[(b.dataset=='Xenium_HumanBCC_PD1')&b.method.isin(['Spike','No-Graph'])]
sel.to_csv(O/'bcc_folds.csv',index=False)
print(sel[~sel.fold.str.startswith('F3')].groupby('method').response_direction_auroc.mean())
d=pd.read_csv(prior/'shh_interface_20261205/shh_program_zone_per_seed.csv')
d=d[(d.method=='Spike')&d.program.isin(json.loads((Path(__file__).parent/'inputs/programs.json').read_text()))]
d.to_csv(O/'shh_frozen.csv',index=False)
v=d.pivot(index=['program','seed'],columns='zone',values=['obs_delta','pred_delta'])
for key in ['obs_delta','pred_delta']:v[(key,'difference')]=v[key]['mix']-v[key]['human_core']
v.to_csv(O/'shh_contrasts.csv')
print(v.loc[:,[(key,i) for key in ['obs_delta','pred_delta'] for i in ['mix','difference']]].round(5).to_string())
