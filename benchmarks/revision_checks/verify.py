"""Independent checks on paired designs, cohort summaries and normalization drift."""
from pathlib import Path
import csv,json,statistics as st,math,sys,hashlib,zipfile,io
from itertools import combinations
P=Path(__file__).resolve().parents[2]
O=P/'outputs/review_revision_20261215'
def read(f):
    with f.open() as stream:return list(csv.DictReader(stream))
def emit(f,rows):
    with (O/f).open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def avg(q,k):return st.mean(float(a[k]) for a in q)
def close(x,y,t=1e-8):assert abs(x-y)<t,(x,y)
DS=['RHY_1','RHY_2','RHY_3','RHY_4','WT','PSAPP','SHH']
arms=['buffered','exposed']
methods=['Spike','No-graph','Non-spatial','Mean-shift','Identity']
def verify_static():
    A=read(O/'checks/mc38_animals.csv')
    t=[a for a in A if a['group']!='IgG']
    assert len(t)==8 and all((a['group']=='R')==(int(a['n_sections'])>1) for a in t)
    a=sorted([float(x['support']) for x in t])
    avgdiff=[abs((sum(a)-sum(pair))/6-sum(pair)/2) for pair in combinations(a,2)]
    close(max(avgdiff),3.2544209271)
    assert max(avgdiff)==avgdiff[0] and avgdiff.count(max(avgdiff))==1
    b=read(O/'checks/bcc_folds.csv')
    close(avg([v for v in b if v['method']=='Spike' and not v['fold'].startswith('F3')],'response_direction_auroc'),.7348,.00005)
    v=read(O/'checks/moran_train_pairs.csv')
    assert len(v)==119 and max(float(a['replay_max']) for a in v)<1e-8
    close(avg([a for a in v if a['method']=='Spike'],'r'),.9609,.00005)
    e=read(P/'outputs/partial_fixes_group2_20261214/e_region_per_seed.csv')
    for m,k in [('Spike',.1228),('Mean-shift',.0966),('Identity',.1201)]:
        close(avg([a for a in e if a['method']==m],'region_change_rmse'),k,.00005)
    emit('checks/group_shifts.csv',e)
    v=read(O/'checks/shh_frozen.csv')
    assert len(v)==90
    for seed in ['41','42','43']:
        for pg in ('Vo_NeuroDiff','Vo_Mitotic_E2F','Vo_SHH_Prog'):
            by={a['zone']:a for a in v if a['program']==pg and a['seed']==seed}
            obs,pred=[float(by['mix'][k]) for k in ['obs_delta','pred_delta']]
            if pg=='Vo_NeuroDiff':assert obs>0>pred
            if pg=='Vo_Mitotic_E2F':assert obs>float(by['human_core']['obs_delta']) and pred<float(by['human_core']['pred_delta'])
            if pg=='Vo_SHH_Prog':assert obs<float(by['human_core']['obs_delta']) and pred<float(by['human_core']['pred_delta'])
    print('MC38, BCC, Moran, group shifts, SHH fixed seeds checked')
def check_geometry(ds):
    t=read(O/f'blocked/{ds}_geometry.csv')
    ref=read(P/f'outputs/spatial_holdout_20261123/{ds}/spots.csv')
    assert [(a['spot_id'],a['role'],a['buffered'],a['exposed']) for a in t]==[(a['spot_id'],a['role'],a['buffered'],a['exposed']) for a in ref]
    for r in ('source','target'):
        q=[a for a in t if a['role']==r]
        for spl in ('test','validation','train'):
            x,y=[{a['spot_id'] for a in q if a[arm]==spl} for arm in arms]
            assert len(x)==len(y)>0
            if spl=='train':
                assert x!=y and all(float(a['distance_test_core'])>float(a['buffer_width']) for a in q if a['spot_id'] in x)
            else:assert x==y
def verify_blocked():
    tab=[];scores=[]
    for d in DS:
        check_geometry(d)
        for arm in arms:
            r=read(O/f'blocked/{d}_{arm}_scores.csv');assert len(r)==11
            scores+=r
            for m in methods:
                x=[a for a in r if a['method']==m]
                assert sorted(int(a['seed']) for a in x)==([0] if m in methods[-2:] else [41,42,43])
                tab.append(dict(dataset=d,arm=arm,method=m,rmse=avg(x,'rmse'),auc=avg(x,'auc')))
    assert len(scores)==154
    emit('checks/blocked_all.csv',scores);emit('checks/blocked_pairs.csv',tab)
    out={}
    for m in methods:
        pair=[[r for r in tab if r['method']==m and r['arm']==a] for a in arms]
        b,e=pair
        out[m]=dict(buffered=avg(b,'rmse'),exposed=avg(e,'rmse'),auc_b=avg(b,'auc'),auc_e=avg(e,'auc'),increase=sum(x['rmse']>y['rmse'] for x,y in zip(b,e)))
    print(out)
    (O/'checks/blocked.json').write_text(json.dumps(out,indent=2))
    return out
def verify_replay():
    q=[r for ds in DS for r in read(O/f'replay/{ds}_replay.csv')]
    assert len(q)==21 and len({(x['dataset'],x['seed']) for x in q})==21
    v=read(O/'replay/SHH_zones.csv')
    assert len(v)==90 and (O/'replay/SHH-replay.png').is_file()
    fr={(r['program'],r['zone'],r['seed']):r for r in read(O/'checks/shh_frozen.csv')}
    for r in v:
        f=fr[(r['program'],r['zone'],r['seed'])]
        close(float(f['obs_delta']),float(r['observed']),1e-5)
    panels=[]
    for pg in sorted({a['program'] for a in v}):
        pairs=[r for r in v if r['program']==pg]
        def rms(field,obs):
            errors=[]
            for zone in ['human_core','human_rim','mix','mouse_border','mouse_distal']:
                a=[r for r in (pairs if field=='predicted' else fr.values()) if r['program']==pg and r['zone']==zone]
                errors.append((avg(a,field)-avg(a,obs))**2)
            return st.mean(errors)**.5
        panels.append(dict(program=pg,frozen=rms('pred_delta','obs_delta'),replay=rms('predicted','observed')))
    emit('checks/SHH_rmse.csv',panels)
    agg=dict(auc=avg(q,'auc'),rmse=avg(q,'rmse'),worst_auc=max(abs(float(r['auc_error'])) for r in q),worst_rmse=max(abs(float(r['rmse_error'])) for r in q),pre_max=max(float(r['pre_max']) for r in q),post_max=max(float(r['post_max']) for r in q),post_rms_median=st.median(float(r['post_rms']) for r in q),post_nonzero=sum(float(r['post_rms'])>1e-7 for r in q))
    assert agg['pre_max']<1e-5 and agg['post_max']>.01
    emit('checks/replay_all.csv',q)
    (O/'checks/replay.json').write_text(json.dumps(agg,indent=2))
    print(agg,panels)
    return agg
if __name__=='__main__':
    verify_static()
    if 'static' in sys.argv:sys.exit()
    if 'blocked' in sys.argv:verify_blocked();sys.exit()
    if 'replay' in sys.argv:verify_replay();sys.exit()
    a=verify_blocked();b=verify_replay()
    rows=(chr(92)*2+chr(10)).join(f"{m} & {k['exposed']:.4f} & {k['buffered']:.4f} & {k['auc_e']:.4f} & {k['auc_b']:.4f}" for m,k in a.items())
    table=r"""\begin{center}
\begin{tabular}{lrrrr}
\toprule
& \multicolumn{2}{c}{Mean-expression RMSE} & \multicolumn{2}{c}{Direction AUC}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Method & Local exposure & Buffer & Local exposure & Buffer\\
\midrule
"""+rows+r"""\\
\bottomrule
\end{tabular}
\end{center}
"""
    sp=a['Spike'];ng=a['No-graph'];o=a['Mean-shift']
    main=f"In a matched spatial sensitivity analysis, excluding training spots in and around the test region changed Spike's expression RMSE from {sp['exposed']:.4f} to {sp['buffered']:.4f} (No-graph {ng['buffered']:.4f}, Mean-shift {o['buffered']:.4f} with a buffer)"
    si=table+f"With the same test spots in both arms, buffering increased Spike's mean-expression RMSE in {sp['increase']} of the seven pairs. We averaged seeds within each pair, then weighted pairs equally. The locally exposed arm differs from the original random split in both test geometry and training size."
    centering=f"In a CPU replay of the seven original Visium splits across three seeds, the largest absolute mean Stage~2 residual across genes and fits was below $10^{{-5}}$ before normalization. After normalization, the largest absolute change in a gene mean relative to Stage~1 was {b['post_max']:.3f} log units."
    (O/'insertion.json').write_text(json.dumps(dict(main=main,si=si,centering=centering),indent=2))
