"""Run offline checks on the local study inputs without changing the submitted files."""
import json
import os
from pathlib import Path
import sys
import hashlib

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'notebooks')]


def main():
    import numpy as np
    import pandas as pd
    from regulatory_analysis import prepare
    from study_data import salience_inputs, annotate_pairs, ablations, require, SYNC
    from supplement_audit import audit
    root = Path(os.environ['SPIKE_DATA_ROOT']).expanduser().resolve()
    charts = Path(os.environ['SPIKE_CHARTS_ROOT']).expanduser().resolve()
    out = ROOT/'outputs'/'study_checks'
    out.mkdir(exist_ok=True, parents=True)
    receipt = out/'verified.json'
    receipt.unlink(missing_ok=True)
    sp, edges, routes, cutoffs, pairs = salience_inputs(root)
    bars = annotate_pairs(root,pairs)
    require([x[2] for x in cutoffs] == [8,10] and len(edges) == 234
            and edges.attention.max() < cutoffs[-1][-1], 'Unexpected PSAPP edge selection')
    bars.to_csv(out/'Figure5b_pairs.csv',index=False)
    routes.to_csv(out/'Figure5d_all_edges.csv',index=False)
    m, g, mats, j = prepare(root,out)
    require((m.Cluster_Size.sum(),m.Overlap_Count.sum(),len(m)) == (146,48,7), 'PSAPP modules')
    require(len(g) == 9417 and g.universe.eq(22022).all() and g.eligible.eq(215).all(), 'GO library')
    term = g[g.Term == 'GOBP_ACTIN_FILAMENT_BASED_PROCESS'].iloc[0]
    require(term.hits == 10 and term.eligible_hits == 30, 'Actin term')
    require(all(z.shape == (12,14) and np.isfinite(z).all().all() for z in mats.values()),'Display')
    ref = pd.read_csv(root/'outputs/partial_fixes_group2_20261214/c_target_overlap_with_observed.csv')
    ref['method'] = ref.method.replace({'Spike (reproduction)': 'Spike'})
    np.testing.assert_allclose(j.set_index('method').jaccard.sort_index(),
                               ref.set_index('method').jaccard_obs.sort_index(),rtol=0,atol=1e-12)
    f4 = ablations(root)
    response = f4.groupby('method')[['raw_resp_hvg_m','raw_resp_svg_m','std_nbr_rmse','raw_nbr_svg_m']].mean()
    response.to_csv(out/'Figure4_means.csv')
    bench = pd.read_csv(root/SYNC/'figure2/benchmark_all_methods_by_dataset.csv')
    b = bench.groupby('method')[['response_auc','response_r']].mean()
    b.to_csv(out/'Figure2_means.csv')
    np.testing.assert_allclose(b.loc['Spike'],[.8168,.9166],atol=5e-5,rtol=0)
    means, donors, s7 = audit(root, charts, out)
    np.testing.assert_allclose(donors[['Spike','No-Graph']].mean(),[.3190,.3225],atol=5e-5,rtol=0)
    records = dict(module_q_min=float(m.BH_q.min()),actin_rank=int(term['rank']),
                   displayed_positive_columns={k:int((v.max()>0).sum()) for k,v in mats.items()},
                   S7_shared_pairs=int(s7.overlap_previous.sum()),S7_lower_mae=int((s7.mae < s7.zero_mae).sum()),
                   S11_ranges={k:[float(means[k].min()),float(means[k].max())]
                               for k in ('expression_rmse','neighborhood_rmse')})
    records['sha256'] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob('*.csv'))}
    receipt.write_text(json.dumps(records,indent=2)+'\n')
    print(json.dumps({k:v for k,v in records.items() if k!='sha256'},indent=2))
    print('Validated',len(records['sha256']),'local tables')


if __name__ == '__main__':
    main()
