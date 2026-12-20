"""Numerical inputs for the release candidate. No fallback to an older model."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from perturb.salience import normalize_salience

VISIUM = ["brain_sleep1", "brain_sleep2", "brain_sleep3", "brain_sleep4", "WT", "SHH", "PSAPP"]
SEEDS = (41, 42, 43)
SYNC = Path("outputs/spike_lrb_fig234_sync_20261203")
CURRENT = Path("experiments/pilot_fig234_compatibility_20261203/runs_visium")
VB = Path("outputs/spike_lrb_versionB_ablation_20261204")
PRIOR = Path("spike_fixed_graph_sync_20261005")
BASELINES = Path("outputs/manuscript_downstream_update_20261113/networks")
METHODS = ["Spike", "State", "scGPT", "scGen", "CellOT"]


def require(test, reason):
    if not test:
        raise ValueError(reason)


def population(root, dataset, split, role):
    mapping = pd.read_csv(root / 'experiments/direction_correction_20261103/corrected_population_mapping.csv')
    rows = mapping[(mapping.dataset == dataset) & (mapping.split == split) & (mapping.role == role)]
    require(len(rows) == 1, f"Missing or ambiguous population {dataset}/{split}/{role}")
    r = rows.iloc[0]
    if dataset == 'PSAPP':
        require(r.condition == {'source': 'corn oil', 'target': 'tamoxifen'}[role], 'Reversed treatment')
    path = root / r.path
    require(sha256(path.read_bytes()).hexdigest() == r.sha256, f'Population has changed: {path}')
    with np.load(path, allow_pickle=False) as a:
        out = pd.DataFrame(a['x'], index=a['ids'].astype(str), columns=a['genes'].astype(str))
    require(len(out) == r.n_cells and out.index.is_unique and out.columns.is_unique and
            np.isfinite(out.values).all(), f'Invalid population: {path}')
    return out


def ablations(root):
    q = pd.read_csv(root / VB / 'visium7_vB_metrics_by_dataset.csv')
    rename = {'Full (CellNEST LR)': 'Full', 'No-graph (S2 Own-only)': 'No-graph',
              'Non-spatial (S1)': 'Non-spatial', 'LR-Shuffled': 'LR-shuffled',
              'No-edge-features (Scalar)': 'No-edge-features'}
    q['method'] = q.method.replace(rename)
    require(not q.duplicated(['method', 'dataset']).any(), 'Duplicate ablation')
    for name in list(rename.values()) + ['Mean-shift', 'Identity', 'Random-Pairs', 'Pure-kNN']:
        require(set(q[q.method == name].dataset) == set(VISIUM), f'Incomplete ablation {name}')
    return q


def salience_inputs(root):
    """Replay the post-fit ranking and validate the scores used by the communication analyses."""
    raw = pd.read_csv(root / CURRENT / 'PSAPP/PSAPP_edges_raw_salience.csv.gz')
    saved = pd.read_csv(root / SYNC / 'figure3/PSAPP_edges_lrb.csv.gz')
    cols = ['source_id', 'target_id', 'ligand', 'receptor']
    require(not raw.duplicated(cols).any() and raw[cols].equals(saved[cols]), 'Unaligned LR edges')
    require((raw.source_id != raw.target_id).all(), 'Self-edge in LR data')
    raw['attention'] = normalize_salience(raw.attention, raw.target_id)
    np.testing.assert_allclose(raw.attention, saved.attention, atol=5e-8, rtol=0)
    rank = raw.groupby(['ligand','receptor']).attention.agg(['mean','size']).sort_values('mean',ascending=False)
    ref = pd.read_csv(root / SYNC / 'figure3/PSAPP_lr_ranking_lrb.csv')
    require(rank.index.tolist() == list(zip(ref.ligand, ref.receptor)), 'LR ranking changed')
    np.testing.assert_allclose(rank['mean'], ref['mean'], rtol=0, atol=5e-8)
    rules = []
    for frac in [.20, .25]:
        top = raw.nlargest(int(np.ceil(frac*len(raw))), 'attention')
        pool = set(zip(top.ligand, top.receptor)) & set(rank[rank['size'] >= 5].index)
        rules.append((frac, len(top), len(pool), float(top.attention.min())))
        if len(pool) >= 10:
            break
    pairs = pd.read_csv(root / SYNC / 'figure3/fig3b_bars_annotated.csv')
    subset = pairs[pairs.method == 'spike']
    require(len(subset) == 10 and set(zip(subset.ligand, subset.receptor)) == pool, 'Fig. 5b pair mismatch')
    spots = pd.read_csv(root / 'outputs/manuscript_completion_no_figure5_20261113/PSAPP_communication/NCAM1_spots.csv')
    types = spots[spots.role == 'source'].set_index('spot_id').cell_type
    edges = raw[(raw.ligand == 'NCAM1') & (raw.receptor == 'NCAM1')].copy()
    edges['sender_type'] = edges.source_id.map(types)
    edges['receiver_type'] = edges.target_id.map(types)
    require(not edges.isna().any().any(), 'Missing cell type')
    routes = edges.groupby(['sender_type', 'receiver_type']).size().reset_index(name='n')
    routes['percent_all_edges'] = 100*routes.n/len(edges)
    return spots, edges, routes, rules, pairs


def support_matrix(lr, bubble, targets):
    """Largest product over receptor–regulator paths for each ligand–target pair."""
    paths = lr.merge(bubble[['receptor', 'tf', 'mean']], on='receptor').merge(
        targets[['tf', 'target', 'value']], on='tf')
    paths['score'] = paths['mean'] * paths.value
    mat = paths.groupby(['ligand', 'target']).score.max().unstack(fill_value=0.)
    require(mat.size > 0 and np.isfinite(mat.values).all() and mat.values.min() >= 0, 'Invalid path matrix')
    return mat


def matched_display(reference, rows=12, columns=14):
    """Choose diverse ligand profiles and targets from observed training data only."""
    ranked = reference.sort_index().drop_duplicates()
    ranked = ranked.loc[ranked.max(axis=1).sort_values(ascending=False, kind='stable').index[:rows]]
    scores = ranked.max(axis=0).sort_index().sort_values(ascending=False, kind='stable')
    require(len(ranked) == rows and (scores > 0).sum() >= columns, 'Insufficient training support')
    return sorted(ranked.index), sorted(scores.index[:columns])


def annotate_pairs(root, pairs):
    """Reconstruct display markers directly from the PSAPP cluster records."""
    de = pd.read_csv(root/'outputs/figure3b_source_response_tables_20261117/Table_S5_PSAPP_CO_vs_TAM_all_records.csv')
    hits = set(de.loc[(de.p_val_adj < .001) & (de.log2FC.abs() > 1), 'gene'].str.upper())
    result = pairs.copy()
    result['pert_resp'] = [bool(hits & set(f'{l}_{r}'.upper().split('_')))
                           for l, r in zip(result.ligand, result.receptor)]
    result['norm_h'] = result.abs_log2fc / result.groupby('method').abs_log2fc.transform('max')
    result['disp_pair'] = result['pair'].replace({'Sema6d-PLXNA1_TREM2_TYROBP': 'Sema6d-Trem2†'})
    require(len(result) == 40 and (result.groupby('method').size() == 10).all(), 'Unexpected panel b')
    return result


def mc38_folds(root):
    """Convert mixed-version records into explicitly named current and observed columns."""
    import json
    raw = json.loads((root/SYNC/'figure4_mc38/fig4i_and_all4folds_mc38.json').read_text())
    require(set(raw) == {'F1','F2','F3','F4'}, 'Missing MC38 fold')
    rows = []
    for fold, vals in sorted(raw.items()):
        for feature in ('lr','tf','target'):
            predicted, _, observed = vals[f'{feature}_delta_lrb_vs_cur_vs_obs']
            rows.append([fold, feature, vals['chain_id'], predicted, observed])
    return pd.DataFrame(rows, columns=['fold','key','chain','predicted','observed'])
