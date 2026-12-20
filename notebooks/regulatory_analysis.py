"""PSAPP analysis using named sources for full-set comparison, enrichment and display."""
import json
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist
from scipy.stats import hypergeom, false_discovery_control
from sklearn.metrics import silhouette_score

from study_data import (BASELINES, METHODS, PRIOR, SYNC, population, require, support_matrix)
from training_reference import training_reference


def cluster_targets(observed, genes):
    """Reproduce the adaptive correlation-profile clustering on the observed test section."""
    data = observed[sorted(set(genes) & set(observed.columns))]
    corr = data.loc[:, data.std() > 0].corr()
    distances = np.nan_to_num(pdist(corr, metric='correlation'), nan=1.)
    tree = linkage(distances, method='ward')
    dist = np.maximum(0, 1 - corr.values)
    np.fill_diagonal(dist, 0)
    choices = [fcluster(tree, k, criterion='maxclust') for k in range(5, min(13, len(corr)))]
    assignments = max(choices, key=lambda z: silhouette_score(dist, z, metric='precomputed'))
    return pd.Series(assignments, index=corr.index, name='module')


def module_table(observed, targets, assigned):
    """Recompute overlaps, without relying on precomputed p-values or module numbers."""
    genes = set().union(*(targets[k] for k in METHODS))
    clusters = cluster_targets(observed, genes)
    original = {frozenset(g.Gene) for _, g in assigned.groupby('Module')}
    found = {frozenset(g.index) for _, g in clusters.groupby(clusters)}
    require(found == original, 'Recomputed modules and their annotation map disagree')
    query = set(clusters.index) & targets['Spike']
    rows = []
    for key, frame in assigned.groupby('Module', sort=True):
        genes_m = set(frame.Gene)
        x = len(genes_m & query)
        p = hypergeom.sf(x - 1, len(clusters), len(genes_m), len(query))
        rows.append((key, frame.Annotation.iloc[0], frame.Hub_Gene.iloc[0],
                     len(genes_m), x, len(query), p))
    out = pd.DataFrame(rows, columns=['Module', 'Annotation', 'Hub', 'Cluster_Size',
                                       'Overlap_Count', 'Method_Size', 'P_value'])
    out['Log_P'] = -np.log10(out.P_value)
    out['BH_q'] = false_discovery_control(out.P_value)
    return out


def library(root):
    terms = {}
    for f in sorted((root / PRIOR / 'payload/resources/gene_sets').glob('*.gmt')):
        for line in f.read_text().splitlines():
            term, _, *ids = line.split('\t')
            members = {v.strip().upper() for v in ids if v.strip()}
            if members:
                terms[term] = members
    return terms


def enrichment(terms, genes, eligible):
    universe = set().union(*terms.values())
    query = {g.upper() for g in genes}
    # Restrict the measured regulon to genes annotated in this library.
    eligible = {g.upper() for g in eligible} & universe
    require(query <= eligible and query <= universe, 'Target set missing from one background')
    records = [(name, len(gs), len(query & gs), len(eligible & gs)) for name, gs in terms.items()]
    df = pd.DataFrame(records, columns=['Term', 'term_size', 'hits', 'eligible_hits'])
    df['universe'], df['query'], df['eligible'] = len(universe), len(query), len(eligible)
    df['p'] = hypergeom.sf(df.hits-1, len(universe), df.term_size, len(query))
    df['bh_q'] = false_discovery_control(df.p)
    df['neg_log10_p'] = -np.log10(df.p)
    df['fold'] = (df.hits / len(query)) / (df.term_size / len(universe))
    df['path_fold'] = (df.eligible_hits / len(eligible)) / (df.term_size / len(universe))
    df['rank_fold'] = df['fold'] / df.path_fold.replace(0, np.nan)
    df['rank_p'] = hypergeom.sf(df.hits - 1, len(eligible), df.eligible_hits, len(query))
    df = df.sort_values(['bh_q','p','Term']).reset_index(drop=True)
    df['rank'] = np.arange(1,len(df)+1)
    return df


def compare_targets(targets, observed):
    """Compute set agreement with no restriction to display genes or to Spike's regulon."""
    rows = []
    for method, query in targets.items():
        overlap = len(query & observed)
        rows.append((method, len(query), len(observed), overlap, len(query | observed),
                     overlap / len(query | observed)))
    return pd.DataFrame(rows, columns=['method','n','observed','shared','union','jaccard'])


def prepare(root, output):
    """Save numerical inputs and audit tables only to the requested output directory."""
    output.mkdir(exist_ok=True, parents=True)
    base = root / SYNC / 'figure4'
    lr = pd.read_csv(root/PRIOR/'external_priors/spider/lrdb/lrpairs.tsv', sep='\t')
    lr = lr.loc[lr.species == 'Mouse', ['ligand','receptor']].drop_duplicates()
    tf_map = pd.read_csv(root/PRIOR/'payload/configs/lib/target/mouse_tf_target_map.csv')
    # Freeze displayed axes before reading any predictions, test profiles or method-specific graphs.
    (ligands, displayed), train = training_reference(root, lr, tf_map)
    train.loc[ligands,displayed].to_csv(output/'training_reference.csv')
    obs = population(root,'PSAPP','test','target')
    targets, matrices = {}, {}
    for name in METHODS:
        folder = base if name == 'Spike' else root / BASELINES
        bubble = pd.read_csv(folder / f'PSAPP_{name}_rt_bubble.csv')
        links = pd.read_csv(folder / f'PSAPP_{name}_tf_target_links.csv')
        require((links.value > 0).all() and (bubble['mean']>0).all(), f'Invalid links for {name}')
        targets[name] = set(links.target)
        measured = lr[lr.ligand.isin(obs.columns) & lr.receptor.isin(obs.columns)]
        mat = support_matrix(measured, bubble, links)
        # Normalize against all measured positive paths for this method, then subset.
        scaled = mat / mat.to_numpy().max()
        view = scaled.reindex(index=ligands, columns=displayed, fill_value=0.)
        matrices[name] = view
        view.to_csv(output/f'heatmap_{name}.csv')
    coverage = json.loads((root/'outputs/partial_fixes_group2_20261214/c_coverage.json').read_text())
    require(targets['Spike'] == set(coverage['Spike (reproduction)']['own']), 'Different Spike target sets')
    for m in ['Identity', 'Mean-shift']:
        targets[m] = set(coverage[m]['own'])
    reference = set(coverage['Observed target']['own'])
    agreement = compare_targets(targets,reference)
    agreement.to_csv(output/'full_target_agreement.csv', index=False)
    modules = module_table(obs, targets, pd.read_csv(base/'fig4b_gene_modules.csv'))
    modules.to_csv(output/'modules.csv', index=False)
    regulators = set(pd.read_csv(base/'PSAPP_Spike_rt_links.csv').tf)
    eligible = (set(tf_map.loc[tf_map.TF.isin(regulators), 'Target_Gene']) & set(obs.columns)) - regulators
    terms = library(root)
    library_ids = set().union(*terms.values())
    pd.DataFrame([(g, g.upper() in library_ids, g in targets['Spike']) for g in sorted(eligible)],
                 columns=['gene','annotated','selected']).to_csv(output/'regulon.csv', index=False)
    stats = enrichment(terms, targets['Spike'], eligible)
    stats.to_csv(output/'enrichment.csv', index=False)
    return modules, stats, matrices, agreement
