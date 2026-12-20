"""Build an illustrative ligand–target panel from training observations alone."""
import numpy as np
import pandas as pd
from scipy import sparse
from study_data import PRIOR, population, support_matrix, matched_display, require


def training_reference(root, lr, tf_targets):
    data = population(root, 'PSAPP', 'train', 'target')
    x = data.values.astype(float)
    x -= x.min(axis=1, keepdims=True)
    span = x.max(axis=1, keepdims=True)
    expr = pd.DataFrame(np.divide(x, span, out=np.zeros_like(x), where=span>0),
                        index=data.index, columns=data.columns)
    genes = set(expr.columns[(expr > 0).sum() >= 5])
    lr = lr[lr.ligand.isin(genes) & lr.receptor.isin(genes)]
    pr = pd.read_csv(root/PRIOR/'external_priors/spider/lrdb/pathways.tsv', sep='\t')
    pr = pr[(pr.species == 'Mouse') & pr.src.isin(genes) & pr.dest.isin(genes)]
    paths = sorted(set(zip(pr.src, pr.dest)) - set(zip(lr.ligand, lr.receptor)))
    nodes = sorted(set().union(*paths))
    lookup = {gene: i for i, gene in enumerate(nodes)}
    rec = sorted(set(lr.receptor) & set(nodes))
    tf = sorted(set(pd.read_csv(root/PRIOR/'payload/configs/target/mouse_tf.csv').TF) & set(nodes))
    ri, ti = [[lookup[g] for g in genes_] for genes_ in (rec, tf)]
    a, b = zip(*[(lookup[i], lookup[j]) for i, j in paths])
    graph = sparse.csr_matrix((np.ones(len(a)), (a, b)), shape=(len(nodes), len(nodes)))
    start = graph[ri]
    denoms = []
    weights = start
    for hop in range(1, 4):
        denoms.append(weights[:, ti].toarray())
        if hop < 3:
            weights = weights @ graph

    mass = expr[sorted(set(nodes) | set(lr.ligand) | set(lr.receptor))].sum(axis=1)
    profiles = expr[nodes].div(mass.clip(lower=1e-12), axis=0)
    profiles = profiles.div(profiles.max(axis=0), axis=1).values
    require(np.isfinite(profiles).all(), 'Undefined training profile')
    scores = np.zeros((len(data), len(rec), len(tf)))
    for i, values in enumerate(profiles):
        weights = start
        for h, count in enumerate(denoms, start=1):
            weights = weights.multiply(values).tocsr()
            ratio = np.divide(weights[:, ti].toarray(), count,
                              out=np.zeros_like(count), where=count>0)
            scores[i] += ratio**(1/h)
            if h < 3:
                weights = weights @ graph
    # Rank positive spot-level entries. Use 1% for the regulator list and 20% for paths.
    nz = np.flatnonzero(scores)
    order = nz[np.argsort(-scores.ravel()[nz], kind='stable')]
    def summary(frac):
        ids = order[:int(np.ceil(frac*len(order)))]
        _, r, t = np.unravel_index(ids, scores.shape)
        tab = pd.DataFrame({'receptor': np.asarray(rec)[r], 'tf': np.asarray(tf)[t],
                            'mean': scores.ravel()[ids]})
        return tab.groupby(['receptor','tf'], as_index=False)['mean'].mean()
    selected = set(summary(.01).tf)
    act = pd.DataFrame(scores.sum(axis=1), columns=tf, index=data.index)
    items = []
    for key in sorted(selected):
        candidates = sorted(set(tf_targets.loc[tf_targets.TF == key, 'Target_Gene']) & genes)
        if not candidates or act[key].std() == 0:
            continue
        corr = expr[candidates].corrwith(act[key])
        for gene, value in corr[corr > 0].nlargest(10).items():
            if gene not in selected:
                items.append((key, gene, value))
    tg = pd.DataFrame(items, columns=['tf','target','value'])
    ref = support_matrix(lr, summary(.20), tg)
    return matched_display(ref), ref
