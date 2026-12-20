"""Unit tests on generated fixtures. No study data required."""
from pathlib import Path
import sys
import unittest
import tempfile
import json
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'notebooks')]
from perturb.models.spike_lrb import Stage2DecomposedResidual
from perturb.salience import ensemble_salience, normalize_salience
from study_data import matched_display, support_matrix, mc38_folds, SYNC
from regulatory_analysis import compare_targets, enrichment
from supplement_audit import training_pairs


class ReleaseTests(unittest.TestCase):
    def test_anchor_and_zero_variance(self):
        np.testing.assert_allclose(normalize_salience([0.,0.,0.], ['a','a','b']), [1/6,1/6,1/5])
        self.assertEqual(len(normalize_salience([], [])),0)

    def test_indices_and_edge_scores(self):
        torch.manual_seed(1)
        m = Stage2DecomposedResidual(2,3,torch.ones(2),torch.ones(2),width=2)
        h = torch.zeros(2,2)
        edges = [(0,1,0,.5),(1,0,1,.9)]
        np.testing.assert_allclose(m.raw_edge_salience(h,edges),[5e-5,9e-5])
        with torch.no_grad():
            m.niche_lr_out.weight.copy_(torch.tensor([[3.,0.],[4.,0.],[0.,1.]]))
            m.phi.weight.copy_(torch.tensor([[.5,0.],[0.,1.]]))
        np.testing.assert_allclose(m.raw_edge_salience(h,edges),[2.5001*.5,1.0001*.9],rtol=1e-6)
        with self.assertRaises(ValueError):
            m.raw_edge_salience(h,[(1,1,0,.9)])

    def test_ensemble(self):
        class Seed:
            include_lr_branch = True
            def raw_edge_salience(self,x,edges):
                return np.array(x)
        scores = np.array([[0.,5.,6.],[1.,.5,.2],[2.,4.,1.]])
        edges = [(0,1,0,1.),(2,1,0,1.),(0,2,0,.5)]
        pred = ensemble_salience([(Seed(),s) for s in scores],edges)
        z = np.log1p(scores.mean(0))
        u = np.exp((z-z.mean())/z.std())
        den = np.array([4+u[0]+u[1],4+u[0]+u[1],4+u[2]])
        np.testing.assert_allclose(pred,u/den)
        self.assertFalse(np.allclose(pred,np.mean([normalize_salience(s,[1,1,2]) for s in scores],axis=0)))

    def test_no_graph(self):
        m=Stage2DecomposedResidual(2,3,None,None,include_lr_branch=False)
        np.testing.assert_array_equal(m.compute_edge_salience(torch.zeros(2,2),[(0,1,1,1.)]),[0.])

    def test_invalid_scores(self):
        for v in [[float('nan')],[-.1],[1,2]]:
            with self.assertRaises(ValueError):
                normalize_salience(v,[0])

    def test_display_does_not_define_agreement(self):
        train = pd.DataFrame([[1,2,0],[1,2,0],[3,0,0]],index=['z','a','b'],columns=['x','y','w'])
        self.assertEqual(matched_display(train,2,2),(['a','b'],['x','y']))
        j = compare_targets({'m':{'x','w','extra'}},{'x','w','other'})
        self.assertEqual(j.jaccard.iloc[0],.5)

    def test_path_maximum(self):
        lr=pd.DataFrame(dict(ligand=['a','a'],receptor=['b','c']))
        rt=pd.DataFrame(dict(receptor=['b','c'],tf=['d','d'],mean=[1.,3.]))
        tg=pd.DataFrame(dict(tf=['d'],target=['e'],value=[.2]))
        self.assertAlmostEqual(support_matrix(lr,rt,tg).at['a','e'],.6)

    def test_library_denominator_and_multiple_testing(self):
        t = enrichment({'hit':{'A'}, 'other':{'B','C'}},{'a'},{'a','b','missing'})
        row = t.iloc[0]
        self.assertEqual(row.eligible,2)
        self.assertAlmostEqual(row.p,1/3)
        self.assertAlmostEqual(row.bh_q,2/3)
        self.assertAlmostEqual(row['fold'],row.path_fold*row.rank_fold)

    def test_training_pair_tie_break(self):
        train = pd.DataFrame({str(i):[0.,1.,3.] for i in range(7)})
        catalog = {(a,b) for a in train for b in train}
        top = training_pairs(train,catalog)
        self.assertEqual([(l,r)for l,r,_ in top],sorted((a,b)for a,b in catalog if a!=b)[:10])

    def test_mc38_does_not_use_middle_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)/SYNC/'figure4_mc38'
            base.mkdir(parents=True)
            fold={f'{k}_delta_lrb_vs_cur_vs_obs':[-2,100,1] for k in ['lr','tf','target']}
            fold['chain_id']='example'
            p=base/'fig4i_and_all4folds_mc38.json'
            p.write_text(json.dumps({f'F{i}':fold for i in range(1,5)}))
            vals=mc38_folds(Path(tmp))
            self.assertTrue((vals.predicted==-2).all() and (vals.observed==1).all())

if __name__ == "__main__":
    unittest.main(verbosity=2)
