"""Synthetic checks for the local paired-product reporting tool."""
import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT/'tools/cluster.py'
spec = importlib.util.spec_from_file_location('cluster_reporting', TOOL)
cluster = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cluster)


def row(ds,g,s,a,b=0.,**extra):
    return dict(dataset=ds,group=g,source=s,F=dict(gIoU=a,TPR=a,FPR=b),
                G=dict(gIoU=b,TPR=b,FPR=a),**extra)


def panel():
    # Equal means for both sources. Only A/a and A/b differ by area.
    return ([row('A','a',s,1) for s in range(2)] +
            [row('A','b',s,0) for s in range(2) for _ in range(3)] +
            [row(ds,'a',0,0) for ds in 'BCD'])


def analyze(rows, **kwargs):
    opts = dict(reps=501,seed=108)
    opts.update(kwargs)
    return cluster.analyze(rows, 'G', **opts)


class ClusterChecks(unittest.TestCase):
    def test_product_weight_inside_dataset_and_four_equal_datasets(self):
        r = analyze(panel())
        self.assertEqual(r['datasets']['A']['point']['gIoU']['difference'], .25)
        self.assertEqual(r['point']['gIoU'], dict(F=.0625,baseline=0.,difference=.0625))
        self.assertEqual(r['point']['FPR']['difference'], -.0625)
        self.assertEqual(r['datasets']['A']['group']['largest_fraction'], .75)
        self.assertEqual(r['datasets']['A']['source']['largest_fraction'], .5)
        self.assertEqual(r['bootstrap']['group']['gIoU'], [0.,.25])
        self.assertEqual(r['bootstrap']['source']['gIoU'], [.0625,.0625])
        self.assertEqual(r['bootstrap']['group']['FPR'], [-.25,0.])

    def test_exhaustive_two_cluster_multiplicities(self):
        _,data = cluster._prepare(panel(),'G',('gIoU','TPR','FPR'),None)
        t = cluster._clusters(data['A'],0)
        class Exact:
            def multinomial(self,n,p,size):
                assert n == 2 and np.array_equal(p,[.5,.5]) and size == 4
                return np.array([[2,0],[1,1],[1,1],[0,2]])
        expected = np.array([1.,.25,.25,0.])
        actual = cluster._draw(t,4,Exact())
        np.testing.assert_array_equal(actual,np.column_stack([expected,expected,-expected]))

    def test_leave_one_area_reweights_dataset_and_flags_undefined(self):
        loo = analyze(panel())['leave_one_group_out']
        self.assertEqual(loo['valid_omissions'],2)
        self.assertEqual(loo['undefined_omissions'],[[k,'a'] for k in 'BCD'])
        self.assertEqual(loo['ranges']['gIoU'],dict(low=0.,high=.25,
            remove_for_low=['A','a'],remove_for_high=['A','b']))
        singleton = analyze([row(ds,'g',0,.8,.5) for ds in 'ABCD'])
        self.assertIsNone(singleton['leave_one_group_out']['ranges']['TPR'])
        self.assertEqual(len(singleton['warnings']),8)

    def test_leave_one_against_direct_deletion(self):
        rng = np.random.default_rng(92)
        rows = [row(ds,g,i%3,rng.random(),rng.random()) for ds in 'ABCD'
                for g,n in enumerate([1,3,17]) for i in range(n)]
        r = analyze(rows)
        direct = {}
        for ds in 'ABCD':
            for g in range(3):
                keep = [a for a in rows if (a['dataset'],a['group']) != (ds,g)]
                direct[ds,str(g)] = np.mean([np.mean([a['F']['gIoU']-a['G']['gIoU']
                    for a in keep if a['dataset'] == d]) for d in 'ABCD'])
        for key,fn in [('low',min),('high',max)]:
            got = r['leave_one_group_out']['ranges']['gIoU']
            self.assertAlmostEqual(got[key],fn(direct.values()),places=14)
            self.assertEqual(tuple(got['remove_for_'+key]),fn(direct,key=direct.get))

    def test_repeating_entire_panel_does_not_add_clusters_or_shrink_ranges(self):
        a,b = analyze(panel()),analyze(panel()*5)
        for key in ('point','bootstrap','leave_one_group_out'):
            self.assertEqual(a[key],b[key])
        for ds in 'ABCD':
            for key in ('group','source'):
                self.assertEqual(a['datasets'][ds][key],b['datasets'][ds][key])

    def test_bank_scopes_source_and_area_spans_banks(self):
        rows = [row(ds,g,0,bank,bank=bank) for ds in 'ABCD' for g in (1,2) for bank in (0,1)]
        r = analyze(rows)
        self.assertEqual(r['datasets']['A']['banks'],2)
        self.assertEqual(r['datasets']['A']['source']['clusters'],2)
        self.assertEqual(r['datasets']['A']['group']['clusters'],2)
        self.assertEqual(r['bootstrap']['group']['gIoU'],[.5,.5])
        self.assertLess(r['bootstrap']['source']['gIoU'][0],.5)
        self.assertEqual(r['leave_one_group_out']['valid_omissions'],8)

    def test_pairing_and_multiple_metrics_share_resampling(self):
        rows = [row(ds,g,s,g/4,g/4) for ds in 'ABCD' for g in range(5) for s in range(3)]
        for r in rows:
            r['F']['TPR'] = np.bool_(r['F']['gIoU'] > .5)
            r['G']['TPR'] = bool(r['G']['gIoU'] > .5)
        result = analyze(rows)
        for axis in ('group','source'):
            self.assertEqual(result['bootstrap'][axis],{k:[0.,0.] for k in ('gIoU','TPR','FPR')})

    def test_reproducible_across_row_order_generator_and_metric_selection(self):
        rows = [row(ds,g,i,(g*i+1)/25.,i/8.) for ds in 'ABCD' for g in range(6) for i in range(4)]
        rng = np.random.default_rng(8)
        a = analyze(rows)
        rng.shuffle(rows)
        self.assertEqual(a,analyze(iter(rows),datasets=list('DCBA')))
        b = analyze(rows,metrics=['gIoU'])
        for axis in ('group','source'):
            self.assertEqual(a['bootstrap'][axis]['gIoU'],b['bootstrap'][axis]['gIoU'])
        json.dumps(a,allow_nan=False)

    def test_rejects_missing_or_incompatible_observations(self):
        with self.assertRaises(ValueError):
            analyze(panel()[:-1])
        with self.assertRaises(ValueError):
            analyze(panel(),datasets=['A','B','C','unexpected'])
        for args in (dict(reps=1),dict(seed=-1),dict(level=0.),dict(level=1.),
                     dict(metrics=['absent']),dict(metrics=['TPR','TPR'])):
            with self.assertRaises(ValueError):
                analyze(panel(),**args)
        for edit in (dict(group=' '),dict(source=None),dict(F=0),dict(bank=2),dict(G={'gIoU':1.})):
            rows = panel()
            rows[0].update(edit)
            with self.assertRaises(ValueError):
                analyze(rows)
        for value in (None,float('nan'),np.inf,'0.01'):
            rows = panel()
            rows[0]['F']['FPR'] = value
            with self.assertRaises(ValueError):
                analyze(rows)

    def test_json_and_jsonl_command(self):
        for raw in (json.dumps(panel()),'\n'.join(json.dumps(x) for x in panel())):
            argv = ['cluster.py','synthetic','--baseline','G','--reps','501','--seed','108']
            with patch('sys.argv',argv),patch.object(Path,'read_text',return_value=raw), \
                    patch('sys.stdout',new_callable=io.StringIO) as output:
                cluster.main()
                self.assertEqual(json.loads(output.getvalue()),analyze(panel()))


if __name__ == '__main__':
    unittest.main()
