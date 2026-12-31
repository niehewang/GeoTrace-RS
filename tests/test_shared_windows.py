"""Synthetic controls, including a full independent per-box selection oracle."""
import math
import unittest

import numpy as np

from src import exact_integer, external, shared_windows as sw


def expanded(q, k, h, w):
    t,l,b,r = map(int,q)
    if t == l == b == r == 0:
        return (0,0,0,0)
    radius = k//2
    return max(0,t-radius),max(0,l-radius),min(h,b+radius),min(w,r+radius)


def oracle(bank, g, y, kclass, proposals, shared):
    """Enumerate all (evaluation, location) pairs, all identities, all scores."""
    h,w = g.shape
    m = len(bank[0][1])
    rows = {}
    for k, f in bank:
        candidates = []
        for size in (16,24,32,48,64,96,128):
            for t in range(0, h-size+1, 8):
                for l in range(0, w-size+1, 8):
                    a = (t,l,t+size,l+size)
                    candidates.append((a,expanded(a,k,h,w)))
        if shared:
            for family, group in enumerate(proposals[k]):
                for a in group:
                    if np.any(a):
                        candidates.append((tuple(a),tuple(a) if family == 1 else expanded(a,k,h,w)))
        for a,loc in candidates:
            vals = [external.scores(model, g, y, [a], kclass) for model in f]
            area = (loc[2]-loc[0])*(loc[3]-loc[1])
            for key in vals[0]:
                numbers = [row[key][0] for row in vals]
                finite = [v for v in numbers if math.isfinite(v)]
                avg = math.fsum(finite)/len(finite) if finite else 0
                std = (math.fsum((v-avg)**2 for v in finite)/len(finite))**.5 if finite else 0
                for prefix in ['', 'Z-']:
                    for i,v in enumerate(numbers):
                        subset = rows.setdefault((prefix+key,i), [])
                        if not math.isfinite(v):
                            continue
                        if prefix:
                            if len(finite) < max(3,m//2):
                                continue
                            v = (v-avg)/(std+.001)
                        subset.append((v,-area,k,loc))
    result = {}
    for (name,i), options in rows.items():
        peak = max((row[0] for row in options), default=-100.)
        _,op,loc = min((q[1:] for q in options if q[0] >= peak-1e-8),
                       default=(0,0,(0,0,0,0)))
        key = ('Shared-' if shared else 'Grid-') + name
        a,b,c = result.setdefault(key,(np.empty(m), np.empty((m,4),int), np.empty(m,int)))
        a[i],b[i],c[i] = peak,loc,op
    return result


def literal_proposals(f, g, k):
    m,h,w = f.shape
    matches = f == g
    n = matches.sum(0)
    padded = np.pad(1-n/m, 5)
    weight = np.zeros((h,w))
    for i,j in np.ndindex(h,w):
        if n[i,j]:
            weight[i,j] = (1-n[i,j]/m)/(1+padded[i:i+11,j:j+11].sum())
    candidates = [(a,b,c,d) for a in range(h-7) for b in range(w-7)
                  for c in range(a+8,h+1) for d in range(b+8,w+1)]
    out, loc, area = [],[],[]
    for eq in matches:
        mass = []
        full = []
        for a,b,c,d in candidates:
            rect = (a,b,c,d)
            size = (c-a)*(d-b)
            if eq[a:c,b:d].all():
                full.append((-size,rect))
            if (eq | (n == 0))[a:c,b:d].all():
                z = weight[a:c,b:d].sum()
                if z > 0:
                    mass.append((z,-size,rect))
        empty = (0,0,0,0)
        area.append(min(full,default=(0,empty))[1])
        best = max((v for v,_,_ in mass),default=0.)
        rect = min(((s,q) for v,s,q in mass if v >= best-1e-8),default=(0,empty))[1]
        out.append(rect)
        tight = empty
        if rect != empty:
            a,b,c,d = rect
            i,j = np.nonzero(weight[a:c,b:d] > 0)
            tight = (i.min()+a,j.min()+b,i.max()+a+1,j.max()+b+1)
        loc.append(exact_integer.best(expanded(tight,k,h,w), expanded(rect,k,h,w))[0])
    return tuple(map(np.asarray,(out,loc,area)))


class TestSharedWindows(unittest.TestCase):
    def same(self, got, expected, perm=None):
        self.assertEqual(set(got), set(expected))
        for name,(a,b,k) in expected.items():
            if perm is not None:
                a,b,k = a[perm],b[perm],k[perm]
            v,loc,op = got[name]
            self.assertEqual(v.dtype, np.float64)
            np.testing.assert_allclose(v,a,rtol=1e-10,atol=2e-12,err_msg=name)
            np.testing.assert_array_equal(loc,b,err_msg=name)
            np.testing.assert_array_equal(op,k,err_msg=name)

    def test_geometry_and_grid_size(self):
        q = np.array([[0,0,16,16],[6,9,29,42],[6,9,29,42],[0,0,0,0]])
        score,report,n = sw.pool((4,128,128),3,(q,q,q))
        self.assertEqual(n,818)
        self.assertEqual(len(score),821)
        self.assertEqual(len(set(map(tuple,np.column_stack([score,report])))),821)
        for a,b in zip(score[:n], report[:n]):
            self.assertEqual(tuple(b),expanded(a,3,128,128))
        self.assertEqual(set(tuple(r) for r in report[(score == q[1]).all(1)]),
                         {(6,9,29,42),(5,8,30,43)})

    def test_per_model_kernels_against_literal_oracle(self):
        rng = np.random.default_rng(517)
        h,w = 18,24
        g,y = rng.integers(0,4,(2,h,w),dtype='uint8')
        y[3:6,2:4] = 255
        bank = []
        proposals = {}
        for k in (5,1):
            f = rng.integers(0,4,(5,h,w),dtype='uint8')
            f[1] = 1
            f[2] = g
            f[3] = np.where(y == 255,0,y)
            bank.append((k,f))
            q = np.array([[2,2,15,14],[1,2,10,20],[2,2,15,14],[0,0,0,0],[0,0,8,10]])
            proposals[k] = (q,q+np.where(q.any(1)[:,None],[1,2,1,2],0),q[::-1])
        actual = sw.compare(bank,g,y,4,proposals,include_grid=True)
        expected = oracle(bank,g,y,4,proposals,False)
        expected.update(oracle(bank,g,y,4,proposals,True))
        self.assertEqual(len(actual),40)
        self.same(actual,expected)
        for name in sw.NAMES:
            for prefix in ('','Z-'):
                x = actual['Shared-'+prefix+name][0]
                z = actual['Grid-'+prefix+name][0]
                self.assertTrue((x >= z-1e-12).all(), name)

    def test_proposer_not_recipient_and_no_double_expansion(self):
        f = np.ones((4,16,16),dtype='uint8')
        g = np.zeros((16,16),dtype='uint8')
        f[0,3:10,2:11] = 0
        zero = np.zeros((4,4),dtype=int)
        final = zero.copy()
        final[3] = [3,2,10,11]  # ID 3 contributes the box, ID 0 benefits.
        info = {}
        got = sw.compare([(3,f)],g,g,2,{3:(zero,final,zero)},include_grid=True,diagnostics=info)
        self.assertEqual(info,{3:{'grid':1,'extra_pairs':1,'total':2}})
        self.assertEqual(got['Shared-agreement'][0][0],1)
        self.assertEqual(got['Grid-agreement'][0][0],63/256)
        np.testing.assert_array_equal(got['Shared-agreement'][1][0],final[3])
        # Redistribution of the same proposals across IDs leaves all scores unchanged.
        other = sw.compare([(3,f)],g,g,2,{3:(zero,final[::-1],zero)},include_grid=True)
        self.same(got,other)

    def test_full_proposal_search_against_enumeration(self):
        f = np.zeros((4,11,13),dtype='uint8')
        g = np.zeros((11,13),dtype='uint8')
        f[0,0] = 1
        f[1,:,2] = 1
        f[2,2,5] = 1
        f[:,5,6] = 1  # no model agrees, obstruction for area only
        for k in (1,3,5,7):
            for result,reference in zip(sw.propose(f,g,k),literal_proposals(f,g,k)):
                np.testing.assert_array_equal(result,reference)

    def test_permutation_symmetry_and_reused_cache(self):
        rng = np.random.default_rng(79)
        g,y = rng.integers(0,3,(2,24,24),dtype='uint8')
        bank = []
        for k in (1,3,7):
            f = rng.integers(0,3,(6,24,24),dtype='uint8')
            f[k%6,1:17,2:15] = g[1:17,2:15]
            bank.append((k,f))
        perm = rng.permutation(6)
        original = sw.compare(bank,g,y,3)
        cache = {k:sw.propose(f,g,k) for k,f in bank}
        self.same(sw.compare(bank,g,y,3,cache),original)
        other = sw.compare([(k,f[perm]) for k,f in reversed(bank)],g,y,3)
        self.same(other,original,perm)

    def test_nearly_tied_chain_and_missing(self):
        boxes = np.array([[0,0,9,9],[0,0,8,8],[0,0,7,7]])
        ops = np.array([1,3,5])
        vals = np.array([[1-1.8e-8,1-0.9e-8,1],[-np.inf]*3])
        peak,loc,op = sw._choose(vals,boxes,ops,np.arange(3))
        np.testing.assert_array_equal(peak,[1,-100])
        np.testing.assert_array_equal(loc,[boxes[1],[0,0,0,0]])
        np.testing.assert_array_equal(op,[3,0])
        f = np.zeros((5,16,16),dtype=int)
        with np.errstate(all='raise'):
            out = sw.compare([(3,f),(1,f)],f[0],f[0]+255,2,include_grid=True)
        for s,b,k in out.values():
            self.assertTrue((s == -100).all() and not b.any() and not k.any())
        same = sw.compare([(1,f)],f[0],f[0],2,include_grid=True)
        self.assertTrue((same['Shared-Z-agreement'][0] == 0).all())
        self.assertTrue((same['Shared-AKH'][0] == -100).all())
        self.assertTrue((same['Shared-CKA'][0] == -100).all())

    def test_bounds_and_complete_bank(self):
        f = np.zeros((4,16,16),dtype=int)
        g = f[0]
        q = np.zeros((4,4),dtype=np.int64)
        for bad in (q+1, q+2**33, q-1, q[:-1], q.astype(float)):
            with self.assertRaises(ValueError):
                sw.pool(f.shape,1,(bad,q,q))
        for bank in ([],[(1,f),(1,f)],[(3,f),(5,f[:2])],[(2,f)]):
            with self.assertRaises(ValueError):
                sw.compare(bank,g,g,1)
        with self.assertRaises(ValueError):
            sw.compare([(1,f)],g,g,1,{})
        self.assertEqual(len(sw.compare([(1,f)],g,g,8)),20)


if __name__ == '__main__':
    unittest.main()
