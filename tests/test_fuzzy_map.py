"""Synthetic tests of the categorical field, full-map means and primary selection.

From the repository root on Linux:
  g++ -O3 -std=c++17 -fPIC -shared tools/fuzzy_map.cpp -o tools/libfuzzy_map.so
  g++ -O3 -std=c++17 -fPIC -shared src/boxmax.cpp -o src/boxmax_native.so
  python -B -W error tests/test_fuzzy_map.py --require-native -v
"""
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import fuzzy_map as fm
from src import shared_windows as sw


def literal(bank, g):
    """Use a full-image nearest matching label search separately per direction."""
    def points(a):
        return {int(c): np.argwhere(a == c).tolist() for c in np.unique(a)}
    def similarity(candidates, label, y, x):
        dist = min((math.hypot(t-y, l-x) for t, l in candidates.get(int(label), [])),
                   default=math.inf)
        return .5 ** (dist/2) if dist <= 4 else 0.
    output = np.empty(bank.shape, dtype=np.float64)
    product = points(g)
    for i, f in enumerate(bank):
        candidate = points(f)
        for y, x in np.ndindex(g.shape):
            output[i, y, x] = min(similarity(product, f[y,x], y, x),
                                  similarity(candidate, g[y,x], y, x))
    return output


def expand(q, k, h, w):
    a, b, c, d = map(int, q)
    r = k // 2
    return max(a-r, 0), max(b-r, 0), min(c+r, h), min(d+r, w)


def oracle(bank, g):
    """Use the frozen F proposer, enumerate windows and choose ties independently."""
    m = len(bank[0][1])
    h, w = g.shape
    records = {name: [[] for _ in range(m)] for name in fm.NAMES+fm.GLOBAL_NAMES}
    for k, f in bank:
        vals = literal(f, g)
        pairs = []
        for side in (16, 24, 32, 48, 64, 96, 128):
            for t in range(0, h-side+1, 8):
                for l in range(0, w-side+1, 8):
                    q = (t,l,t+side,l+side)
                    pairs.append((q, expand(q,k,h,w), ("Grid-", "Shared-")))
        offers = sw.propose(f, g, k)
        for group, arr in enumerate(offers):
            for q in arr:
                if q.any():
                    q = tuple(map(int, q))
                    pairs.append((q, q if group == 1 else expand(q,k,h,w), ("Shared-",)))
        if k == 1:
            pairs.append(((0, 0, h, w), (0, 0, h, w), ("Global-",)))
        for (a,b,c,d), loc, scopes in pairs:
            scores = [math.fsum(z[a:c, b:d].ravel())/((c-a)*(d-b)) for z in vals]
            mean = math.fsum(scores)/m
            sd = math.sqrt(math.fsum((v-mean)**2 for v in scores)/m)
            area = (loc[2]-loc[0])*(loc[3]-loc[1])
            for scope in scopes:
                for j, value in enumerate(scores):
                    records[scope+"Hagen"][j].append((value, -area, k, loc))
                    if m >= 3:
                        records[scope+"Z-Hagen"][j].append(((value-mean)/(sd+.001), -area, k, loc))
    def choose(options):
        peak = max((v[0] for v in options), default=-100.)
        _, k, box = min((v[1:] for v in options if v[0] >= peak-1e-8),
                        default=(0,0,(0,0,0,0)))
        return peak, box, k
    return {name: tuple(np.asarray(z) for z in zip(*(choose(s) for s in rows)))
            for name, rows in records.items()}


class FuzzyMapTests(unittest.TestCase):
    def test_asymmetric_directions_and_disk(self):
        # At (4,4), one direction has distance 1. The other matches at
        # (dy,dx), if it is within the disk. The closest offsets differ.
        f = np.full((1, 10, 10), 4, np.uint8)
        f[0, 4, 4] = 0
        f[0, 4, 3] = 1
        for a, b in ((0,1), (1,1), (2,0), (2,1), (2,2), (3,0),
                     (3,1), (3,2), (0,4), (1,4), (4,4)):
            g = np.full((10, 10), 5, np.uint8)
            g[4,4] = 1
            g[4+a, 4+b] = 0
            expected = 2.**(-math.hypot(a,b)/2) if a*a+b*b <= 16 else 0.
            self.assertAlmostEqual(fm.field(f, g)[0,4,4], expected, places=15)
        g[:, :] = 1
        self.assertEqual(fm.field(f, g)[0,4,4], 0.)
        np.testing.assert_array_equal(fm.field(g[None], g), 1.)

    def test_inbounds_nearest_and_symmetry(self):
        rng = np.random.default_rng(22)
        for h, w, classes in ((1,1,2), (1,11,4), (11,2,5), (9,11,7)):
            f = rng.integers(0, classes, (4,h,w), dtype=np.uint8)
            g = rng.integers(0, classes, (h,w), dtype=np.uint8)
            actual = fm.field(f, g)
            np.testing.assert_allclose(actual, literal(f, g), atol=2e-16, rtol=0)
            for j, image in enumerate(f):
                np.testing.assert_array_equal(fm.field(g[None], image)[0], actual[j])
        f = np.zeros((1, 7, 7), dtype=np.uint8)
        f[0, 0, -1] = 1
        g = 1-f[0]
        self.assertEqual(fm.field(f, g)[0,0,0], 0.)  # no wraparound at the image edge

    def test_means_include_matches_outside_the_window(self):
        a = np.zeros((3, 7, 8), dtype=np.uint8)
        a[:,3,3] = 1
        g = np.zeros((7,8), dtype=np.uint8)
        g[3,5] = 1
        windows = np.array([[3,3,4,4], [3,3,4,6], [0,0,7,8]], dtype=np.int32)
        measured = fm._compute(a, g, windows)
        self.assertEqual(measured[0,0], .5)
        self.assertEqual(fm.field(a[:,3:4,3:4], g[3:4,3:4])[0,0,0], 0.)
        gold = literal(a, g)
        for i, (t, l, b, r) in enumerate(windows):
            np.testing.assert_allclose(measured[:, i], gold[:,t:b,l:r].mean((1,2)), atol=1e-14)

    def test_oracle_for_both_pools_and_noncontiguous_maps(self):
        rng = np.random.default_rng(733)
        g = rng.integers(0, 5, (23, 25), dtype=np.uint8)
        bank = []
        for k in (3, 1):
            f = rng.integers(0, 5, (5, *g.shape), dtype=np.uint8)
            f[3, 1:11, 3:19] = g[1:11, 3:19]
            f[1, 10:23, 4:25] = g[10:23, 4:25]
            bank.append((k, f[::-1].astype(">u2")[:, :, ::-1]))
        g = g[:, ::-1]
        expected = oracle(bank, g)
        parts = fm.evaluate(bank, g, include_global=True)
        self.assertEqual(tuple(parts), fm.NAMES+fm.GLOBAL_NAMES)
        for name, (scores, boxes, kernels) in parts.items():
            v, loc, op = expected[name]
            np.testing.assert_allclose(scores, v, rtol=5e-11, atol=5e-11, err_msg=name)
            np.testing.assert_array_equal(boxes, loc, err_msg=name)
            np.testing.assert_array_equal(kernels, op, err_msg=name)
            self.assertEqual((scores.dtype, boxes.dtype, kernels.dtype), (np.float64,np.int32,np.int32))
        self.assertGreater(parts["Shared-Hagen"][0].max(), parts["Grid-Hagen"][0].max())
        self.assertEqual(float(parts["Shared-Hagen"][0].max()), 1.)

    def test_tied_scopes_order_and_missing_grid(self):
        x = np.zeros((20, 24, 24), dtype=np.uint8)
        result = fm.evaluate([(7, x), (1, x), (3, x)], x[0])
        self.assertEqual(tuple(result), fm.NAMES)
        for name, (peaks, coords, ops) in result.items():
            np.testing.assert_array_equal(peaks, 0. if "Z-" in name else 1.)
            np.testing.assert_array_equal(coords, np.tile([0,0,24,24], (20,1)))
            np.testing.assert_array_equal(ops, 1)
        small = x[:,:9,:11]
        result = fm.evaluate([(1, small)], small[0])
        for key in fm.NAMES[:2]:
            np.testing.assert_array_equal(result[key][0], -100.)
            np.testing.assert_array_equal(result[key][1], 0)
            np.testing.assert_array_equal(result[key][2], 0)
        np.testing.assert_array_equal(result["Shared-Hagen"][0], 1.)
        none = x[:,:3,:7]
        for s, b, k in fm.evaluate([(3, none)], none[0]).values():
            np.testing.assert_array_equal(s, -100.)
            np.testing.assert_array_equal(b, 0)
            np.testing.assert_array_equal(k, 0)

    def test_permutation_and_scope_dominance(self):
        rng = np.random.default_rng(9353)
        g = rng.integers(0, 5, (25,30), dtype=np.uint8)
        f = rng.integers(0, 5, (20,25,30), dtype=np.uint8)
        f[3, 10:22, 8:25] = g[10:22, 8:25]
        p = rng.permutation(20)
        original = fm.evaluate([(1,f), (5,f)], g)
        changed = fm.evaluate([(5,f[p]), (1,f[p])], g)
        for key, values in original.items():
            for a, b in zip(values, changed[key]):
                np.testing.assert_array_equal(a[p], b, err_msg=key)
        for key in ("Hagen", "Z-Hagen"):
            self.assertTrue(np.all(original["Shared-"+key][0] >= original["Grid-"+key][0]))

    def test_full_shape_and_native_parity(self):
        rng = np.random.default_rng(16)
        f = rng.integers(0, 7, (20,128,128), dtype=np.uint8)
        g = rng.integers(0, 7, (128,128), dtype=np.uint8)
        f[2, :74,:] = g[:74,:]
        f[1] = 254
        windows = sw._grid(128,128)
        actual = fm.field(f, g)
        self.assertEqual(actual.dtype, np.float64)
        self.assertEqual(actual.shape, (20,128,128))
        self.assertTrue(np.all((actual >= 0) & (actual <= 1)))
        native_means = fm._compute(f, g, windows)
        with patch.object(fm, "_NATIVE", None):
            expected = fm.field(f, g)
            expected_means = fm._compute(f, g, windows)
        np.testing.assert_allclose(actual, expected, atol=2e-16, rtol=0)
        np.testing.assert_allclose(native_means, expected_means, atol=3e-13, rtol=0)
        np.testing.assert_array_equal(actual[1], 0.)
        for j in (0, 54, len(windows)-1):
            a,b,c,d = windows[j]
            np.testing.assert_allclose(native_means[:,j], actual[:,a:c,b:d].mean((1,2)), atol=1e-13)

    def test_invalid_inputs(self):
        f = np.zeros((3, 11, 11), np.uint8)
        g = f[0]
        for bad in (f+255, f.astype(float), f.astype(int)-1, f.astype(np.int64)+65536,
                    f[:,1:], f[:0], f[0]):
            with self.assertRaises(ValueError):
                fm.field(bad, g)
        for bad_bank in ([], [(2,f)], [(1,f), (1,f)], [(1,f),(3,f[:2])]):
            with self.assertRaises(ValueError):
                fm.evaluate(bad_bank, g)
        with self.assertRaises(ValueError):
            fm.evaluate([(3,f)], g, include_global=True)
        with self.assertRaises(ValueError):
            fm._compute(f, g, np.array([[0,0,11,12]]))


if __name__ == "__main__":
    if "--require-native" in sys.argv:
        sys.argv.remove("--require-native")
        if not fm.HAS_NATIVE:
            raise SystemExit("Compile tools/libfuzzy_map first. See tools/fuzzy_map.py.")
    unittest.main()
