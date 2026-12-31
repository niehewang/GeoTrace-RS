"""Small synthetic checks against literal pixel/pair definitions, no datasets."""

import math
import unittest

import numpy as np

from src.external import scores


NAMES = (
    "agreement", "AKH", "SAC-normal", "SAC-source", "FBI3070", "EC",
    "ModelDiff-natural", "CKA", "kappa", "mIoU",
)


def _kappa(a, b):
    observed = np.mean(a == b)
    expected = sum(np.mean(a == c) * np.mean(b == c) for c in np.union1d(a, b))
    return (observed - expected) / (1.0 - expected) if expected < 1.0 else np.nan


def _fbi(f_hit, g_hit):
    if len(np.unique(f_hit)) < 2 or len(np.unique(g_hit)) < 2:
        return np.nan
    # Truth table built one pixel at a time, independently of the entropy
    # identity used in src/external.py.
    joint = np.zeros((2, 2))
    for u, v in zip(f_hit, g_hit):
        joint[int(u), int(v)] += (.3 if u else .7) / np.count_nonzero(f_hit == u)
    p, q = joint.sum(1), joint.sum(0)
    mi = sum(joint[i, j] * math.log(joint[i, j] / (p[i] * q[j]))
             for i in range(2) for j in range(2) if joint[i, j])
    return mi / min(-np.dot(p, np.log(p)), -np.dot(q, np.log(q)))


def _sac(a, b):
    if len(a) < 2 or (np.all(a == a[0]) and np.all(b == b[0])):
        return np.nan
    # Cosine similarity for unnormalized labels is deliberately not used.
    # Expand into one-hot pixel vectors, then form both full Gram matrices.
    basis = np.eye(int(max(a.max(), b.max())) + 1)
    x, z = basis[a], basis[b]
    return -np.mean(np.abs(x @ x.T - z @ z.T))


def _cosine(a, b):
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else np.nan


def _literal(a, b, y):
    good = y != 255
    a, b, y = a[good].astype(int), b[good].astype(int), y[good].astype(int)
    n = len(y)
    if not n:
        return dict.fromkeys(NAMES, np.nan)
    hits_a, hits_b = a == y, b == y
    pairs = [(i, j) for i in range(n) for j in range(i)]
    d_a = np.array([float(a[i] != a[j]) for i, j in pairs])
    d_b = np.array([float(b[i] != b[j]) for i, j in pairs])
    # Double-center the full N-by-N equality kernels for linear CKA.
    h = np.eye(n) - np.ones((n, n)) / n
    center_a = h @ np.equal.outer(a, a) @ h
    center_b = h @ np.equal.outer(b, b) @ h
    cka = _cosine(center_a.ravel(), center_b.ravel())
    if np.all(a == a[0]) or np.all(b == b[0]):
        cka = np.nan
    return {
        "agreement": np.mean(a == b),
        "AKH": np.mean(a[~hits_a] == b[~hits_a]) if (~hits_a).any() else np.nan,
        "SAC-normal": _sac(a, b),
        "SAC-source": _sac(a[~hits_a], b[~hits_a]),
        "FBI3070": _fbi(hits_a, hits_b),
        "EC": _kappa(hits_a, hits_b),
        "ModelDiff-natural": _cosine(d_a, d_b),
        "CKA": cka,
        "kappa": _kappa(a, b),
        "mIoU": np.mean([np.sum((a == c) & (b == c)) / np.sum((a == c) | (b == c))
                         for c in np.union1d(a, b)]),
    }


class TestExternal(unittest.TestCase):
    def compare(self, f, g, y, windows, classes):
        with np.errstate(all="raise"):
            actual = scores(f, g, y, windows, classes)
        self.assertEqual(set(actual), set(NAMES))
        expected = []
        for t, l, b, r in windows:
            expected.append(_literal(f[t:b, l:r], g[t:b, l:r], y[t:b, l:r]))
        for name in NAMES:
            self.assertEqual(actual[name].shape, (len(windows),))
            self.assertEqual(actual[name].dtype, np.float64)
            np.testing.assert_allclose(actual[name], [d[name] for d in expected],
                                       rtol=1e-11, atol=2e-13, equal_nan=True,
                                       err_msg=name)

    def test_random_ragged_windows(self):
        rng = np.random.default_rng(8407)
        for k in [2, 3, 7, 11]:
            f, g, y = rng.integers(0, k, (3, 6, 8), dtype=np.uint8)
            copy = rng.random(y.shape) < .4
            g[copy] = f[copy]
            y[rng.random(y.shape) < .17] = 255
            f[y == 255] = 255  # Out-of-range predictions in void are immaterial.
            t, b = np.sort(rng.integers(0, 7, (2, 100)), axis=0)
            l, r = np.sort(rng.integers(0, 9, (2, 100)), axis=0)
            boxes = np.array([t, l, b, r]).T
            self.compare(f, g, y, np.vstack(([0, 0, 6, 8], boxes, boxes[-1])), k)

    def test_every_binary_triple_of_three_pixels(self):
        raw = ((np.arange(512)[:, None] >> np.arange(9)) & 1).reshape(512, 3, 3)
        f, g, y = raw.transpose(1, 0, 2)
        boxes = np.array([(i, 0, i + 1, 3) for i in range(512)])
        self.compare(f, g, y, boxes, 2)

    def test_constant_empty_and_void(self):
        f = np.zeros((2, 5), dtype=int)
        y = np.array([[0, 0, 0, 0, 0], [255, 255, 255, 255, 255]])
        windows = np.array([[0, 0, 1, 1], [0, 0, 1, 5], [1, 0, 2, 5],
                            [0, 0, 0, 5], [2, 5, 2, 5]])
        self.compare(f, f, y, windows, 1)
        self.compare(f, 1 - f, y, windows, 2)
        self.compare(f, f, y, np.empty((0, 4), dtype=np.int64), 1)
        self.compare(f, f, np.full_like(y, 255), windows, 255)

    def test_sparse_vocabulary_and_unpredicted_truth(self):
        f = np.array([[172, 172, 244, 244, 255, 234]])
        g = np.array([[244, 172, 244, 172, -1, 172]])
        y = np.array([[172, 244, 32, 244, 255, 234]])
        self.compare(f, g, y, np.array([[0, 0, 1, 6], [0, 0, 1, 4]]), 255)

    def test_fbi_is_unsigned_dependence(self):
        f = np.array([[0, 0, 1, 1]])
        y = np.zeros_like(f)
        got = scores(f, 1 - f, y, [[0, 0, 1, 4]], 2)
        self.assertAlmostEqual(got["FBI3070"][0], 1.0)
        self.assertAlmostEqual(got["EC"][0], -1.0)
        self.assertAlmostEqual(got["agreement"][0], 0.0)
        self.assertAlmostEqual(got["CKA"][0], 1.0)
        self.assertAlmostEqual(got["ModelDiff-natural"][0], 1.0)

    def test_input_validation(self):
        a = np.zeros((2, 2), dtype=int)
        box = [[0, 0, 2, 2]]
        for invalid in ([[0, -1, 1, 1]], [[2, 0, 1, 2]], [[0, 0, 1, 3]], [0, 1]):
            with self.assertRaises(ValueError):
                scores(a, a, a, invalid, 2)
        with self.assertRaises(ValueError):
            scores(a, a[:, :1], a, box, 2)
        with self.assertRaises(TypeError):
            scores(a.astype(float), a, a, box, 2)
        with self.assertRaises(ValueError):
            scores(a + 2, a, a, box, 2)
        with self.assertRaises(ValueError):
            scores(a, a, a - 1, box, 2)

    def test_large_batch_permutation_invariance(self):
        rng = np.random.default_rng(139)
        f, g, y = rng.integers(0, 7, (3, 128, 128), dtype=np.uint8)
        t, l = rng.integers(0, 97, (2, 2048))
        boxes = np.column_stack((t, l, t + 32, l + 32))
        perm = rng.permutation(7)
        original = scores(f, g, y, boxes, 7)
        relabeled = scores(perm[f], perm[g], perm[y], boxes, 7)
        for key in NAMES:
            self.assertTrue(np.isfinite(original[key]).all())
            np.testing.assert_allclose(original[key], relabeled[key], atol=1e-13)


if __name__ == "__main__":
    unittest.main()
