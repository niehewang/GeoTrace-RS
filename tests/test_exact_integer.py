"""Synthetic oracle tests. The reference enumerates every decision and target."""
from fractions import Fraction
from itertools import product
import math
import unittest

import numpy as np

from src.exact_integer import best


def nested(core, outer):
    t, l, b, r = map(int, core)
    u, v, y, x = map(int, outer)
    return product(range(u, t + 1), range(v, l + 1), range(b, y + 1), range(r, x + 1))


def pixels(rect, stride):
    t, l, b, r = rect
    run = ((1 << (r - l)) - 1) << l
    return sum(run << (row * stride) for row in range(t, b))


def brute_pixels(core, outer):
    # Compute areas by literal set intersection and union of raster pixels.
    # This uses neither corner reduction nor a geometric bound on candidate sizes.
    items = [(p, pixels(p, outer[3])) for p in nested(core, outer)]
    value = Fraction(-1)
    for p, f in items:
        q = min(Fraction((f & g).bit_count(), (f | g).bit_count()) for _, g in items)
        if q > value:
            answer, value = p, q  # nested() emits lexicographic order
    return answer, float(value)


def area(p):
    return (p[2] - p[0]) * (p[3] - p[1])


def jaccard(p, q):
    i = (min(p[2], q[2]) - max(p[0], q[0])) * (min(p[3], q[3]) - max(p[1], q[1]))
    return Fraction(i, area(p) + area(q) - i)


class ExactIntegerTests(unittest.TestCase):
    def compare(self, core, outer):
        p, q = best(core, outer)
        self.assertEqual((tuple(p), q), brute_pixels(core, outer), (core, outer))

    def test_every_pair_through_five_by_five(self):
        count = 0
        for h, w in product(range(1, 6), repeat=2):
            for t, l in product(range(h), range(w)):
                for b, r in product(range(t + 1, h + 1), range(l + 1, w + 1)):
                    self.compare((t, l, b, r), (0, 0, h, w))
                    count += 1
        self.assertEqual(count, 1225)

    def test_offset_and_anisotropy(self):
        rng = np.random.default_rng(37719)
        for _ in range(80):
            t, l = rng.integers(0, 3, size=2).tolist()
            b, r = t + int(rng.integers(2, 9)), l + int(rng.integers(3, 12))
            u, v = int(rng.integers(t, b)), int(rng.integers(l, r))
            c = u, v, int(rng.integers(u + 1, b + 1)), int(rng.integers(v + 1, r + 1))
            self.compare(c, (t, l, b, r))

    def test_discrete_counterexample_and_tie(self):
        # The rounded continuous center and uniform interpolation both miss
        # 2x5 and 5x2. They tie at the continuous upper bound.
        p, q = best((0, 0, 1, 1), (0, 0, 10, 10))
        self.assertEqual(tuple(p), (0, 0, 2, 5))
        self.assertEqual(q, .1)
        self.compare((0, 0, 1, 1), (0, 0, 10, 10))

    def test_one_axis_and_thin_cores(self):
        for c, o in [((0, 2, 1, 3), (0, 0, 1, 27)),
                     ((6, 0, 7, 1), (0, 0, 16, 1)),
                     ((4, 3, 5, 4), (0, 0, 8, 7)),
                     ((3, 5, 5, 7), (3, 0, 8, 9))]:
            self.compare(c, o)

    def test_arithmetic_beyond_float_integer_precision(self):
        # Extremely large coordinates and areas but only a few free endpoints.
        k = 10**16
        o = (-k, -k, k, k)
        c = (-k + 3, -k + 1, k - 2, k - 2)
        all_options = list(nested(c, o))
        answer = max(all_options, key=lambda p: min(jaccard(p, r) for r in all_options))
        p, q = best(c, o)
        self.assertEqual(tuple(p), answer)
        self.assertEqual(q, float(min(jaccard(answer, r) for r in all_options)))

    def test_batch_and_strides(self):
        c = np.array([[[0, 0, 1, 1], [2, 2, 5, 8]], [[0, 0, 0, 0], [2, 1, 5, 3]]],
                     dtype=np.int32)[:, ::-1]
        o = np.array([[[0, 0, 10, 10], [2, 2, 5, 8]], [[0, 0, 0, 0], [0, 0, 7, 9]]],
                     dtype=np.uint16)[:, ::-1]
        p, q = best(c, o)
        self.assertEqual(p.shape, (2, 2, 4))
        self.assertEqual(q.shape, (2, 2))
        self.assertEqual(p.dtype, np.int64)
        self.assertEqual(q.dtype, np.float64)
        self.assertEqual(q[1, 1], 0.)
        self.assertFalse(p[1, 1].any())
        self.assertEqual(q[0, 0], 1.)
        for i, j in [(0, 0), (0, 1), (1, 0)]:
            self.assertEqual((tuple(p[i, j]), q[i, j]),
                             brute_pixels(c[i, j].tolist(), o[i, j].tolist()))
        empty = np.empty((0, 4), dtype=np.int32)
        p, q = best(empty, empty)
        self.assertEqual((p.shape, q.shape), ((0, 4), (0,)))

    def test_large_geometries_and_integer_certificate(self):
        rng = np.random.default_rng(6779)
        for _ in range(32):
            h, w = map(int, rng.integers(21, 129, size=2))
            t, l = int(rng.integers(h)), int(rng.integers(w))
            b, r = int(rng.integers(t + 1, h + 1)), int(rng.integers(l + 1, w + 1))
            c, o = (t, l, b, r), (0, 0, h, w)
            p, q = best(c, o)
            self.assertIsInstance(q, float)
            p = tuple(map(int, p))
            self.assertTrue(0 <= p[0] <= t < b <= p[2] <= h)
            self.assertTrue(0 <= p[1] <= l < r <= p[3] <= w)
            corners = list(product(*zip(c, o)))
            self.assertEqual(q, float(min(jaccard(p, v) for v in corners)))
            self.assertLessEqual(q, math.sqrt(area(c) / area(o)) + 1e-15)
            for j in range(17):
                path = tuple(((16 - j)*a + j*z + 8)//16 for a, z in zip(c, o))
                self.assertGreaterEqual(q, float(min(jaccard(path, v) for v in corners)))

    def test_input_checks(self):
        c, o = (0, 0, 1, 1), (0, 0, 3, 3)
        for malformed in [(2, 2, 2, 3), (0, 1, 2, 0), (0, 0, 4, 4), (0, 0, 0, 0),
                          (1, 2), 1, [c]]:
            with self.assertRaises(ValueError):
                best(malformed, o)
        with self.assertRaises(ValueError):
            best(c, (0, 0, 0, 0))
        with self.assertRaises(TypeError):
            best(np.array(c, float), o)
        with self.assertRaises(TypeError):
            best(np.array(c, bool), o)
        with self.assertRaises(OverflowError):
            best(c, np.array((0, 0, 1, 2**63), dtype=np.uint64))


if __name__ == "__main__":
    unittest.main()
