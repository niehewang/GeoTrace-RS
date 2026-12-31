"""Signed rectangle tests on deterministic synthetic arrays, no data files."""
from itertools import product
import math
import unittest
from unittest.mock import patch

import numpy as np
from src import softbox


def brute(values, side):
    """Enumerate all rectangles, summing their literal pixel values."""
    m, h, w = values.shape
    scores = np.zeros(m, np.float64)
    boxes = np.zeros((m, 4), np.int32)
    for i, plane in enumerate(values):
        options = []
        for t in range(h-side+1):
            for l in range(w-side+1):
                for b in range(t+side, h+1):
                    for r in range(l+side, w+1):
                        total = math.fsum(plane[t:b, l:r].ravel())
                        options.append((total, (b-t)*(r-l), (t, l, b, r)))
        peak = max((s for s, _, _ in options), default=0)
        if peak > 1e-8:
            scores[i] = peak
            boxes[i] = min((-a, p) for s, a, p in options if peak-s <= 1e-8)[1]
    return scores, boxes


class SignedRectangleTest(unittest.TestCase):
    def check(self, values, side):
        expect = brute(values, side)
        actual = [softbox.best(values, side)]
        if softbox.HAS_NATIVE:
            with patch.object(softbox, "_NATIVE", None):
                actual.append(softbox.best(values, side))
        for scores, boxes in actual:
            self.assertEqual(scores.dtype, np.float64)
            self.assertEqual(boxes.dtype, np.int32)
            np.testing.assert_allclose(scores, expect[0], atol=1e-12, rtol=1e-13)
            np.testing.assert_array_equal(boxes, expect[1])
        return actual[0]

    def test_ternary_exhaustion(self):
        planes = np.array(list(product((-1, 0, 1), repeat=6)), np.int8).reshape(-1,2,3)
        for side in (1,2):
            self.check(planes, side)
            self.check(planes.transpose(0,2,1), side)

    def test_random_signed_rectangles(self):
        rng = np.random.default_rng(1827)
        for h, w in ((1, 8), (9, 1), (4, 6), (5, 5), (6, 4), (9, 11)):
            v = rng.normal(size=(4, h, w))
            iv = rng.integers(-3, 4, size=v.shape)
            for side in sorted({1, 2, min(h, w), min(h,w)+1, 8}):
                self.check(v, side)
                self.check(iv[:, ::-1, ::-1], side)

    def test_empty_and_constant(self):
        for shape in ((0, 3, 4), (2, 0, 5), (3, 7, 0), (2, 4, 5)):
            for x in (-2.0, 0.0, 2.0):
                self.check(np.full(shape, x), 2)
        values = np.array([[[v]] for v in (-1, 0, 1e-9, 1e-8, 1.1e-8)])
        s, q = self.check(values, 1)
        np.testing.assert_array_equal(s, [0,0,0,0,1.1e-8])
        self.assertFalse(q[:4].any())

    def test_default_side_and_last_row_column(self):
        values = np.full((2, 12, 13), -7, np.float32)
        values[0, 4:, 5:] = 2
        values[1, 5:, 6:] = 1
        scores, boxes = softbox.best(values)
        np.testing.assert_array_equal(scores, [128, 0])
        np.testing.assert_array_equal(boxes, [[4, 5, 12, 13], [0, 0, 0, 0]])
        self.check(values, 8)

    def test_longest_close_interval_is_not_the_largest_sum(self):
        v = np.array([[[-4e-9, 1, 0, -3, 1, 0]]])
        s, q = self.check(v, 1)
        self.assertAlmostEqual(s[0], 1)
        np.testing.assert_array_equal(q, [[0, 0, 1, 3]])
        self.check(v.transpose(0,2,1), 1)
        self.check(v[:, :, ::-1], 1)

    def test_global_peak_avoids_chained_ties(self):
        v = np.array([[[1, -3, 1+6e-9, -3, 1+12e-9]]])
        s, q = self.check(v, 1)
        self.assertAlmostEqual(s[0], 1+12e-9, places=13)
        np.testing.assert_array_equal(q, [[0, 2, 1, 3]])
        self.check(v.transpose(0,2,1), 1)

    def test_ties_are_in_original_axes(self):
        # The upper right and lower left have equal sums. Lexical order is
        # defined before transposition, even for taller-than-wide input.
        v = np.full((1, 8, 5), -20.0)
        v[0, 1:3, 3:5] = 2
        v[0, 6:8, 0:2] = 2
        _, q = self.check(v, 2)
        np.testing.assert_array_equal(q, [[1,3,3,5]])
        # Same top and left, different height and width, identical area.
        self.check(np.array([[[1,1,1,1],[1,1,-20,-20]]]), 1)

    def test_batch_permutation(self):
        rng = np.random.default_rng(51)
        v = rng.integers(-3, 5, size=(15, 7, 4))
        order = rng.permutation(len(v))
        values, boxes = self.check(v, np.int32(2))
        vp, bp = softbox.best(v[order], 2)
        np.testing.assert_array_equal(vp, values[order])
        np.testing.assert_array_equal(bp, boxes[order])

    def test_invalid_inputs(self):
        v = np.zeros((1, 2, 3))
        for bad in (-1, 0):
            with self.assertRaises(ValueError):
                softbox.best(v, bad)
        for bad in (True, np.bool_(False), 2.0, "2"):
            with self.assertRaises(TypeError):
                softbox.best(v, bad)
        with self.assertRaises(ValueError):
            softbox.best(v[0])
        for bad in (np.nan, np.inf, -np.inf):
            with self.assertRaises(ValueError):
                softbox.best(np.full_like(v, bad), 1)
        for bad in (complex, object):
            with self.assertRaises(TypeError):
                softbox.best(v.astype(bad), 1)
        with self.assertRaises(OverflowError):
            softbox.best(np.full_like(v, np.finfo(float).max), 1)


if __name__ == "__main__":
    unittest.main()
