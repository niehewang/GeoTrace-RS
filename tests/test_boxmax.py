"""Synthetic checks only. The oracle enumerates rectangles and sums literal pixels."""
import math
import unittest
from unittest.mock import patch

import numpy as np
from src import boxmax


def exhaustive(mask, weight, side):
    m, h, w = mask.shape
    scores = np.zeros(m)
    outer = np.zeros((m, 4), dtype=np.int32)
    core = np.zeros_like(outer)
    for i in range(m):
        plane = weight if weight.ndim == 2 else weight[i]
        options = []
        for t in range(h - side + 1):
            for l in range(w - side + 1):
                for b in range(t + side, h + 1):
                    for r in range(l + side, w + 1):
                        if not mask[i, t:b, l:r].all():
                            continue
                        score = math.fsum(plane[t:b, l:r].ravel())
                        if score > 0:
                            options.append((score, -(b - t) * (r - l), (t, l, b, r)))
        if not options:
            continue
        maximum = max(x[0] for x in options)
        _, rect = min((a, z) for s, a, z in options if maximum - s <= 1e-8)
        t, l, b, r = rect
        pixels = [(y, x) for y in range(t, b) for x in range(l, r) if plane[y, x] > 0]
        ys, xs = zip(*pixels)
        scores[i] = maximum
        outer[i] = rect
        core[i] = (min(ys), min(xs), max(ys) + 1, max(xs) + 1)
    return scores, outer, core


class BoxMaxTest(unittest.TestCase):
    def check(self, match, weights, side):
        expected = exhaustive(match, weights, side)
        results = [boxmax.best(match, weights, side)]
        if boxmax.HAS_NATIVE:
            with patch.object(boxmax, "_NATIVE", None):
                results.append(boxmax.best(match, weights, side))
        for s, o, c in results:
            self.assertEqual(s.dtype, np.float64)
            self.assertEqual(o.dtype, np.int32)
            self.assertEqual(c.dtype, np.int32)
            np.testing.assert_allclose(s, expected[0], rtol=1e-13, atol=1e-14)
            np.testing.assert_array_equal(o, expected[1])
            np.testing.assert_array_equal(c, expected[2])
        return results[0]

    def test_all_512_masks(self):
        bits = np.arange(512)[:, None] >> np.arange(9)
        masks = (bits & 1).astype(bool).reshape(512, 3, 3)
        for side in (1, 2, 3):
            for weights in (np.ones((3, 3)), np.array([[4, 0, 1], [0, 0, 2], [2, 1, 0]])):
                self.check(masks, weights, side)

    def test_rectangular_noncontiguous_shared_and_per_model(self):
        rng = np.random.default_rng(173)
        for h, w in ((1, 7), (9, 1), (3, 8), (7, 4), (6, 6)):
            for side in range(1, min(h, w) + 2):
                mask = rng.random((7, h, w)) < rng.uniform(0.45, 1)
                weights = rng.integers(0, 7, size=mask.shape)
                weights[~mask] = 10000000
                self.check(mask[:, ::-1, :], weights[:, ::-1, :], side)
                self.check(mask.transpose(0, 2, 1), rng.random((h, w)).T, side)

    def test_positive_core_and_exact_boundary(self):
        mask = np.ones((1, 8, 13), bool)
        weights = np.zeros((8, 13))
        weights[2, 3] = 2
        weights[4, 10] = 1
        s, o, c = boxmax.best(mask, weights)
        np.testing.assert_array_equal(s, [3])
        np.testing.assert_array_equal(o, [[0, 0, 8, 13]])
        np.testing.assert_array_equal(c, [[2, 3, 5, 11]])
        mask[0, :, :5] = False
        self.check(mask, weights, 8)
        mask[0, 7, 12] = False
        self.check(mask, weights, 8)

    def test_empty_axes_no_feasible_and_uniform(self):
        for shape in ((0, 4, 6), (2, 0, 4), (3, 5, 0), (0, 0, 0), (2, 5, 6)):
            for fill in (False, True):
                match = np.full(shape, fill, dtype=bool)
                self.check(match, np.zeros(shape[1:]), 1)
                self.check(match, np.full(shape, 3.25), 2)
                self.check(match, np.ones(shape[1:]), 9)

    def test_plateaus_holes_and_edges(self):
        mask = np.array([[[1, 1, 0, 1, 1, 1],
                          [1, 1, 1, 1, 1, 1],
                          [1, 0, 1, 1, 0, 1],
                          [1, 1, 1, 1, 1, 1]]], dtype=bool)
        masks = np.concatenate((mask, mask[:, ::-1], mask[:, :, ::-1]))
        weights = np.array([[0, 0, 0, 0, 0, 0],
                            [0, 0, 3, 4, 0, 0],
                            [0, 0, 3, 0, 0, 0],
                            [9, 0, 0, 0, 0, 9]])
        for side in (1, 2, 3):
            self.check(masks, weights, side)

    def test_area_then_lexical_order(self):
        mask = np.array([[[1, 1, 0, 1, 1, 1, 0, 1, 1, 1]]], bool)
        value = np.array([[2.0, 0, 0, 0, 2 - 4e-9, 0, 0, 2, 0, 0]])
        s, o, c = self.check(mask, value, 1)
        np.testing.assert_array_equal(s, [2])
        np.testing.assert_array_equal(o, [[0, 3, 1, 6]])
        np.testing.assert_array_equal(c, [[0, 4, 1, 5]])
        # Equal area and top-left. The shorter rectangle has the smaller bottom.
        corner = np.array([[[1, 1, 1, 1], [1, 1, 0, 0]]], bool)
        _, o, _ = self.check(corner, np.ones((2, 4)), 1)
        np.testing.assert_array_equal(o, [[0, 0, 1, 4]])

    def test_near_ties_use_fixed_peak(self):
        mask = np.array([[[1, 0, 1, 0, 1]]], bool)
        weight = np.array([[1, 0, 1 + 6e-9, 0, 1 + 12e-9]])
        _, o, _ = self.check(mask, weight, 1)
        np.testing.assert_array_equal(o, [[0, 2, 1, 3]])
        # Zero mass is not positive evidence, even when the peak is tiny.
        mask = np.array([[[1, 1, 1, 0, 1]]], bool)
        self.check(mask, np.array([[0, 0, 0, 0, 1e-12]]), 1)

    def test_permutation_and_shared_equivalence(self):
        rng = np.random.default_rng(1729)
        mask = rng.random((9, 6, 8)) < 0.85
        weights = rng.integers(0, 6, size=mask.shape)
        order = rng.permutation(len(mask))
        original = self.check(mask, weights, np.int64(2))
        permuted = boxmax.best(mask[order], weights[order], 2)
        shared = boxmax.best(mask, weights[0], 2)
        repeated = boxmax.best(mask, np.broadcast_to(weights[0], mask.shape), 2)
        for a, b, c, d in zip(original, permuted, shared, repeated):
            np.testing.assert_array_equal(a[order], b)
            np.testing.assert_array_equal(c, d)

    def test_invalid_inputs(self):
        mask = np.zeros((2, 3, 4), dtype=bool)
        weight = np.ones((3, 4))
        for side in (0, -1):
            with self.assertRaises(ValueError):
                boxmax.best(mask, weight, side)
        for side in (1.5, False, True, "1"):
            with self.assertRaises(TypeError):
                boxmax.best(mask, weight, side)
        for val in (np.inf, -np.inf, np.nan, -0.001):
            with self.assertRaises(ValueError):
                boxmax.best(mask, np.full_like(weight, val), 1)
        for wrong in (weight.T, weight[None], 0.0):
            with self.assertRaises(ValueError):
                boxmax.best(mask, wrong, 1)
        for wrong in (weight.astype(complex), weight.astype(object)):
            with self.assertRaises(TypeError):
                boxmax.best(mask, wrong, 1)
        for wrong in (mask.astype(int), mask[0]):
            with self.assertRaises(TypeError):
                boxmax.best(wrong, weight, 1)

    def test_unrepresentable_peak(self):
        with self.assertRaises(OverflowError):
            boxmax.best(np.ones((1, 1, 2), bool), np.full((1, 2), np.finfo(float).max), 1)

    def test_rounded_prefix_does_not_forge_positive_support(self):
        mask = np.array([[[0, 0, 0, 1], [1, 0, 1, 1], [0, 0, 1, 1]]], bool)
        weights = np.array([[0, 0, 0, 0.1], [0.2, 0, 0, 0], [0, 0, 0, 0]])
        # Only the lower-right 2x2 is feasible. It contains exactly zero positive pixels.
        s, o, c = self.check(mask, weights, 2)
        self.assertEqual(float(s[0]), 0)
        self.assertFalse(o.any() or c.any())


if __name__ == "__main__":
    unittest.main()
