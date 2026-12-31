"""Independent rational oracle for nested-box IoU, with no scientific data."""
from fractions import Fraction as F
from itertools import product
from math import floor, prod, sqrt
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
try:
    import witness
finally:
    sys.path.pop(0)


def axes(box):
    n = len(box) // 2
    return list(zip(box[:n], box[n:]))


def volume(box):
    return prod(b - a for a, b in axes(box))


def jac(p, r):
    inter = prod(max(0, min(b, d) - max(a, c)) for (a, b), (c, d) in zip(axes(p), axes(r)))
    return F(inter, volume(p) + volume(r) - inter)


def corners(c, o):
    return product(*(sorted({x, y}) for x, y in zip(c, o)))


def all_lattice_boxes(c, o):
    return list(product(*(range(min(x, y), max(x, y) + 1) for x, y in zip(c, o))))


def worst(p, family):
    return min(jac(p, r) for r in family)


def exact_rounding_options(c, o):
    # For an integer outward displacement u, u <= a / (1+sqrt(O/C))
    # is equivalent to u^2 O <= (a-u)^2 C. No floating point sqrt.
    dim = len(c) // 2
    axis_options = []
    for j, (start, end) in enumerate(zip(c, o)):
        i = j % dim
        small, large = c[i + dim] - c[i], o[i + dim] - o[i]
        amount = abs(end - start)
        sign = 1 if end >= start else -1
        def delta(u):
            return u*u*large - (amount-u)**2*small
        lo = max(u for u in range(amount + 1) if delta(u) <= 0)
        offsets = (lo,) if delta(lo) == 0 else (lo, lo + 1)
        axis_options.append(tuple(start + sign*u for u in offsets))
    return set(product(*axis_options))


def path_options(c, o):
    return {tuple(floor(F(16-t, 16)*x + F(t, 16)*y + F(1, 2))
                  for x, y in zip(c, o)) for t in range(17)}


def ratio_bound(c, o):
    result = 1.0
    for (t, b), (u, v) in zip(axes(c), axes(o)):
        s, l = b-t, v-u
        k = int(t != u) + int(b != v)
        result /= 1 + k / (s + sqrt(s*l))
    return result


class NestedBoxTests(unittest.TestCase):
    def test_rational_continuous_solution_up_to_dimension_five(self):
        for d in range(1, 6):
            # Each dimension is asymmetric and has rational nonintegral optima.
            ratios = [F(i+3, i+2) for i in range(d)]
            small = [F(i+4, i+1) for i in range(d)]
            large = [s*r*r for s, r in zip(small, ratios)]
            start = [(l-s)*F(i+1, i+3) for i, (s, l) in enumerate(zip(small, large))]
            core = tuple(start + [a+s for a, s in zip(start, small)])
            outer = tuple([F(0)]*d + large)
            guess = tuple(x+(y-x)/(1+ratios[j % d]) for j, (x, y) in enumerate(zip(core, outer)))
            self.assertEqual(volume(guess)**2, volume(core)*volume(outer))
            self.assertEqual(worst(guess, corners(core, outer)), 1 / prod(ratios))
            for z in (F(1, 7), F(2, 5), F(5, 6)):
                interior = tuple(x+(y-x)*(z if j % 2 else 1-z)
                                 for j, (x, y) in enumerate(zip(core, outer)))
                lower = prod(jac(a, b) for a, b in zip(axes(guess), axes(interior)))
                self.assertGreaterEqual(jac(guess, interior), lower)
                self.assertGreaterEqual(lower, 1 / prod(ratios))

    def test_continuous_nonuniqueness(self):
        c, o = (0, 0, 1, 1), (0, 0, 4, 4)
        for length in (F(8, 5), F(2), F(5, 2)):
            p = (0, 0, length, 4/length)
            self.assertEqual(worst(p, corners(c, o)), F(1, 4))

    def test_volume_alone_is_insufficient(self):
        c, o, p = (0, 0, 1, 1), (0, 0, 4, 4), (0, 0, 1, 4)
        self.assertEqual(volume(p)**2, volume(c)*volume(o))
        self.assertEqual(worst(p, (c, o)), F(1, 4))
        self.assertEqual(worst(p, corners(c, o)), F(1, 7))

    def test_lattice_exhaustion_4_by_4(self):
        # All 100 positive integer cores inside a 4x4 outer. Compare every
        # integer proposal to every integer truth before reducing to corners.
        outer = (0, 0, 4, 4)
        cores = [(a,b,c,d) for a,b,c,d in product(range(5), repeat=4) if a<c and b<d]
        self.assertEqual(len(cores), 100)
        ck = np.array(cores, dtype=np.int32)
        ok = np.tile(np.array(outer, dtype=np.int32), (len(cores), 1))
        predicted, values = witness.robust_box(ck, ok)
        path_boxes, path_values = witness.robust_box(ck, ok, path_only=True)
        for i, core in enumerate(cores):
            all_boxes = all_lattice_boxes(core, outer)
            exact = {x: worst(x, all_boxes) for x in all_boxes}
            vertex = {x: worst(x, corners(core, outer)) for x in all_boxes}
            self.assertEqual(exact, vertex)
            path = path_options(core, outer)
            rounded = exact_rounding_options(core, outer)
            for ans, w, candidates in ((predicted, values, path | rounded),
                                        (path_boxes, path_values, path)):
                q = tuple(map(int, ans[i]))
                self.assertIn(q, candidates)
                self.assertEqual(exact[q], max(exact[x] for x in candidates))
                self.assertAlmostEqual(w[i], float(exact[q]), places=13)
            continuous = sqrt(volume(core)/volume(outer))
            self.assertLessEqual(float(max(exact.values())), continuous + 1e-14)
            self.assertGreaterEqual(values[i]+1e-14, continuous*ratio_bound(core, outer))
            self.assertGreaterEqual(values[i]+1e-14, path_values[i])

    def test_nonanchored_rounding_bounds(self):
        rng = np.random.default_rng(1703)
        candidates = []
        for _ in range(120):
            a, b, c, d, e, f = map(int, rng.integers(1, 15, 6))
            core, outer = (a, b, a+c, b+d), (0, 0, a+c+e, b+d+f)
            candidates.append((core, outer))
        ck, ok = map(np.array, zip(*candidates))
        ans, val = witness.robust_box(ck, ok)
        for j, (core, outer) in enumerate(candidates):
            rounded = exact_rounding_options(core, outer)
            endpoints = list(corners(core, outer))
            worst_rounded = max(worst(q, endpoints) for q in rounded)
            optimum = sqrt(volume(core)/volume(outer))
            self.assertGreaterEqual(float(worst_rounded)+1e-14, optimum*ratio_bound(core, outer))
            self.assertGreaterEqual(val[j]+1e-14, float(worst_rounded))
            self.assertAlmostEqual(val[j], float(worst(tuple(map(int, ans[j])), endpoints)), places=13)

    def test_integer_rule_is_not_globally_optimal(self):
        c, o = (0,0,1,1), (0,0,8,8)
        family = all_lattice_boxes(c, o)
        got, val = witness.robust_box(np.array([c]), np.array([o]))
        self.assertEqual(tuple(got[0]), (0,0,3,3))
        self.assertAlmostEqual(val[0], 1/9)
        self.assertEqual(worst((0,0,2,4), family), F(1, 8))
        self.assertEqual(max(worst(p, family) for p in family), F(1, 8))

    def test_path_can_miss_integer_geometric_solution(self):
        c = np.array([[0,0,1,1]])
        o = np.array([[0,0,4,25]])
        _, v = witness.robust_box(c, o)
        _, path = witness.robust_box(c, o, path_only=True)
        self.assertAlmostEqual(v[0], 1/10)
        self.assertLess(path[0], v[0])

    def test_extra_shape_or_minimum_size_constraints_change_the_game(self):
        # All arbitrary masks allow the adversary to remove the interior band.
        c = {(0,0)}
        o = set(product(range(4), repeat=2))
        p = set(product(range(2), repeat=2))
        r = c | (o - p)
        self.assertEqual(F(len(r & p), len(r | p)), F(1, 16))
        # With a minimum side of four only the whole outer box is admissible.
        boxes = all_lattice_boxes((0,0,1,1), (0,0,4,4))
        allowed = [x for x in boxes if all(b-a >= 4 for a,b in axes(x))]
        self.assertEqual(allowed, [(0,0,4,4)])
        self.assertEqual(max(worst(p, allowed) for p in boxes), 1)

    def test_nested_family_is_not_a_route_coverage_claim(self):
        # A is genuinely used on the left. An independent model agrees on
        # the larger right block. Positive weight exists on both blocks.
        bank = np.zeros((3,8,20), np.uint8)
        bank[1,:,:9] = 1
        bank[2,:,9:] = 1
        observed = bank[1].copy()
        observed[:,:8] = bank[0,:,:8]
        _, reported, _ = witness.estimate([(1,bank)], observed, False)['witness']
        self.assertEqual(tuple(reported[0]), (0,9,8,20))
        self.assertEqual(jac(tuple(map(int,reported[0])), (0,0,8,8)), 0)

    def test_degenerate_sentinel_and_large_int64(self):
        inputs = np.array([[0,0,0,0],[0,0,32768,32768]], np.int64)
        result, values = witness.robust_box(inputs, inputs)
        np.testing.assert_array_equal(result, inputs)
        np.testing.assert_allclose(values, [0,1])


if __name__ == "__main__":
    unittest.main()
