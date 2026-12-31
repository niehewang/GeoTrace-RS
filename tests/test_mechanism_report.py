"""Synthetic inputs only. No model weights, data directories or network calls."""
from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tools import mechanism_report as report


def exhaustive_probability(f, g, epsilon, classes, method):
    """Explicit joint probabilities, without products of per-site feasibility."""
    total = 0.
    for candidate in itertools.product(range(classes), repeat=g.size):
        mass, permitted = 1., True
        for p, label in enumerate(candidate):
            mass *= (1-epsilon) if label == g.flat[p] else epsilon/(classes-1)
            alternatives = [int(a.flat[p]) for a in f]
            if label != alternatives[0] and (method == "D" or label in alternatives):
                permitted = False
        if permitted:
            total += mass
    return total


def fixture(root, wrong_edit=False):
    """One synthetic image, 16 shuffled primary rows. Legitimate seed and routes."""
    src = str(Path(__file__).resolve().parents[1] / "src")
    with patch.object(sys, "path", [src] + sys.path):
        from routes import draw, compose
    folder = root / "Mass" / "R50"
    dest = folder / "scores"
    dest.mkdir(parents=True, exist_ok=True)
    maps = np.zeros((28, 1, 128, 128), "uint8")
    maps[:10] = 1
    np.savez_compressed(folder / "maps.npz", maps=maps)
    meta = dict(kind="R50", experiment="Mass", classes=2, test=1,
                maps=report.sha(folder / "maps.npz"))
    (folder / "complete.json").write_text(json.dumps(meta))
    rows = []
    seed = 151000
    for rep, q in enumerate(draw(seed, 2)):
        t, l, h, w = q.bounds()
        assert q.src < 10 and min(t, l, 128-t-h, 128-l-w) > 5
        for mode, reuse in itertools.product(report.CASES, (True, False)):
            g, truth = compose(maps[:, 0], q, mode, 2, reuse)
            if wrong_edit and rep == 0 and mode == "noise64" and reuse:
                g[0, 0] ^= 1
            # The two groups of ten models always predict opposite constants.
            # Inside this injected patch d=1/2 and the weight equals 1/123.
            # A 3x3 majority vote removes precisely the four corner pixels.
            # The largest all-one box drops the two shorter sides.
            rect = [t, l, t+h, l+w]
            if mode == "mode3":
                if w < h:
                    rect = [t+1, l, t+h-1, l+w]
                else:
                    rect = [t, l+1, t+h, l+w-1]
            size = (rect[2]-rect[0])*(rect[3]-rect[1])
            scores = np.zeros((2, 20))
            scores[:, :10] = size / 123.
            scores[:, 10:] = 100.
            rows.append(dict(index=0, rep=rep, case=mode, reuse=reuse, seed=seed,
                             route=[q.src, q.back, q.ctrl, t, l, h, w, q.seed],
                             mask=np.packbits(truth), product=g, scores=scores,
                             op=np.ones(2, dtype=np.uint8), ranks=np.array([20, 20]),
                             loc=np.array([rect, rect], dtype=np.int16), inner=rect, outer=rect,
                             iou=np.array([size/(w*h)]*2)))
    perm = np.random.default_rng(321).permutation(len(rows))
    path = dest / "primary_000.npz"
    np.savez_compressed(path, methods=np.array(["D", "F"]),
                        **{k: np.stack([rows[i][k] for i in perm]) for k in rows[0]})
    report_index = [dict(group="primary", rows=16, replicas=2, cases=report.CASES, indices=[0],
                         seed=seed, hashes={path.name: report.sha(path)})]
    (dest / "complete.json").write_text(json.dumps(report_index))


class MechanismTests(unittest.TestCase):
    def test_multiclass_exact(self):
        f = np.array([[[0, 0], [0, 2]], [[1, 0], [0, 2]], [[1, 2], [0, 1]]], dtype="uint8")
        clean = np.array([[0, 1], [0, 2]], dtype="uint8")
        edited = np.array([[2, 0], [1, 1]], dtype="uint8")
        q = (0, 0, 2, 2)
        cond = report.conditions(f, clean, edited, 0, 3)
        result = report.survival(cond, q, 3, "F", .35)
        self.assertAlmostEqual(result["probability"], exhaustive_probability(f, clean, .35, 3, "F"))
        self.assertEqual(result["observed"], 0)
        self.assertAlmostEqual(result["rival_fraction"], 3/8)
        values = report.edits(cond, q)
        self.assertEqual([values[k] for k in ("supported", "unsupported", "conflict", "self")], [2, 2, 1, 1])
        self.assertEqual(values["from_unsupported_to_self"], 1)
        self.assertEqual(values["from_supported_to_unsupported"], 2)
        with self.assertRaisesRegex(ValueError, "infeasible"):
            report.survival(cond, q, 3, "D")
        edited[-1, -1] = 0
        updated = report.conditions(f, clean, edited, 0, 3)
        self.assertEqual(report.survival(updated, q, 3, "F")["observed"], 1)

    def test_binary_competition_and_empty(self):
        f = np.array([[[0, 0, 0]], [[1, 0, 0]]], dtype="uint8")
        noisy = np.array([[0, 1, 0]], dtype="uint8")
        cond = report.conditions(f, f[0], noisy, 0, 2)
        for rule in ("F", "D"):
            ans = report.survival(cond, (0, 0, 1, 3), 2, rule)
            self.assertAlmostEqual(ans["probability"], (63/64)**(1 if rule == "F" else 3))
            self.assertAlmostEqual(ans["probability"], exhaustive_probability(f, f[0], 1/64, 2, rule))
            self.assertEqual(ans["observed"], int(rule == "F"))
            empty = report.survival(cond, (0, 0, 0, 0), 2, rule)
            self.assertIsNone(empty["probability"])
            self.assertIsNone(empty["observed"])
        self.assertEqual(report.geometry(*([report.ZERO]*3), (0, 0, 1, 2))["nonempty"], 0)

    def test_geometric_bound_exhaustive(self):
        inner, outer = (2, 2, 4, 4), (0, 0, 6, 7)
        choices = [range(min(a, b), max(a, b)+1) for a, b in zip(inner, outer)]
        targets = list(itertools.product(*choices))
        yy, xx = np.indices((6, 7))
        def mask(t):
            return (yy >= t[0]) & (xx >= t[1]) & (yy < t[2]) & (xx < t[3])
        masks = np.stack([mask(t) for t in targets])
        for p in targets:
            iou = (masks & mask(p)).sum((1, 2)) / (masks | mask(p)).sum((1, 2))
            value = report.geometry(inner, outer, p, targets[int(iou.argmin())])
            self.assertAlmostEqual(iou.min(), value["bound"])
            self.assertEqual((value["bracket"], value["violation"]), (1, 0))
        far = report.geometry(inner, outer, inner, (5, 5, 6, 6))
        self.assertEqual((far["bracket"], far["violation"]), (0, 1))
        close = report.geometry(inner, outer, inner, (2, 2, 3, 4))
        self.assertEqual((close["bracket"], close["violation"]), (0, 0))

    def test_recovery_clipped_and_empty(self):
        f = np.zeros((5, 20, 19), "uint8")
        f[1:] = 1
        g = np.ones((20, 19), "uint8")
        g[:12, 1:15] = 0
        g[5, 6] = 2
        peak, raw, _ = report.rescan(f, g, 0, "F")
        self.assertGreater(peak, 0)
        self.assertEqual(raw, (0, 1, 12, 15))
        self.assertEqual(report.dilate(raw, 5, g.shape), (0, 0, 14, 17))
        self.assertEqual(report.dilate((2, 2, 12, 15), 5, g.shape), (0, 0, 14, 17))
        peak, raw, _ = report.rescan(f, g, 0, "D")
        self.assertEqual(raw, (0, 7, 12, 15))
        self.assertEqual(report.rescan(f*0, g*0, 0, "F")[1], report.ZERO)

    def test_nearest_majority(self):
        from src.scan import votes
        rng = np.random.default_rng(321)
        x = rng.integers(0, 7, size=(3, 21, 22), dtype="uint8")
        for k in report.KERNELS:
            np.testing.assert_array_equal(report.vote(x, 7, k), votes(x, 7, k))

    def test_independent_fields_against_frozen_trace_and_preservation(self):
        src = str(Path(__file__).resolve().parents[1] / "src")
        with patch.object(sys, "path", [src] + sys.path):
            from routes import preservation
            from src import trace
            from witness import prepare
        rng = np.random.default_rng(11)
        for classes in (2, 5, 7):
            x = rng.integers(0, max(2, classes-1), size=(20, 31, 37), dtype="uint8")
            bank = prepare(x, classes, report.KERNELS)
            for k, f in bank:
                g = f[6].copy()
                if classes > 2:
                    g[3, 4] = classes-1
                noisy = (g + rng.integers(0, classes, size=g.shape)) % classes
                cond = report.conditions(f, g, noisy, 6, classes)
                packed = trace.trace([(k, f)], g, ("D",))
                for name in ("F", "D"):
                    s, inner, outer, _ = packed[name]
                    peak, raw, tight = report.rescan(f, g, 6, name)
                    self.assertAlmostEqual(s[6], peak, places=9)
                    self.assertEqual(tuple(inner[6]), report.dilate(tight, k, g.shape))
                    self.assertEqual(tuple(outer[6]), report.dilate(raw, k, g.shape))
                    if raw != report.ZERO:
                        prob = report.survival(cond, raw, classes, "F")["probability"]
                        self.assertAlmostEqual(prob, preservation(f, g, 6, raw, classes), places=12)

    def test_positive_pairs_and_offline_cache(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(report.SPECS, {"Mass": (2, 1, 1)}):
            root = Path(tmp)
            fixture(root)
            src, dest = root / "source", root / "merged"
            report.main(["build", str(root), str(src), "--datasets", "Mass"])
            report.main(["merge", str(dest), str(src)])
            for name in ("cache_Mass", "geometry", "edits", "survival", "groups"):
                self.assertEqual((src / (name+".csv")).read_bytes(), (dest / (name+".csv")).read_bytes())
            with (dest / "geometry.csv").open() as f:
                tables = list(csv.DictReader(f))
            self.assertEqual(tables[0]["bracket_rate"], "1.0")
            self.assertEqual(tables[2]["bracket_rate"], "0.0")
            self.assertEqual(tables[2]["below_bound_rate"], "1.0")
            self.assertEqual(tables[2]["bracketed_below_rate"], "")
            with (dest / "survival.csv").open() as f:
                s = list(csv.DictReader(f))
            self.assertEqual(s[0]["n"], "2")
            self.assertEqual(s[1]["predicted"], "")
            self.assertAlmostEqual(float(s[0]["predicted"]), .5*((63/64)**(41*28)+(63/64)**(28*27)))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                report.merge([src, dest])
            with (src / "cache_Mass.csv").open("a") as f:
                f.write("\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                report.merge([src])

    def test_reject_wrong_product_despite_matching_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root, wrong_edit=True)
            with self.assertRaisesRegex(ValueError, "noise64 product"):
                report.read_dataset(root, "Mass", expected_count=1)


if __name__ == "__main__":
    unittest.main()
