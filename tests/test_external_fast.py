"""Synthetic-only parity tests and optional single-threaded kernel timings.

At the project root, first compile using the command in src/external_fast.py.
    python -B -W error tests/test_external_fast.py -v
    python -B tests/test_external_fast.py --benchmark

Direct invocation fails if the shared library is absent. Generic unittest
discovery skips the native-only checks on hosts without a compiled library.
"""
from pathlib import Path
import sys
from time import perf_counter
import unittest

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import external, external_fast


def original(F, g, y, windows, k):
    # Unchanged scalar implementation, independently checked against literal
    # pairwise distances and full pixelwise Gram matrices in test_external.py.
    rows = [external.scores(f, g, y, windows, k) for f in F]
    return {key: np.stack([r[key] for r in rows]) for key in rows[0]}


def compare(F, g, y, windows, k):
    expected = original(F, g, y, windows, k)
    with np.errstate(all='raise'):
        result = external_fast.scores(F, g, y, windows, k)
    if tuple(result) != tuple(expected):
        raise AssertionError("Method names or order changed")
    worst = 0.
    for key, ref in expected.items():
        x = result[key]
        if x.shape != (len(F), len(windows)) or x.dtype != np.float64:
            raise AssertionError(f"{key}: {x.shape=} {x.dtype=}")
        np.testing.assert_array_equal(np.isnan(x), np.isnan(ref), err_msg=key)
        np.testing.assert_allclose(x, ref, equal_nan=True, rtol=1e-11, atol=2e-13, err_msg=key)
        finite = np.isfinite(ref)
        worst = max(worst, np.max(np.abs(x[finite]-ref[finite]), initial=0.))
    return worst


def make_bank(m, k, regular):
    rng = np.random.default_rng(51000 + 10*m + k)
    maps = rng.integers(0, k, (m+2, 128, 128), dtype=np.uint8)
    F, g, y = maps[:m], maps[m], maps[m+1]
    g[16:94, 50:71] = F[1, 16:94, 50:71]
    y[:3, :27] = 255
    if regular:
        # Same geometry as scan.boxes(), no dependency on science pipeline.
        w = np.array([(i, j, i+s, j+s) for s in (16, 24, 32, 48, 64, 96, 128)
                      for i in range(0, 129-s, 8) for j in range(0, 129-s, 8)], dtype=np.int32)
    else:
        t, l = rng.integers(0, 97, (2, 2048))
        w = np.column_stack((t, l, t+32, l+32))
    return F, g, y, w, k


@unittest.skipUnless(external_fast.HAS_NATIVE, "Build libexternal_fast before native checks")
class TestExternalFast(unittest.TestCase):
    def test_binary_all_512_triples(self):
        bits = ((np.arange(8)[:, None] >> np.arange(3)) & 1).astype('uint8')
        F = np.broadcast_to(bits[:, None], (8, 64, 3))
        g = np.repeat(bits, 8, axis=0)
        y = np.tile(bits, (8, 1))
        boxes = np.array([[i, 0, i+1, 3] for i in range(64)])
        compare(F, g, y, boxes, 2)

    def test_all_classes_ragged_repeated_windows(self):
        rng = np.random.default_rng(13053)
        for k in range(1, 8):
            h, w = 11, 23
            F = rng.integers(0, k, (6, h, w), dtype=np.int64)
            g, y = rng.integers(0, k, (2, h, w), dtype=np.int64)
            y[rng.random(y.shape) < .23] = 255
            g[y == 255] = 2**36
            F[:, y == 255] = -900
            t, b = np.sort(rng.integers(0, h+1, (2, 143)), axis=0)
            l, r = np.sort(rng.integers(0, w+1, (2, 143)), axis=0)
            boxes = np.vstack(([0, 0, h, w], np.array([t, l, b, r]).T, [0, 0, h, w]))
            # Non-contiguous maps, swapped byte order, non-native window dtype.
            compare(F[::-1, :, ::-1], g[:, ::-1].astype('>u8'), y[:, ::-1],
                    boxes.astype('>u4')[::-1], np.int32(k))

    def test_interior_only_and_unaligned_arrays(self):
        # Queries omit the image border. Some internal gaps contain many pixels.
        z = np.ndarray((4, 12, 17), dtype=np.int32, buffer=bytearray(4*12*17*4+1), offset=1)
        z[:] = np.random.default_rng(2178).integers(0, 4, z.shape)
        windows = [[2, 4, 10, 15], [9, 8, 10, 15], [9, 8, 9, 12], [2, 12, 9, 15]]
        compare(z[:2], z[2], z[3], windows, 4)

    def test_degenerate_distributions_and_void(self):
        y = np.array([[0, 0, 0, 0, 0, 0], [255]*6], dtype='uint8')
        z = np.zeros_like(y)
        f = np.array([[0, 0, 1, 1, 2, 2], [4]*6], dtype='uint8')
        boxes = np.array([[0, 0, 2, 6], [0, 3, 0, 6], [1, 0, 2, 6],
                          [0, 1, 1, 2], [0, 0, 1, 4], [0, 2, 1, 6], [2, 6, 2, 6]])
        F = np.stack([z, z+1, f, 2-f, np.minimum(f, 1)])
        for g in (z, z+1, f, 2-f, 1-np.minimum(1, f)):
            compare(F, g, y, boxes, 3)
        compare(F, f, np.full_like(y, 255), boxes, 3)

    def test_counts_above_uint16_and_nearly_constant_predictions(self):
        y = np.zeros((257, 271), dtype='uint8')
        g = y.copy()
        g[0, 0] = 1
        F = np.stack([y, g, g, g, 1-g])
        F[2, -1, -1] = 1
        F[3, 0, 1:7] = 1
        boxes = [[0, 0, 257, 271], [0, 0, 256, 256], [1, 0, 257, 271]]
        compare(F, g, y, boxes, 2)

    def test_realistic_shapes_on_synthetic_inputs(self):
        compare(*make_bank(20, 7, True))
        compare(*make_bank(40, 2, True))
        compare(*make_bank(3, 7, False))

    def test_empty_dimensions(self):
        for m, h, w, n in [(0, 9, 3, 1), (4, 0, 2, 3), (3, 5, 0, 2), (2, 2, 2, 0)]:
            F = np.zeros((m, h, w), dtype=int)
            g = np.zeros((h, w), dtype=int)
            boxes = np.zeros((n, 4), dtype=int)
            output = external_fast.scores(F, g, g, boxes, 1)
            for x in output.values():
                self.assertEqual(x.shape, (m, n))
                self.assertTrue(np.isnan(x).all())


class TestBounds(unittest.TestCase):
    def test_errors_before_narrowing(self):
        f = np.zeros((2, 2, 2), dtype=np.int64)
        z = f[0]
        w = np.array([[0, 0, 2, 2]])
        for bad in (w + 2**32, w - 2**32, [[1, 0, 0, 2]], [[0, 0, 2, 3]], w[0]):
            with self.assertRaises(ValueError):
                external_fast.scores(f, z, z, bad, 2)
        for i in range(3):
            for v in (-1, 2, 2**32):
                args = [f, z, z, w, 2]
                args[i] = args[i] + v
                with self.assertRaises(ValueError):
                    external_fast.scores(*args)
        for i in range(4):
            args = [f, z, z, w, 2]
            args[i] = args[i].astype(float)
            with self.assertRaises(TypeError):
                external_fast.scores(*args)
        for k in [0, 8]:
            with self.assertRaises(ValueError):
                external_fast.scores(f, z, z, w, k)
        with self.assertRaises(TypeError):
            external_fast.scores(f, z, z, w, 2.0)
        with self.assertRaises(ValueError):
            external_fast.scores(z, z, z, w, 2)
        with self.assertRaises(ValueError):
            external_fast.scores(f, z[:, :1], z, w, 2)


def benchmark():
    for m, k, regular in [(20, 7, True), (40, 2, True), (20, 7, False)]:
        args = make_bank(m, k, regular)
        error = compare(*args)  # parity first, also warms both code paths
        def timed(fn, repeats):
            elapsed = []
            for _ in range(repeats):
                start = perf_counter()
                fn(*args)
                elapsed.append((perf_counter()-start) * 1000)
            return np.median(elapsed)
        python_ms, native_ms = timed(original, 5), timed(external_fast.scores, 15)
        print(f"synthetic 128x128 M={m} K={k} N={len(args[3])} regular={regular} "
              f"max_abs={error:.3g} reference_ms={python_ms:.3f} native_ms={native_ms:.3f} "
              f"speedup={python_ms/native_ms:.2f}x")


if __name__ == "__main__":
    if not external_fast.HAS_NATIVE:
        raise SystemExit(f"Missing {external_fast._PATH}. Compile first, see src/external_fast.py")
    if sys.argv[1:] == ["--benchmark"]:
        benchmark()
    else:
        unittest.main()
