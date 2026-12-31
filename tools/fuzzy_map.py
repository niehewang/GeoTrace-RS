"""Exploratory hard-label adaptation of Hagen (2003), Eq. 10 and Fig. 7.

Source: https://doi.org/10.1080/13658810210157822
Each center receives the minimum of the two directional, nearest-same-class
location similarities. The footprint is an in-image Euclidean disk of radius
four. The weight at distance d is 2**(-d/2), or zero if absent. No soft
category similarity, label mask, expected-agreement correction or kappa.
The search, per-window Z variant and optional global scores are evaluation
adaptations. Compute the field on whole maps before taking rectangle means.

Linux (from the repository root):
    g++ -O3 -std=c++17 -fPIC -shared tools/fuzzy_map.cpp -o tools/libfuzzy_map.so
    g++ -O3 -std=c++17 -fPIC -shared src/boxmax.cpp -o src/boxmax_native.so
    python -B -W error tests/test_fuzzy_map.py --require-native -v
No automatic compilation. A NumPy fallback is used if libfuzzy_map is absent.
Build boxmax_native for fast proposal generation. Do not enable fast-math.
"""
from __future__ import annotations

import ctypes as ct
import math
from operator import index
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
from src import shared_windows as sw


NAMES = ("Grid-Hagen", "Grid-Z-Hagen", "Shared-Hagen", "Shared-Z-Hagen")
GLOBAL_NAMES = ("Global-Hagen", "Global-Z-Hagen")
_EXT = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
_PATH = Path(__file__).resolve().with_name("libfuzzy_map"+_EXT)
_LIMIT = np.iinfo(np.int32).max


def _load(path):
    call = ct.CDLL(str(path)).hagen_map_v1
    u8 = np.ctypeslib.ndpointer(dtype=np.uint8, flags=("C_CONTIGUOUS", "ALIGNED"))
    call.argtypes = [u8, u8, ct.c_int32, ct.c_int32, ct.c_int32, ct.c_void_p,
                     ct.c_int32, ct.c_void_p, ct.c_void_p]
    call.restype = ct.c_int
    return call


_NATIVE = _load(_PATH) if _PATH.is_file() else None
HAS_NATIVE = _NATIVE is not None


def _labels(x, ndim):
    x = np.asarray(x)
    if x.ndim != ndim or not x.size or x.dtype.kind not in "iu":
        raise ValueError("expected nonempty integer label arrays")
    if x.max() >= 255 or (x.dtype.kind == "i" and x.min() < 0):
        raise ValueError("labels must be in 0..254, 255 is reserved for out-of-map padding")
    if max(x.shape) > _LIMIT or x.shape[-2]*x.shape[-1] > _LIMIT:
        raise OverflowError("each map and dimension must fit signed int32")
    return np.require(x, dtype=np.uint8, requirements=("C", "A"))


def _numpy_field(f, g):
    """Offset slicing, independent of the padded native implementation."""
    _, h, w = f.shape
    first = f == g
    second = first.copy()
    values = first.astype(np.float64)
    for squared in (1, 2, 4, 5, 8, 9, 10, 13, 16):
        for dy in range(max(-4, 1-h), min(h, 5)):
            for dx in range(max(-4, 1-w), min(w, 5)):
                if dy*dy+dx*dx != squared:
                    continue
                center = (slice(max(0, -dy), min(h, h-dy)), slice(max(0, -dx), min(w, w-dx)))
                other = (slice(max(0, dy), min(h, h+dy)), slice(max(0, dx), min(w, w+dx)))
                here, there = (slice(None), *center), (slice(None), *other)
                first[here] |= f[here] == g[other]
                second[here] |= f[there] == g[center]
        values[first & second & (values == 0)] = 2.**(-.5*math.sqrt(squared))
    return values


def _compute(f, g, windows=None):
    """Inputs are contiguous, validated uint8 arrays. None returns the full field."""
    if f.shape[1:] != g.shape:
        raise ValueError("bank and product dimensions differ")
    if windows is not None:
        windows = np.asarray(windows)
        if windows.ndim != 2 or windows.shape[1] != 4 or windows.dtype.kind not in "iu":
            raise ValueError("windows must be N x 4 integers")
        t, l, b, r = windows.T
        if np.any((t < 0) | (l < 0) | (t >= b) | (l >= r) | (b > g.shape[0]) | (r > g.shape[1])):
            raise ValueError("empty, reversed or out-of-bounds window")
        if len(windows) > _LIMIT:
            raise OverflowError("window count exceeds signed int32")
        if not len(windows):
            return np.empty((len(f), 0), dtype=np.float64)
        windows = np.require(windows, dtype=np.int32, requirements=("C", "A"))
    if _NATIVE is None:
        values = _numpy_field(f, g)
        if windows is None:
            return values
        prefix = np.pad(values, ((0, 0), (1, 0), (1, 0))).cumsum(2, dtype=np.longdouble)
        prefix.cumsum(1, out=prefix)
        t, l, b, r = windows.T
        sums = (prefix[:, b, r]-prefix[:, b, l]) - (prefix[:, t, r]-prefix[:, t, l])
        return np.clip(sums/((b-t)*(r-l)), 0., 1.).astype(np.float64)
    if windows is None:
        result = np.empty(f.shape, dtype=np.float64)
        status = _NATIVE(f, g, *f.shape, None, 0, result.ctypes.data, None)
    else:
        result = np.empty((len(f), len(windows)), dtype=np.float64)
        status = _NATIVE(f, g, *f.shape, windows.ctypes.data, len(windows), None, result.ctypes.data)
    if status == 2:
        raise MemoryError("Hagen native buffer allocation failed")
    if status:
        raise RuntimeError(f"hagen_map_v1 returned {status}")
    return result


def field(bank_maps, product):
    """Return float64 (M,H,W) for integer (M,H,W) and (H,W) inputs, primary M=20.

    Fully matching centers have value one. Both directions must have an
    in-bounds match. The opposite directions need not use the same offset.
    """
    return _compute(_labels(bank_maps, 3), _labels(product, 2))


def evaluate(bank, product, *, include_global=False):
    """primary list of (k,MxHxW), product HxW -> {key: (peak, reported_box, k)}.

    Four default keys follow NAMES. Optional Global-Hagen and Global-Z-Hagen
    use only the whole unfiltered map (k=1), never other operators. The shared
    controls use the exact same proposal generator, grid, deduplication, Z
    transform, ranking tolerance and tie order as src.shared_windows.compare.
    The function receives no route, annotation, source ID or coverage mask.
    """
    g = _labels(product, 2)
    bank = [(index(k), np.asarray(f)) for k, f in bank]
    kernels = {k for k, _ in bank}
    if not bank or len(kernels) != len(bank) or any(k <= 0 or k > _LIMIT or k%2 == 0 for k in kernels):
        raise ValueError("provide distinct positive odd operators")
    if include_global and 1 not in kernels:
        raise ValueError("global controls require the raw k=1 bank")
    h, w = g.shape
    measured, locations, operators, grid_indices = [], [], [], []
    offset, m = 0, None
    global_mean = None
    for k, maps in sorted(bank, key=lambda z: z[0]):
        f = _labels(maps, 3)
        if m is None:
            m = len(f)
        if f.shape != (m, h, w):
            raise ValueError("every bank must have the same M x H x W shape")
        proposals = sw.propose(f, g, k)
        scoring, reported, ngrid = sw.pool(f.shape, k, proposals)
        if include_global and k == 1:
            augmented = np.vstack((scoring, np.array([[0, 0, h, w]], dtype=np.int32)))
            values = _compute(f, g, augmented)
            global_mean = values[:, -1:]
            values = values[:, :-1]
        else:
            values = _compute(f, g, scoring)
        measured.append(values)
        locations.append(reported)
        operators.append(np.full(len(reported), k, dtype=np.int32))
        grid_indices.append(np.arange(offset, offset+ngrid))
        offset += len(reported)
    boxes = np.concatenate(locations)
    ops = np.concatenate(operators)
    variants = sw._variants(np.concatenate(measured, axis=1))
    result = {}
    for scope, indices in (("Grid-", np.concatenate(grid_indices)), ("Shared-", np.arange(offset))):
        order = sw._priority(boxes, ops, indices)
        for variant, vals in zip(("", "Z-"), variants):
            result[scope+variant+"Hagen"] = sw._choose(vals, boxes, ops, order)
    if include_global:
        whole = np.array([[0, 0, h, w]], dtype=np.int32)
        for key, vals in zip(GLOBAL_NAMES, sw._variants(global_mean)):
            result[key] = sw._choose(vals, whole, np.ones(1, dtype=np.int32), np.array([0]))
    return result
