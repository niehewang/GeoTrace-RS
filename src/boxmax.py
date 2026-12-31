"""Maximum nonnegative weight of an all-true rectangle in each map."""

import ctypes as ct
import operator
from pathlib import Path
import sys

import numpy as np


def _load_native():
    ext = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
    path = Path(__file__).resolve().with_name("boxmax_native" + ext)
    if not path.is_file():
        return None
    # A present but unloadable binary is an error, never a silent fallback.
    call = ct.CDLL(str(path)).boxmax_best
    ptr = np.ctypeslib.ndpointer
    flags = ("C_CONTIGUOUS", "ALIGNED")
    box = ptr(dtype=np.int32, ndim=2, flags=flags)
    call.argtypes = [ptr(dtype=np.bool_, ndim=3, flags=flags), ptr(dtype=np.float64, flags=flags),
                     *([ct.c_int32] * 5), ptr(dtype=np.float64, ndim=1, flags=flags), box, box]
    call.restype = ct.c_int
    return call


_NATIVE = _load_native()
HAS_NATIVE = _NATIVE is not None
_TOL = np.longdouble(1e-8)


def _candidates(mask, side):
    h, w = mask.shape
    heights = [0] * w
    for y in range(h):
        stack = []
        for x in range(w + 1):
            level = 0
            if x < w:
                level = heights[x] + 1 if mask[y, x] else 0
                heights[x] = level
            left = x
            while stack and stack[-1][1] > level:
                left, old = stack.pop()
                if old >= side and x - left >= side:
                    yield (y + 1 - old, left, y + 1, x)
            if level and (not stack or stack[-1][1] < level):
                stack.append((left, level))


def _python(match, weights, side, scores, outer, core):
    for i, mask in enumerate(match):
        weight = weights if weights.ndim == 2 else weights[i]
        prefix = np.pad(np.where(mask, weight, 0).astype(np.longdouble), ((1, 0), (1, 0)))
        with np.errstate(over="ignore"):
            prefix.cumsum(axis=1, out=prefix)
            prefix.cumsum(axis=0, out=prefix)
        if not np.isfinite(prefix[-1, -1]):
            raise OverflowError("weight prefix sum overflow")
        if not prefix[-1, -1]:
            continue
        counts = np.pad(mask & (weight > 0), ((1, 0), (1, 0))).astype(np.int64)
        counts.cumsum(axis=1, out=counts)
        counts.cumsum(axis=0, out=counts)

        def total(box):
            t, l, b, r = box
            if counts[b, r] - counts[b, l] == counts[t, r] - counts[t, l]:
                return np.longdouble(0)
            return (prefix[b, r] - prefix[b, l]) - (prefix[t, r] - prefix[t, l])

        peak = max((total(box) for box in _candidates(mask, side)), default=0)
        if peak <= 0:
            continue
        if peak > np.finfo(np.float64).max:
            raise OverflowError("maximum sum exceeds float64")
        area = 0
        selected = None
        for box in _candidates(mask, side):
            t, l, b, r = box
            size = (b - t) * (r - l)
            if size < area or (size == area and box >= selected):
                continue
            value = total(box)
            if value > 0 and peak - value <= _TOL:
                area, selected = size, box
        t, l, b, r = selected
        ys, xs = np.nonzero(weight[t:b, l:r] > 0)
        scores[i] = peak
        outer[i] = selected
        core[i] = (t + ys.min(), l + xs.min(), t + ys.max() + 1, l + xs.max() + 1)


def best(match, weights, min_side=8):
    """Return (scores, outer, core), with half-open (top, left, bottom, right).

    match is a boolean array of shape (M,H,W). Nonnegative weights can have
    shape (H,W) or (M,H,W). Both side lengths of outer must be at least
    min_side. Scores are the global maxima. Among positive boxes within 1e-8
    of each maximum, choose largest area then lexicographically first box.
    Core tightly encloses the positive weights in outer. A zero maximum or
    infeasible plane gives a zero score and two (0,0,0,0) boxes.
    """
    if isinstance(min_side, (bool, np.bool_)):
        raise TypeError("min_side must be an integer")
    side = operator.index(min_side)
    if side <= 0:
        raise ValueError("min_side must be positive")
    mask = np.asarray(match)
    raw = np.asarray(weights)
    if mask.ndim != 3 or mask.dtype != np.bool_:
        raise TypeError("match must be a boolean (M,H,W) array")
    m, h, w = mask.shape
    if raw.shape not in ((h, w), mask.shape):
        raise ValueError("weights must have shape (H,W) or (M,H,W)")
    if raw.dtype.kind not in "buif":
        raise TypeError("weights must be real numeric values")
    if max(mask.shape) >= np.iinfo(np.int32).max:
        raise OverflowError("dimensions must be smaller than INT32_MAX")
    mask = np.require(mask, requirements=["C", "A"])
    with np.errstate(over="ignore", under="ignore"):
        value = np.require(raw, dtype=np.float64, requirements=["C", "A"])
    if not np.isfinite(value).all() or (raw < 0).any():
        raise ValueError("weights must be finite and nonnegative in float64")
    if raw.dtype.itemsize > 8 and ((raw > 0) & (value == 0)).any():
        raise ValueError("positive weight underflows float64")
    scores = np.zeros(m, dtype=np.float64)
    outer = np.zeros((m, 4), dtype=np.int32)
    core = np.zeros_like(outer)
    if m and side <= min(h, w):
        if _NATIVE is None:
            _python(mask, value, side, scores, outer, core)
        else:
            status = _NATIVE(mask, value, m, h, w, int(value.ndim == 2), side,
                             scores, outer, core)
            if status == 2:
                raise OverflowError("weight prefix sum or maximum overflow")
            if status == 3:
                raise MemoryError("boxmax workspace allocation failed")
            if status != 0:
                raise RuntimeError(f"boxmax_native returned status {status}")
    return scores, outer, core
