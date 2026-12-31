"""Signed maximum subrectangle search with exact minimum-side constraints."""

import ctypes as ct
import operator
from pathlib import Path
import sys

import numpy as np


def _load_native():
    suffix = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
    path = Path(__file__).resolve().with_name("softbox_native" + suffix)
    if not path.is_file():
        return None
    call = ct.CDLL(str(path)).softbox_best
    ptr = np.ctypeslib.ndpointer
    flags = ("C_CONTIGUOUS", "ALIGNED")
    call.argtypes = [ptr(dtype=np.float64, ndim=3, flags=flags), *([ct.c_int32] * 5),
                     ptr(dtype=np.float64, ndim=1, flags=flags),
                     ptr(dtype=np.int32, ndim=2, flags=flags)]
    call.restype = ct.c_int
    return call


_NATIVE = _load_native()
HAS_NATIVE = _NATIVE is not None
_TOL = 1e-8


def _python(values, side, transpose, scores, boxes):
    """Small-input fallback. Prefix minima find scores, then stack scans settle ties."""
    _, h, w = values.shape
    for i, plane in enumerate(values):
        with np.errstate(over="raise", invalid="raise"):
            try:
                prefix = np.pad(plane, ((1, 0), (1, 0)))
                prefix.cumsum(axis=1, out=prefix)
                prefix.cumsum(axis=0, out=prefix)
                maxima = []
                for t in range(h-side+1):
                    band = prefix[t+side:] - prefix[t]
                    lows = np.minimum.accumulate(band[:, :-side], axis=1)
                    maxima.append(np.max(band[:, side:] - lows, axis=1))
                peak = max(x.max() for x in maxima)
            except FloatingPointError as exc:
                raise OverflowError("float64 prefix or interval sum overflow") from exc
        if peak <= _TOL:
            continue
        area, winner = 0, None
        for t, row in enumerate(maxima):
            for offset in np.flatnonzero(peak - row <= _TOL):
                b = t + side + int(offset)
                p = prefix[b] - prefix[t]
                stack = []
                for left in range(w - side + 1):
                    if not stack or p[left] < p[stack[-1]]:
                        stack.append(left)
                for right in range(w, side-1, -1):
                    while stack:
                        left = stack[-1]
                        if right-left < side:
                            stack.pop()
                            continue
                        if peak - (p[right]-p[left]) > _TOL:
                            break
                        stack.pop()
                        new = (b-t)*(right-left)
                        q = (left,t,right,b) if transpose else (t,left,b,right)
                        if new > area or (new == area and q < winner):
                            area, winner = new, q
        if winner is None:
            raise ArithmeticError("failed to recover a maximizing rectangle")
        scores[i], boxes[i] = peak, winner


def best(value, min_side=8):
    """Return float64 scores[M] and int32 half-open boxes[M,4] in (t,l,b,r) order.

    Inputs are finite real scores of shape (M,H,W). Both sides must be at
    least min_side. An infeasible map or a peak <= 1e-8 returns zeros.
    Otherwise retain the peak and, within absolute 1e-8 of it, select the
    largest area followed by the lexicographically smallest original box.
    Time O(M min(H,W)^2 max(H,W)), scratch O(HW) per active model.
    """
    if isinstance(min_side, (bool, np.bool_)):
        raise TypeError("min_side must be an integer")
    side = operator.index(min_side)
    if side < 1:
        raise ValueError("min_side must be positive")
    raw = np.asarray(value)
    if raw.ndim != 3:
        raise ValueError("value must have shape (M,H,W)")
    if raw.dtype.kind not in "buif":
        raise TypeError("value must be real numeric data")
    if max(raw.shape) >= np.iinfo(np.int32).max:
        raise OverflowError("dimensions must be smaller than INT32_MAX")
    transpose = raw.shape[1] > raw.shape[2]
    if transpose:
        raw = raw.transpose(0, 2, 1)
    with np.errstate(over="ignore"):
        values = np.require(raw, dtype=np.float64, requirements=["C", "A"])
    if not np.isfinite(values).all():
        raise ValueError("value must be finite in float64")
    m, h, w = values.shape
    scores = np.zeros(m, dtype=np.float64)
    boxes = np.zeros((m, 4), dtype=np.int32)
    if m and side <= h:
        if _NATIVE is None:
            _python(values, side, transpose, scores, boxes)
        else:
            status = _NATIVE(values, m, h, w, side, int(transpose), scores, boxes)
            if status == 2:
                raise OverflowError("float64 prefix or interval sum overflow")
            if status == 3:
                raise MemoryError("softbox workspace allocation failed")
            if status:
                raise RuntimeError(f"softbox_native returned status {status}")
    return scores, boxes
