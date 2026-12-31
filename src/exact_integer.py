"""Exact integer minimax IoU for an interval of nested axis-aligned boxes.

Standalone geometry only. Coordinates are (top, left, bottom, right), with
the last two endpoints excluded. No image, reference model or route is read.
"""
from math import isqrt

import numpy as np


def _ceil(numerator, denominator):
    return -(-numerator // denominator)


def _line(rows, w, dw_left, dw_right, width, area):
    """Maximize I/(area + target_area) along the free horizontal offset.

    rows gives (target height, intersection height) for all four choices
    of vertical endpoints. All divisions for scoring are deferred.
    """
    ow = w + dw_left + dw_right
    # Constant cap and coefficients of (w+y), (width-y), respectively.
    cn = cd = ln = ld = rn = rd = 1
    for height, overlap in rows:
        n, d = overlap * w, area + height * w
        if n * cd < cn * d:
            cn, cd = n, d
        n, d = overlap * width, area + height * ow
        if n * cd < cn * d:
            cn, cd = n, d
        d = area + height * (w + dw_left)
        if overlap * ld < ln * d:
            ln, ld = overlap, d
        d = area + height * (w + dw_right)
        if overlap * rd < rn * d:
            rn, rd = overlap, d

    lo = max(0, width - w - dw_right)
    hi = min(dw_left, width - w)
    # Find the first offset where the increasing function exceeds the
    # decreasing function. lo and hi+1 are both possible answers.
    a, b = lo, hi + 1
    rising, falling = ln * rd, rn * ld
    while a < b:
        mid = (a + b) // 2
        if rising * (w + mid) > falling * (width - mid):
            b = mid
        else:
            a = mid + 1

    # Only the two adjacent integer offsets can maximize the uncapped peak.
    if a == lo:
        n, d = rn * (width - a), rd
    else:
        n, d = ln * (w + a - 1), ld
        if a <= hi and rn * (width - a) * d > n * rd:
            n, d = rn * (width - a), rd
    if cn * d < n * cd:
        n, d = cn, cd
    # The cap can create a plateau. The largest feasible leftward shift
    # is lexicographically first, including when the uncapped peak ties.
    y = min(hi, width - _ceil(n * rd, d * rn))
    return n, d, y


def _solve(core, outer):
    if core == outer == (0, 0, 0, 0):
        return core, 0.0
    t, l, b, r = core
    top, left, bottom, right = outer
    if not (top <= t < b <= bottom and left <= l < r <= right):
        raise ValueError("expected nested boxes of positive area or paired zero boxes")
    if core == outer:
        return core, 1.0
    h, w = b - t, r - l
    oh, ow = bottom - top, right - left
    dt, dl, db, dr = t - top, l - left, bottom - b, right - r
    small, large = h * w, oh * ow
    # Incumbent is z = I / (|P| + |R|) = IoU / (1 + IoU).
    bn, bd = small, small + large
    answer = core

    def consider(height, width, x):
        nonlocal bn, bd, answer
        rows = ((h, h), (oh, height), (h + dt, h + x), (h + db, height - x))
        n, d, y = _line(rows, w, dl, dr, width, height * width)
        difference = n * bd - bn * d
        if difference >= 0:
            p = (t - x, l - y, t - x + height, l - y + width)
            if difference > 0 or p < answer:
                bn, bd, answer = n, d, p

    # Seed feasible decisions around the geometric-mean height and width.
    # This only affects pruning, never which equal optima are allowed.
    h0, w0 = isqrt(h * oh), isqrt(w * ow)
    for height in range(h0, min(oh, h0 + 1) + 1):
        x = ((height - h) * dt + (oh - h) // 2) // max(1, oh - h)
        for width in range(w0, min(ow, w0 + 1) + 1):
            consider(height, width, x)

    for height in range(h, oh + 1):
        # The four targets obtained by taking each full axis from either
        # core or outer bound the widths of any tying or improving box.
        div = h * bd - bn * height
        if div <= 0:
            continue
        low = max(w, _ceil(bn * large, (bd - bn) * height),
                  _ceil(bn * h * ow, div))
        high = min(ow, small * (bd - bn) // (bn * height),
                   (bd * height * w - bn * oh * w) // (bn * height))
        for width in range(low, high + 1):
            area = height * width
            # Four more targets have a single extended vertical side.
            # Each demands a minimum vertical intersection height.
            top_need = max(_ceil(bn * (area + (h + dt) * w), bd * w),
                           _ceil(bn * (area + (h + dt) * ow), bd * width))
            bottom_need = max(_ceil(bn * (area + (h + db) * w), bd * w),
                              _ceil(bn * (area + (h + db) * ow), bd * width))
            xlo = max(0, height - h - db, top_need - h)
            xhi = min(dt, height - h, height - bottom_need)
            for x in range(xhi, xlo - 1, -1):
                consider(height, width, x)
    return answer, bn / (bd - bn)


def _coordinates(data):
    a = np.asarray(data)
    if a.ndim == 0 or a.shape[-1] != 4:
        raise ValueError("last dimension must contain four coordinates")
    if a.dtype.kind not in "iu":
        raise TypeError("box coordinates must be integers")
    if a.dtype.kind == "u" and a.size and int(a.max()) > np.iinfo(np.int64).max:
        raise OverflowError("coordinates must fit in signed int64")
    return a


def best(core, outer):
    """Return (boxes, values) maximizing the minimum IoU over nested boxes.

    Both inputs have matching integer shape (..., 4), including (4,) for
    a single pair. Each output box P satisfies core <= P <= outer in set
    inclusion. Minimize against every integer rectangle in that same family.
    Ties use the lexicographically smallest (top, left, bottom, right).
    Paired all-zero boxes represent no evidence and return zero with value 0.
    All other inputs must be nonempty nested rectangles.

    Decisions use exact Python integer ratios. Return boxes as int64 and
    worst-case IoUs as float64, with a scalar float for a single input.
    """
    c, o = _coordinates(core), _coordinates(outer)
    if c.shape != o.shape:
        raise ValueError("core and outer must have identical shapes")
    boxes = np.empty(c.shape, dtype=np.int64)
    values = np.empty(c.shape[:-1], dtype=np.float64)
    for i, (a, b) in enumerate(zip(c.reshape(-1, 4), o.reshape(-1, 4))):
        p, v = _solve(tuple(map(int, a)), tuple(map(int, b)))
        boxes.reshape(-1, 4)[i] = p
        values.flat[i] = v
    return boxes, (float(values) if values.ndim == 0 else values)
