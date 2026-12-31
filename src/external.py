"""Hard-label window comparisons for co-registered source and product maps.

Each pixel of a delivered map supplies one fixed response.
FBI3070 reweights correctness strata and ModelDiff-natural uses all pixel pairs.
All scores are larger for greater similarity. NaN means unavailable evidence.
"""

from operator import index

import numpy as np


def _divide(x, y):
    out = np.full(np.broadcast_shapes(np.shape(x), np.shape(y)), np.nan)
    return np.divide(x, y, out=out, where=(y > 0))


def _binary_entropy(p):
    q = 1.0 - p
    # Define 0 log(0) = 0 without emitting divide-by-zero warnings.
    return -(p * np.log(np.where(p > 0, p, 1.0))
             + q * np.log(np.where(q > 0, q, 1.0)))


def _fbi(n, errors, both_correct, only_g_correct):
    # Conditional g-hit probabilities in source-correct/source-wrong strata.
    p = _divide(both_correct, n - errors)
    q = _divide(only_g_correct, errors)
    h_g = _binary_entropy(.3 * p + .7 * q)
    mi = h_g - .3 * _binary_entropy(p) - .7 * _binary_entropy(q)
    sim = _divide(mi, np.minimum(_binary_entropy(.3), h_g))
    # Constant suspect correctness and absent source strata have no entropy.
    g_hits = both_correct + only_g_correct
    sim[(g_hits == 0) | (g_hits == n) | (errors == 0) | (errors == n)] = np.nan
    return np.clip(sim, 0.0, 1.0)


def _tables(f, g, y, valid, windows, classes):
    """Counts for the f-by-g contingency, source errors, and g-only hits.

    A bin encodes (f, g, f != y). One additional binary plane is needed
    because the f != y stratum does not determine whether g was correct.
    Build integral images only for occupied bins, in bounded batches.
    """
    t, l, b, r = windows.T
    h, w = y.shape
    bins = 2 * classes * classes
    ids = np.full((h, w), -1, dtype=np.int32)
    fv, gv, yv = f[valid].astype(np.int32), g[valid].astype(np.int32), y[valid]
    ids[valid] = (fv * classes + gv) * 2 + (fv != yv)
    only_g = valid & (g == y) & (f != y)
    out = np.zeros((len(t), bins + 1), dtype=np.float64)
    active = np.flatnonzero(np.bincount(ids[valid], minlength=bins))
    active = np.append(active, bins)
    dtype = np.int32 if y.size <= np.iinfo(np.int32).max else np.int64
    batch = max(1, min(64, 2_000_000 // ((h + 1) * (w + 1))))
    for start in range(0, len(active), batch):
        keys = active[start:start + batch]
        sat = np.zeros((len(keys), h + 1, w + 1), dtype=dtype)
        data = sat[:, 1:, 1:]
        np.equal(ids, keys[:, None, None], out=data)
        if keys[-1] == bins:
            data[-1] = only_g
        np.cumsum(data, axis=2, out=data, dtype=dtype)
        np.cumsum(data, axis=1, out=data, dtype=dtype)
        out[:, keys] = (sat[:, b, r] - sat[:, t, r]
                        - sat[:, b, l] + sat[:, t, l]).T
    return out[:, :-1].reshape(-1, classes, classes, 2), out[:, -1]


def _squared(a):
    return np.einsum("ij,ij->i", a, a)


def _pair_stats(joint):
    a, b = joint.sum(2), joint.sum(1)
    n = a.sum(1)
    a2, b2 = _squared(a), _squared(b)
    j2 = np.einsum("ijk,ijk->i", joint, joint)
    # One-hot cosine Gram matrices register equality of labels. Count
    # disagreements on ordered pairs, retaining the zero diagonal in n².
    sac = _divide(2 * j2 - a2 - b2, n * n)
    sac[(n < 2) | ((a2 == n * n) & (b2 == n * n))] = np.nan
    return n, a, b, a2, b2, j2, sac


def _cka(joint, a, b, n):
    # For row-wise one-hot predictions X, Y, X' H Y = joint - a b' / n.
    safe = np.maximum(n, 1.0)
    cross = joint - (a[:, :, None] * b[:, None, :]) / safe[:, None, None]
    numerator = np.einsum("ijk,ijk->i", cross, cross)

    def norm_sq(m):
        within = -(m[:, :, None] * m[:, None, :]) / safe[:, None, None]
        k = np.arange(m.shape[1])
        within[:, k, k] += m
        return np.einsum("ijk,ijk->i", within, within)

    return np.clip(_divide(numerator, np.sqrt(norm_sq(a) * norm_sq(b))), 0, 1)


def _evaluate(table, g_only):
    wrong = table[..., 1]
    joint = table[..., 0] + wrong
    n, a, b, a2, b2, j2, sac = _pair_stats(joint)
    errors, *_, sac_wrong = _pair_stats(wrong)
    diag = np.diagonal(joint, axis1=1, axis2=2)
    matches = diag.sum(1)
    shared_error = np.trace(wrong, axis1=1, axis2=2)
    both_correct = matches - shared_error
    union = a + b - diag
    mean_iou = _divide((diag / np.maximum(union, 1)).sum(1),
                       (union > 0).sum(1))
    # Cohen's kappa for categorical predictions, and for binary correctness.
    expected = (a * b).sum(1)
    g_hits = both_correct + g_only
    both_status = both_correct + errors - g_only
    expected_status = (n - errors) * g_hits + errors * (n - g_hits)
    n2 = n * n
    return {
        "agreement": _divide(matches, n),
        "AKH": _divide(shared_error, errors),
        "SAC-normal": sac,
        "SAC-source": sac_wrong,
        "FBI3070": _fbi(n, errors, both_correct, g_only),
        "EC": _divide(n * both_status - expected_status, n2 - expected_status),
        "ModelDiff-natural": _divide(n2 - a2 - b2 + j2,
                                      np.sqrt((n2 - a2) * (n2 - b2))),
        "CKA": _cka(joint, a, b, n),
        "kappa": _divide(n * matches - expected, n2 - expected),
        "mIoU": mean_iou,
    }


def scores(f, g, y, windows, nclass):
    """Compute one float64 vector per method in input window order.

    f (source), g (candidate) and y (truth) are H-by-W integer maps with
    class ids 0..nclass-1. A value y=255 excludes that pixel from all scores,
    regardless of f or g. Windows are integer [top, left, bottom, right)
    rectangles. A zero-area or entirely ignored window has all NaNs.
    """
    f, g, y, windows = map(np.asarray, (f, g, y, windows))
    try:
        classes = index(nclass)
    except TypeError as exc:
        raise TypeError("nclass must be an integer") from exc
    if not 1 <= classes <= 255:
        raise ValueError("nclass must be in [1, 255] with 255 reserved for void")
    if f.ndim != 2 or g.shape != f.shape or y.shape != f.shape:
        raise ValueError("f, g and y must have the same H x W shape")
    if windows.ndim != 2 or windows.shape[1] != 4:
        raise ValueError("windows must have shape (N, 4)")
    if any(v.dtype.kind not in "iu" for v in (f, g, y, windows)):
        raise TypeError("maps and windows must have integer dtype")
    t, l, b, r = windows.T
    h, w = y.shape
    if np.any((t > b) | (l > r) | (t < 0) | (l < 0) | (b > h) | (r > w)):
        raise ValueError("window out of bounds or reversed")
    valid = y != 255
    for name, arr in (("f", f), ("g", g), ("y", y)):
        if np.any(valid & ((arr < 0) | (arr >= classes))):
            raise ValueError(f"{name} has invalid class id on a valid pixel")
    # Remove unused classes, preserving equality of labels across maps.
    if classes > 32:
        used = np.unique(np.concatenate((f[valid].astype(int), g[valid].astype(int))))
        if len(used) < classes:
            lookup = np.full(256, 254, dtype=np.int32)
            lookup[used] = np.arange(len(used))
            # A valid truth class absent from both predictions must stay
            # different from all retained classes.
            f, g, y = (lookup[np.where(valid, arr, 255).astype(int)]
                       for arr in (f, g, y))
            classes = max(1, len(used))
    # Guard against allocating a large window-by-class-pair tensor.
    step = max(1, 1_000_000 // (classes * classes))
    if len(windows) <= step:
        return _evaluate(*_tables(f, g, y, valid, windows, classes))
    parts = [_evaluate(*_tables(f, g, y, valid, windows[i:i + step], classes))
             for i in range(0, len(windows), step)]
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
