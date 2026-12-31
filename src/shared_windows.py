"""Privileged external controls with the F proposal pool shared by all IDs.

compare(bank, g, y, nclass) returns {name: (peaks, locations, kernels)} for
compare.record. No source, ground-truth route or target mask enters the API.
All registered identities share every proposal in the pooled comparison.
"""
from functools import lru_cache
from operator import index
from typing import NamedTuple

import numpy as np
from scipy.ndimage import uniform_filter

if __package__:
    from . import boxmax, exact_integer, external, external_fast
else:
    import boxmax, exact_integer, external, external_fast


SIDES = (16, 24, 32, 48, 64, 96, 128)
NAMES = external_fast.NAMES
TOL = 1e-8


class Proposals(NamedTuple):
    """Three sets of half-open rectangles, each (M,4), one row per ID.

    outer and area are unexpanded search rectangles. final is already in the
    reported map coordinates. A row of four zeros means no proposal.
    """
    outer: np.ndarray
    final: np.ndarray
    area: np.ndarray


@lru_cache(maxsize=16)
def _grid(h, w):
    table = np.array([(t, l, t+s, l+s) for s in SIDES
                      for t in range(0, h+1-s, 8) for l in range(0, w+1-s, 8)],
                     dtype=np.int32).reshape(-1, 4)
    table.flags.writeable = False
    return table


def _expand(q, k, h, w):
    radius = k//2
    offset = np.array([-radius, -radius, radius, radius], dtype=np.int64)
    result = np.clip(q + offset, 0, [h, w, h, w]).astype(np.int32)
    result[~q.any(1)] = 0
    return result


def propose(f, g, k):
    """Compute the three proposals separately for one operator.

    F follows trace.field with radius 5 and trace.trace with min side 8.
    area is the strict-match comparator in witness.estimate, not F's
    alternative 'area_erased'. No truth labels are used for proposals.
    """
    f, g, k = np.asarray(f), np.asarray(g), index(k)
    if f.ndim != 3 or not len(f) or f.shape[1:] != g.shape or k < 1 or k%2 == 0:
        raise ValueError("expected M x H x W bank, H x W product and positive odd k")
    m,h,w = f.shape
    matches = f == g
    count = matches.sum(axis=0)
    d = (m-count)/m
    density = 1 + np.maximum(0, 121*uniform_filter(d, size=11, mode='constant'))
    weight = np.where(count > 0, d/density, 0.)
    _, outer, core = boxmax.best(matches | (count == 0), weight, 8)
    final, _ = exact_integer.best(_expand(core, k, h, w), _expand(outer, k, h, w))
    _, area, _ = boxmax.best(matches, np.ones((h, w)), 8)
    return Proposals(outer, final.astype(np.int32), area)


def _valid_boxes(a, m, h, w):
    a = np.asarray(a)
    if a.shape != (m,4) or a.dtype.kind not in 'iu':
        raise ValueError("each proposal array must be M x 4 and integer")
    valid = a.any(1)
    t,l,b,r = a.T
    if np.any(valid & ((t < 0) | (l < 0) | (b > h) | (r > w) | (b <= t) | (r <= l))):
        raise ValueError("invalid proposal rectangle")
    return a[valid].astype(np.int32, copy=False)


def pool(shape, k, proposals):
    """Return scoring boxes, reported boxes, and the length of the grid prefix.

    Deduplicate by (scoring box, reported box). A scoring rectangle may have
    two reports if it also appears as an already-corrected final location.
    The pool is a deterministic function of geometry, not registration order.
    """
    m,h,w = map(index, shape)
    k = index(k)
    if min(m,h,w,k) < 1 or k%2 == 0:
        raise ValueError("invalid bank dimensions or operator")
    outer, final, area = (_valid_boxes(a, m, h, w) for a in proposals)
    grid = _grid(h, w)
    raw = np.concatenate((grid, outer, area))
    evaluated = np.concatenate((raw, final))
    reported = np.concatenate((_expand(raw, k, h, w), final))
    if len(evaluated) == len(grid):
        return evaluated, reported, len(grid)
    # Keep the fixed grid intact, then append lexicographically sorted extras.
    # np.unique returns unique records sorted by all eight coordinates.
    unique, first = np.unique(np.column_stack((evaluated, reported)), axis=0, return_index=True)
    extras = unique[first >= len(grid)]
    return (np.concatenate((grid, extras[:, :4])),
            np.concatenate((reported[:len(grid)], extras[:, 4:])), len(grid))


def _window_scores(f, g, y, w, classes):
    if external_fast.HAS_NATIVE and classes <= 7:
        return external_fast.scores(f, g, y, w, classes)
    # Same definitions when running pure Python controls or >7 classes.
    rows = [external.scores(one, g, y, w, classes) for one in f]
    return {key:np.stack([row[key] for row in rows]) for key in NAMES}


def _variants(q):
    """Fixed-window raw and standardized measures with symmetric missingness."""
    # Deterministic reduction order prevents a permutation changing a close tie.
    sorted_q = np.sort(q, axis=0)
    available = np.isfinite(sorted_q)
    n = available.sum(axis=0)
    denominator = np.maximum(n, 1)
    avg = np.where(available, sorted_q, 0.).sum(axis=0) / denominator
    sd = np.sqrt(np.where(available, (sorted_q-avg)**2, 0.).sum(axis=0) / denominator)
    eligible = np.isfinite(q)
    z = (q-avg)/(sd+.001)
    return (np.where(eligible, q, -np.inf),
            np.where(eligible & (n >= max(3, len(q)//2)), z, -np.inf))


def _priority(boxes, operators, indices):
    # Larger reported area, smaller operator, then reported coordinates.
    # Exact geometrical duplicates have identical outputs regardless of order.
    q = boxes[indices].astype(np.int64)
    area = (q[:,2]-q[:,0]) * (q[:,3]-q[:,1])
    order = np.lexsort((q[:,3], q[:,2], q[:,1], q[:,0], operators[indices], -area))
    return indices[order]


def _choose(values, boxes, operators, order):
    if not len(order):
        return (np.full(len(values), -100.), np.zeros((len(values),4), dtype=np.int32),
                np.zeros(len(values), dtype=np.int32))
    ranked = values[:,order]
    peak = ranked.max(axis=1)
    # Refer every tie to the global peak. This avoids chains of near-ties.
    idx = order[(ranked >= peak[:,None]-TOL).argmax(axis=1)]
    loc = boxes[idx].copy()
    op = operators[idx].copy()
    missing = ~np.isfinite(peak)
    peak[missing] = -100.
    loc[missing] = 0
    op[missing] = 0
    return peak, loc, op


def compare(bank, g, y, nclass, proposals=None, *, include_grid=False, diagnostics=None,
            map_only_full=False):
    """Return raw and standardized comparisons, symmetric in the M identities.

    bank is a sequence of (positive odd operator size, M x H x W arrays).
    g, y are H x W. y=255 excludes a pixel from all external scores.
    With map_only_full=True only the four label-dependent methods use
    the annotation mask. All other scores have access to the complete map.
    proposals may map every k to already computed Proposals for that k.
    include_grid adds a 20-method matched control without any F proposals.
    diagnostics, if supplied, is populated with per-k candidate counts.
    """
    bank = [(index(k), np.asarray(f)) for k,f in bank]
    g, y, classes = np.asarray(g), np.asarray(y), index(nclass)
    if not bank or g.ndim != 2 or g.shape != y.shape or min(g.shape) < 1:
        raise ValueError("expected a bank and two matching H x W arrays")
    if not 1 <= classes <= 255 or g.dtype.kind not in 'iu' or y.dtype.kind not in 'iu':
        raise ValueError("integer labels and 1 to 255 classes required")
    if bank[0][1].ndim != 3 or not len(bank[0][1]):
        raise ValueError("expected nonempty M x H x W bank")
    m = len(bank[0][1])
    kernels = {k for k,_ in bank}
    if len(kernels) != len(bank) or any(k <= 0 or k%2 == 0 for k in kernels):
        raise ValueError("operators must be distinct positive odd integers")
    if proposals is not None and set(proposals) != kernels:
        raise ValueError("provide per-model proposals for every kernel")
    locations, operators, measures, grid_indices = [], [], [], []
    offset = 0
    for k,f in sorted(bank, key=lambda pair:pair[0]):
        if f.shape != (m, *g.shape) or f.dtype.kind not in 'iu':
            raise ValueError("operator maps must have the same integer M x H x W shape")
        proposed = propose(f, g, k) if proposals is None else proposals[k]
        scored, loc, ngrid = pool(f.shape, k, proposed)
        locations.append(loc)
        operators.append(np.full(len(loc), k, dtype=np.int32))
        grid_indices.append(np.arange(offset, offset + ngrid))
        offset += len(loc)
        part = _window_scores(f, g, y, scored, classes)
        if map_only_full and np.any(y==255):
            full = _window_scores(f, g, np.zeros_like(y), scored, classes)
            for name in NAMES:
                if name not in ('AKH','SAC-source','FBI3070','EC'):
                    part[name] = full[name]
        measures.append(part)
        if diagnostics is not None:
            diagnostics[k] = {'grid':ngrid, 'extra_pairs':len(loc)-ngrid, 'total':len(loc)}
    boxes, ops = np.concatenate(locations), np.concatenate(operators)
    scopes = [('Shared-', _priority(boxes, ops, np.arange(offset)))]
    if include_grid:
        scopes.append(('Grid-', _priority(boxes, ops, np.concatenate(grid_indices))))
    result = {}
    for key in NAMES:
        raw = np.concatenate([table[key] for table in measures], axis=1)
        for variant, values in zip(('', 'Z-'), _variants(raw)):
            for prefix, order in scopes:
                result[prefix+variant+key] = _choose(values, boxes, ops, order)
    return result
