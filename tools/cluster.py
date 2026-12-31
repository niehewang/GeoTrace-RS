"""Paired product contrasts over four fixed datasets. NumPy only.

    from tools.cluster import analyze
    report = analyze(rows, baseline="G", metrics=["gIoU", "TPR", "FPR"])

Each record contains dataset, group, source, optional bank, and metric
dictionaries for F and the baseline. A row is one paired product or route.
The two one-way bootstraps describe sensitivity to cluster composition.
Neither is joint inference over geographic areas, models and training sets.
"""
import argparse
import collections
from collections.abc import Mapping
import json
import math
import numbers
from pathlib import Path
import sys

import numpy as np


def _label(x, field):
    if isinstance(x, numbers.Integral) and not isinstance(x, bool):
        return str(x)
    if isinstance(x, str) and x and x == x.strip():
        return x
    raise ValueError(f"{field} must be an integer or a nonempty, trimmed string")


def _names(values, field):
    if isinstance(values, str):
        values = (values,)
    result = tuple(values)
    if not result or any(not isinstance(x, str) or not x or x != x.strip() for x in result):
        raise ValueError(f"{field} must contain nonempty strings")
    if len(result) != len(set(result)):
        raise ValueError(f"duplicate {field}")
    return result


def _value(x, field):
    if not isinstance(x, (numbers.Real, np.bool_)) or not math.isfinite(x):
        raise ValueError(f"{field} must contain finite real values")
    return float(x)


def _prepare(rows, baseline, metrics, datasets):
    if not isinstance(baseline, str) or not baseline or baseline in {
            'F','dataset','group','source','bank'}:
        raise ValueError("baseline must identify a distinct method field")
    expected = None if datasets is None else set(_names(datasets, 'datasets'))
    keys = None if metrics is None else _names(metrics, 'metrics')
    data = collections.defaultdict(list)
    for i, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"row {i} must be a mapping")
        missing = {'dataset','group','source','F',baseline} - row.keys()
        if missing:
            raise ValueError(f"row {i} missing {sorted(missing)}")
        ds = _label(row['dataset'], 'dataset')
        group = _label(row['group'], 'group')
        bank = None if 'bank' not in row else _label(row['bank'], 'bank')
        source = _label(row['source'], 'source')
        f,b = row['F'],row[baseline]
        if not isinstance(f, Mapping) or not isinstance(b, Mapping):
            raise ValueError(f"row {i} requires paired metric dictionaries")
        if keys is None:
            keys = tuple(sorted(_names(f, 'metrics')))
        if metrics is None and (set(f) != set(keys) or set(b) != set(keys)):
            raise ValueError(f"row {i} inconsistent metric sets")
        if any(k not in f or k not in b for k in keys):
            raise ValueError(f"row {i} missing a requested paired metric")
        fv = tuple(_value(f[k], f"row {i} F/{k}") for k in keys)
        bv = tuple(_value(b[k], f"row {i} {baseline}/{k}") for k in keys)
        data[ds].append((group, (bank,source), fv, bv))
    if len(data) != 4 or (expected is not None and set(data) != expected):
        raise ValueError("expected exactly four fixed datasets with all declared identities present")
    for ds, rows in data.items():
        if len({bank is None for _,(bank,_),_,_ in rows}) > 1:
            raise ValueError(f"{ds} mixes tagged and untagged model banks")
    return keys, {ds: data[ds] for ds in sorted(data)}


def _point(rows):
    n = len(rows)
    f = [r[2] for r in rows]
    b = [r[3] for r in rows]
    out = []
    for a,c in zip(zip(*f), zip(*b)):
        out.append([math.fsum(a)/n, math.fsum(c)/n, math.fsum(x-y for x,y in zip(a,c))/n])
    return np.asarray(out)


def _point_dict(keys, table):
    return {k:dict(F=float(f), baseline=float(b), difference=float(d))
            for k,(f,b,d) in zip(keys,table)}


def _clusters(rows, axis):
    """Return stable cluster names, counts and unnormalized paired sums."""
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[row[axis]].append([a-b for a,b in zip(row[2],row[3])])
    ids = sorted(grouped)
    counts = np.array([len(grouped[i]) for i in ids], dtype=np.int64)
    totals = np.array([[math.fsum(col) for col in zip(*grouped[i])] for i in ids])
    return ids, counts, totals


def _draw(table, reps, rng):
    """Sample whole clusters uniformly with replacement, then reweight by size."""
    _, counts, totals = table
    k = len(counts)
    if k == 1:
        return np.broadcast_to(totals[0]/counts[0], (reps,totals.shape[1]))
    p = np.full(k, 1./k)
    out = np.empty((reps,totals.shape[1]))
    columns = np.ascontiguousarray(totals.T)
    block = max(1, 1_000_000//k)
    for start in range(0,reps,block):
        width = min(block,reps-start)
        times = rng.multinomial(k,p,size=width)
        n = times @ counts
        # Use identical summation order even when other metrics are omitted.
        for j,v in enumerate(columns):
            sums = np.einsum('ij,j->i',times,v,optimize=False)
            out[start:start+width,j] = sums/n
    return out


def _percentiles(draws, keys, level):
    tail = (1.-level)/2.
    lo,hi = np.quantile(draws, [tail,1.-tail], axis=0, method='linear')
    return {k:[float(a),float(b)] for k,a,b in zip(keys,lo,hi)}


def _leave_one(areas, points, keys):
    identities, effects, skipped = [], [], []
    for ds,(labels,counts,totals) in areas.items():
        if len(labels) == 1:
            skipped.append([ds,labels[0]])
            continue
        n = int(counts.sum())
        other = sum(p[:,2] for key,p in points.items() if key != ds)
        # Compensated summation keeps the tiny complement of a dominant
        # cluster accurate without an O(number of areas squared) pass.
        for i,label in enumerate(labels):
            rem = n-int(counts[i])
            if int(counts[i])*2 > n:
                remainder = np.delete(totals,i,axis=0)
                subtotal = np.array([math.fsum(x) for x in remainder.T])
            else:
                subtotal = points[ds][:,2]*n-totals[i]
            effects.append((other+subtotal/rem)/len(points))
            identities.append([ds,label])
    ranges = {}
    for j,key in enumerate(keys):
        if not effects:
            ranges[key] = None
            continue
        values = [float(x[j]) for x in effects]
        lo, hi = min(values),max(values)
        ranges[key] = dict(low=lo, high=hi, remove_for_low=identities[values.index(lo)],
                           remove_for_high=identities[values.index(hi)])
    return dict(valid_omissions=len(identities), undefined_omissions=skipped, ranges=ranges)


def analyze(rows, baseline="baseline", *, metrics=None, datasets=None, reps=10_000,
            seed=20261230, level=.95):
    """Compare F with a fixed alternative, retaining all within-product pairs.

    Use one protocol condition per call. Pass datasets to enforce the expected
    names and metrics to select common metrics explicitly. Otherwise exactly
    four distinct datasets and identical metric keys are required. Observations
    are weighted equally within each dataset. A signed difference always
    means F minus the alternative, even when lower values are preferable.

    Geographic resampling retains all banks and sources for a sampled area.
    Model resampling retains all areas for a sampled (bank, source). Both draw
    independently within each fixed dataset. Neither draws individual rows.
    Groups sharing an identifier across datasets are treated as distinct.
    """
    if type(reps) is not int or reps < 2 or type(seed) is not int or seed < 0:
        raise ValueError("reps must be an integer >= 2 and seed a nonnegative integer")
    level = _value(level, 'level')
    if not 0 < level < 1:
        raise ValueError("level must lie strictly between zero and one")
    keys,data = _prepare(rows, baseline, metrics, datasets)
    points = {ds:_point(v) for ds,v in data.items()}
    macro = sum(points.values())/len(points)
    report = dict(baseline=baseline, contrast="F minus baseline", point=_point_dict(keys,macro),
                  datasets={}, bootstrap=dict(reps=reps,seed=seed,level=level,
                  generator='PCG64',numpy=np.__version__,quantile='linear'), warnings=[])
    for ds,v in data.items():
        report['datasets'][ds] = dict(products=len(v), banks=len({r[1][0] for r in v}),
                                      point=_point_dict(keys,points[ds]))
    streams = np.random.SeedSequence(seed).spawn(2)
    for axis,label in enumerate(('group','source')):
        tables = {ds:_clusters(v,axis) for ds,v in data.items()}
        if axis == 0:
            report['leave_one_group_out'] = _leave_one(tables,points,keys)
        draws = np.zeros((reps,len(keys)))
        for (ds,table),stream in zip(tables.items(),streams[axis].spawn(len(data))):
            counts = table[1]
            if len(counts) == 1:
                report['warnings'].append(f"{ds} has one {label} cluster and contributes no "
                                          f"resampling variation on that axis.")
            sample = _draw(table,reps,np.random.Generator(np.random.PCG64(stream)))
            report['datasets'][ds][label] = dict(clusters=len(counts),
                largest_fraction=int(counts.max())/len(data[ds]),
                percentile_range=_percentiles(sample,keys,level))
            draws += sample/len(data)
        report['bootstrap'][label] = _percentiles(draws,keys,level)
    report['scope'] = ("Descriptive one-way cluster percentile ranges for four fixed datasets. "
        "Source clusters are (bank, source) within dataset. Dependence across axes, shared "
        "training and reused models across datasets are outside this resampling design. "
        "Few clusters or dominant clusters can make the ranges unstable.")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path,help='UTF-8 JSON array or JSONL paired records')
    parser.add_argument('--baseline',default='baseline')
    parser.add_argument('--metrics',nargs='+')
    parser.add_argument('--datasets',nargs=4)
    parser.add_argument('--reps',type=int,default=10_000)
    parser.add_argument('--seed',type=int,default=20261230)
    parser.add_argument('--level',type=float,default=.95)
    args = vars(parser.parse_args())
    try:
        txt = args.pop('input').read_text(encoding='utf-8-sig')
        rows = json.loads(txt) if txt.lstrip().startswith('[') else (
            json.loads(line) for line in txt.splitlines() if line.strip())
        print(json.dumps(analyze(rows,**args),ensure_ascii=False,indent=2,allow_nan=False))
    except (ValueError, TypeError, OSError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
