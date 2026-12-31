"""Conditional fixed-rectangle and conditional geometry diagnostics for R50 primary.

python tools/mechanism_report.py build PANEL_ROOT OUTPUT [--datasets Mass LandCover]
python tools/mechanism_report.py merge OUTPUT CACHE_DIR [CACHE_DIR ...]

build reads PANEL_ROOT/<dataset>/R50/{maps.npz,complete.json,scores/...}.
Each cache CSV holds two positive routes per image, including empty and missed
queries. Merge uses the CSVs plus their sidecars only. Duplicate datasets fail.
All rates are fractions. Undefined conditional statistics are blank.

survival.csv reports survival of each original unexpanded mode3 rectangle,
using that method's clean selected kernel, with no further maximization.
F_on_D applies only F's eligibility rule to D's same rectangle and kernel.
This is a paired diagnostic, not a third search. Detection rates in this row
refer to D's search. Recomputed rank retention is a separate endpoint.
groups.csv uses fixed clean probability, area and competing-label bins.
edits.csv counts pixels using the same clean kernel, separately for the old
box, rectangular routed footprint and whole map. Counts are descriptive.
geometry.csv evaluates saved F intervals against the actual routed rectangle.
The lower bound is the worst IoU of the saved decision over the 16 corner
targets. It applies only under inner ⊆ target ⊆ outer. Raw IoU is ungated.
No pooled inference, exposed pixels as independent geographic units, or
post-edit re-selection of the original candidate is involved.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np

SPECS = {"LandCover": (5, 0, 120), "Mass": (2, 1, 90),
         "DeepEarthMY": (7, 2, 112), "LoveDA": (7, 3, 120)}
CASES = ("direct", "mode3", "noise64", "mode7")
KERNELS = (1, 3, 5, 7)
ZERO = (0, 0, 0, 0)
EPS = 1 / 64
SCHEMA = "primary-mechanism-1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def box(x):
    return tuple(map(int, x))


def area(q):
    a, b, c, d = q
    return max(0, c-a) * max(0, d-b)


def contains(outer, inner):
    a, b, c, d = outer
    t, l, u, r = inner
    return a <= t < u <= c and b <= l < r <= d


def overlap(x, y):
    a, b, c, d = x
    e, f, g, h = y
    hit = max(0, min(c, g)-max(a, e)) * max(0, min(d, h)-max(b, f))
    return hit, area(x) + area(y) - hit


def geometry(inner, outer, decision, truth):
    """No geometry solver call. Compare integer cross-products, including ties."""
    a, b, p, r = map(box, (inner, outer, decision, truth))
    require(area(r) > 0, "empty reference footprint")
    if a == b == p == ZERO:
        return dict(nonempty=0, iou=0., bound=None, bracket=None, violation=None,
                    core_in_truth=None, truth_in_outer=None)
    require(contains(b, p) and contains(p, a), "non-nested reported boxes")
    # Per side, the IoU minimum in the interval occurs at an endpoint for
    # a fixed decision. The 16 corners contain all necessary combinations.
    num, den = 1, 1
    for target in itertools.product(*zip(a, b)):
        i, u = overlap(p, target)
        if i * den < num * u:
            num, den = i, u
    i, u = overlap(p, r)
    lower, upper = contains(r, a), contains(b, r)
    return dict(nonempty=1, iou=i/u, bound=num/den, bracket=int(lower and upper),
                violation=int(i * den < num * u), core_in_truth=int(lower),
                truth_in_outer=int(upper))


def window_sum(x, side, pad):
    """Integral image on the last two axes. Counts are small exact integers."""
    radius = side // 2
    pads = ((0, 0),) * (x.ndim - 2)
    a = np.pad(x, pads + ((radius, radius),) * 2, mode=pad)
    s = np.pad(a, pads + ((1, 0),) * 2).cumsum(-1, dtype=np.int32).cumsum(-2, dtype=np.int32)
    return (s[..., side:, side:] + s[..., :-side, :-side]
            - s[..., :-side, side:] - s[..., side:, :-side])


def vote(x, classes, k):
    require(k in KERNELS, "unexpected primary kernel")
    if k == 1:
        return x
    best, pred = np.zeros_like(x), np.zeros_like(x)
    for label in range(classes):
        count = window_sum(x == label, k, "edge")
        win = count > best  # retain the lower class on equal counts
        pred[win] = label
        best[win] = count[win]
    return pred


def dilate(q, k, shape):
    if q == ZERO:
        return ZERO
    a, b, c, d = q
    r = k // 2
    return max(0, a-r), max(0, b-r), min(shape[0], c+r), min(shape[1], d+r)


def rescan(f, clean, source, method):
    """Recover the actual unexpanded maximizing rectangle. Clipping is not invertible."""
    if __package__ in (None, ""):
        root = str(Path(__file__).resolve().parents[1])
        if root not in sys.path:
            sys.path.insert(0, root)
    from src import boxmax
    require(method in ("F", "D"), "unknown rule")
    support = (f == clean).sum(axis=0, dtype=np.int32)
    diff = len(f) - support
    # d/(1 + sum d) = (M - N)/(M + sum (M - N)).
    weight = diff / (len(f) + window_sum(diff, 11, "constant"))
    allowed = f[source] == clean
    if method == "F":
        allowed |= support == 0
        weight[support == 0] = 0.
    scores, raw, inner = boxmax.best(allowed[None], weight, 8)
    if scores[0] <= 1e-8:
        return 0., ZERO, ZERO
    return float(scores[0]), box(raw[0]), box(inner[0])


def conditions(f, clean, edited, source, classes):
    """Compute support sets with independent bitwise aggregation, counting labels once."""
    require(2 <= classes <= 7 and 0 <= source < len(f), "incorrect class or source")
    require(f.shape[1:] == clean.shape == edited.shape, "map shape")
    for value in (clean, edited, f):
        require(value.dtype.kind in "iu" and value.min() >= 0 and value.max() < classes,
                "hard-label range")
    # Count distinct labels in the bank rather than votes for those labels.
    bits = (1 << np.arange(classes)).astype("uint8")
    codes = np.bitwise_or.reduce(bits[f], axis=0)
    original = (codes & bits[clean]) != 0
    supported = (codes & bits[edited]) != 0
    match = edited == f[source]
    affected = edited != clean
    alt = codes & ~bits[f[source]] & ~bits[clean]
    sizes = np.array([int(i).bit_count() for i in range(1 << classes)], dtype=np.uint8)
    return dict(supported=supported, original=original, affected=affected, match=match,
                exact=clean == f[source], rivals=sizes[alt])


def edits(cond, q):
    """Partition by old support and the new label's relationship to the target."""
    a, b, c, d = box(q)
    cut = np.s_[a:c, b:d]
    old, new, changed, self_match = (cond[k][cut] for k in
                                     ("original", "supported", "affected", "match"))
    out = dict(pixels=area(q), original_unsupported=int((~old).sum()),
               edited=int(changed.sum()), supported=int((changed & new).sum()),
               unsupported=int((changed & ~new).sum()), self=int((changed & self_match).sum()),
               conflict=int((changed & new & ~self_match).sum()))
    for tag, test in (("from_supported", old), ("from_unsupported", ~old)):
        for label, hit in (("conflict", new & ~self_match), ("self", self_match),
                           ("unsupported", ~new)):
            out[tag + "_to_" + label] = int((changed & test & hit).sum())
    return out


def survival(cond, q, classes, method, epsilon=EPS):
    """Probability of post-edit feasibility conditional on the clean selected box.

    At each pixel F forbids b of the C-1 distinct alternative labels. D forbids
    every change on its own clean, fully matching box. Survival of an empty
    or unselected box is undefined. No positive weight is required afterwards.
    """
    require(method in ("F", "D"), "unknown rule")
    require(0 <= epsilon < 1 and classes > 1, "invalid probability or class count")
    a, b, c, d = box(q)
    n = area(q)
    if n == 0:
        require(box(q) == ZERO, "malformed empty rectangle")
        return dict(nonempty=0, area=0, probability=None, observed=None, log_probability=None,
                    rival_fraction=None, rival_positions=None, expected_blockers=None)
    require(contains((0, 0, *cond["exact"].shape), q), "out-of-bounds rectangle")
    x = {k: v[a:c, b:d] for k, v in cond.items()}
    require(np.all(x["exact"] | (~x["original"] if method == "F" else False)),
            "rectangle was infeasible before editing")
    rivals = x["rivals"].astype(np.float64) / (classes - 1)
    if method == "F":
        logprob = float(np.log1p(-epsilon * rivals).sum())
        ok = np.all(x["match"] | ~x["supported"])
        expected = float(epsilon * rivals.sum())
    else:
        logprob = n * math.log1p(-epsilon)
        ok = np.all(x["match"])
        expected = epsilon * n
    return dict(nonempty=1, area=n, probability=math.exp(logprob), observed=int(ok),
                log_probability=logprob, rival_fraction=float(rivals.mean()),
                rival_positions=int(np.count_nonzero(rivals)), expected_blockers=expected)


def route_pair(seed):
    sources = np.random.default_rng([seed, 1]).choice(20, 2, replace=False)
    for rep, source in enumerate(sources):
        rng = np.random.default_rng([seed, 2, rep])
        back, ctrl = rng.choice(np.arange(20, 28), 2, replace=False)
        pos = rng.random(2)
        hw = rng.integers(26, 47, 2)
        start = np.floor(pos * (129 - hw))
        yield box([source, back, ctrl, *start, *hw, rng.integers(0, 2**31)])


def put(row, prefix, values):
    row.update({prefix + "_" + k: v for k, v in values.items()})


def save_box(row, prefix, rect):
    put(row, prefix, dict(zip(("t", "l", "b", "r"), rect)))


def audit_route(dataset, index, rep, route, maps, table, ids, labels, bank):
    """Return one paired route row. The observed edited map comes from storage."""
    classes = SPECS[dataset][0]
    source, back, ctrl, y, x, height, width, seed = route
    target = y, x, y + height, x + width
    mask = np.zeros((128, 128), dtype=bool)
    mask[y:y+height, x:x+width] = True
    packed = np.packbits(mask)
    row = dict(dataset=dataset, index=index, rep=rep, source=source, back=back,
               ctrl=ctrl, edit_seed=seed, classes=classes)
    save_box(row, "truth", target)
    order = [ids[k] for k in CASES]
    require(np.all(table["mask"][order] == packed), "inconsistent packed mask")
    direct, clean, noisy, _ = table["product"][order]
    require(np.array_equal(direct, np.where(mask, maps[source], maps[back])), "direct product mismatch")
    require(np.array_equal(clean, vote(direct, classes, 3)), "mode3 product mismatch")
    rng = np.random.default_rng(seed)
    selected = rng.random(clean.shape) < EPS
    delta = rng.integers(1, classes, size=clean.shape)
    require(np.array_equal(noisy, (clean + selected*delta) % classes), "noise64 product mismatch")

    def query(case, algorithm):
        i, j = ids[case], labels[algorithm]
        score = table["scores"][i, j]
        require(np.isfinite(score).all() and score.shape == (20,), "invalid score vector")
        rank = int((score >= score[source]-1e-8).sum())
        require(rank == table["ranks"][i, j], "stored rank mismatch")
        k = int(table["op"][i, j])
        require(k in KERNELS, "unexpected selected kernel")
        return rank, k, float(score[source]), box(table["loc"][i, j])

    for case in ("direct", "mode3"):
        i = ids[case]
        rank, k, score, loc = query(case, "F")
        inner, outer = (box(table[key][i]) for key in ("inner", "outer"))
        require(outer == ZERO or contains((0, 0, 128, 128), outer), "outer outside map")
        result = geometry(inner, outer, loc, target)
        require(bool(result["nonempty"]) == (score > 0), "empty/score mismatch")
        require(abs(result["iou"] - float(table["iou"][i, labels["F"]])) < 1e-10,
                "reported IoU mismatch")
        prefix = "geo_" + case
        put(row, prefix, dict(result, rank=rank, kernel=k))
        for name, value in (("inner", inner), ("outer", outer), ("loc", loc)):
            save_box(row, prefix + "_" + name, value)

    clean_fields = {}
    for method in ("F", "D"):
        rank, k, score, loc = query("mode3", method)
        post, k2, _, _ = query("noise64", method)
        if k not in bank:
            bank[k] = vote(maps[:20], classes, k)
        f = bank[k]
        peak, raw, tight = rescan(f, clean, source, method)
        require(abs(peak-score) <= 1e-8, f"{method} recovered peak disagrees")
        inner, outer = (dilate(q, k, clean.shape) for q in (tight, raw))
        if method == "F":
            require(inner == box(table["inner"][ids["mode3"]]) and
                    outer == box(table["outer"][ids["mode3"]]), "recovered F interval disagrees")
        require((outer == inner == loc == ZERO) or (contains(outer, loc) and contains(loc, inner)),
                f"{method} decision outside recovered interval")
        if k not in clean_fields:
            clean_fields[k] = conditions(f, clean, noisy, source, classes)
        cond = clean_fields[k]
        save_box(row, method + "_raw", raw)
        put(row, method, dict(rank=rank, post_rank=post, kernel=k, post_kernel=k2))
        put(row, method, survival(cond, raw, classes, method))
        for scope, q in (("box", raw), ("patch", target), ("map", (0, 0, 128, 128))):
            put(row, method + "_" + scope, edits(cond, q))
        if method == "D":
            put(row, "F_on_D", survival(cond, raw, classes, "F"))
        if raw != ZERO:
            blocked = row[method + ("_box_conflict" if method == "F" else "_box_edited")]
            require(row[method + "_observed"] == int(blocked == 0), "old-box edit partition")
            if method == "D":
                require(row["F_on_D_observed"] == int(row["D_box_conflict"] == 0)
                        and row["F_on_D_observed"] >= row["D_observed"]
                        and row["F_on_D_probability"] + 1e-12 >= row["D_probability"],
                        "same-box feasibility ordering")
    return row


def read_dataset(root, dataset, *, expected_count=None):
    """Read only the R50 primary chunks authenticated by their local manifests."""
    folder = Path(root) / dataset / "R50"
    scores = folder / "scores"
    classes, code, expected = SPECS[dataset]
    n = expected if expected_count is None else expected_count
    manifest = json.loads((folder / "complete.json").read_text(encoding="utf-8"))
    require((manifest["kind"], manifest["experiment"], manifest["classes"], manifest["test"])
            == ("R50", dataset, classes, n), "unexpected R50 metadata")
    require(sha(folder / "maps.npz") == manifest["maps"], "map checksum mismatch")
    with np.load(folder / "maps.npz", allow_pickle=False) as data:
        maps = data["maps"]
    require(maps.dtype == np.uint8 and maps.shape == (28, n, 128, 128)
            and maps.max() < classes, "invalid prediction bank")
    info = json.loads((scores / "complete.json").read_text(encoding="utf-8"))
    groups = [g for g in info if g["group"] == "primary"]
    require(len(groups) == 1, "missing or duplicate primary group")
    group = groups[0]
    start = 150000 + 1000 * code
    require(group["indices"] == list(range(n)) and group["seed"] == start and
            tuple(group["cases"]) == CASES and group["replicas"] == 2 and
            group["rows"] == n * 16, "incorrect primary protocol")
    require(set(group["hashes"]) == {p.name for p in scores.glob("primary_*.npz")},
            "chunk inventory mismatch")
    keys = ("index", "rep", "seed", "route", "case", "reuse", "product", "mask",
            "scores", "loc", "op", "ranks", "iou", "inner", "outer")
    rows, seen = [], set()
    for filename, checksum in sorted(group["hashes"].items()):
        path = scores / filename
        require(sha(path) == checksum, "primary checksum mismatch " + filename)
        with np.load(path, allow_pickle=False) as data:
            table = {k: data[k] for k in keys}
            names = list(data["methods"])
        labels = {name: names.index(name) for name in ("F", "D")}
        require(all(names.count(key) == 1 for key in labels), "method names")
        length = len(table["index"])
        require(all(len(t) == length for t in table.values()) and
                table["route"].shape == (length, 8) and
                table["product"].shape == (length, 128, 128) and
                table["mask"].shape == (length, 2048) and table["reuse"].dtype == np.bool_,
                "unaligned primary arrays")
        for idx in sorted(set(map(int, table["index"]))):
            require(0 <= idx < n and idx not in seen, "split or repeated image")
            seen.add(idx)
            ids, bank = {}, {}
            routes = list(route_pair(start + idx))
            for i in np.flatnonzero(table["index"] == idx):
                rep, flag, case = int(table["rep"][i]), bool(table["reuse"][i]), str(table["case"][i])
                require(rep in (0, 1) and case in CASES and (rep, flag, case) not in ids,
                        "unknown or repeated route")
                require(table["seed"][i] == start + idx and box(table["route"][i]) == routes[rep],
                        "route reconstruction mismatch")
                ids[rep, flag, case] = i
            require(len(ids) == 16, "incomplete paired products for a source image")
            for rep, route in enumerate(routes):
                positive = {case: ids[rep, True, case] for case in CASES}
                try:
                    rows.append(audit_route(dataset, idx, rep, route, maps[:, idx], table,
                                            positive, labels, bank))
                except ValueError as exc:
                    raise ValueError(f"{dataset}/{filename}/{idx}/{rep} {exc}") from exc
    require(seen == set(range(n)), "incomplete primary inventory")
    provenance = dict(schema=SCHEMA, dataset=dataset, images=n, rows=len(rows),
                      maps_sha256=manifest["maps"], primary_sha256=group["hashes"],
                      manifest_sha256=sha(folder / "complete.json"),
                      scores_manifest_sha256=sha(scores / "complete.json"))
    return sorted(rows, key=lambda x: (x["index"], x["rep"])), provenance


def ratio(a, b):
    return a / b if b else None


def average(rows, name):
    return ratio(math.fsum(r[name] for r in rows), len(rows))


def summarize_survival(rows, method):
    prefix = method + "_"
    observed = sum(r[prefix + "observed"] for r in rows)
    expected = math.fsum(r[prefix + "probability"] for r in rows)
    return dict(n=len(rows), predicted=ratio(expected, len(rows)),
                empirical=ratio(observed, len(rows)), survivors=observed,
                expected_survivors=expected, gap=ratio(observed-expected, len(rows)),
                mean_area=average(rows, prefix + "area"),
                mean_rival_fraction=average(rows, prefix + "rival_fraction"),
                mean_expected_blockers=average(rows, prefix + "expected_blockers"))


def distributions(dataset, rows):
    """All strata are fixed a priori from pre-edit information."""
    stratified = []
    summary = []
    for method in ("F", "D", "F_on_D"):
        base = "D" if method == "F_on_D" else method
        active = [r for r in rows if r[method + "_nonempty"]]
        before = [r for r in rows if r[base + "_rank"] == 1]
        retained = sum(r[base + "_post_rank"] == 1 for r in before)
        after = sum(r[base + "_post_rank"] == 1 for r in rows)
        require(len(before) == sum(r[base + "_rank"] == 1 for r in active),
                "rank-one with empty evidence")
        for group, selected in (
            ("nonempty", active),
            ("clean_detected", before),
            ("both_nonempty", [r for r in active if r["F_nonempty"] and r["D_nonempty"]]),
        ):
            summary.append(dict(dataset=dataset, method=method, subset=group,
                                total_routes=len(rows), nonempty=len(active),
                                empty_fraction=1.-len(active)/len(rows),
                                **summarize_survival(selected, method),
                                search_reference=base, full_clean_detections=len(before),
                                full_post_detections=after, full_retained_detections=retained,
                                full_detection_retention=ratio(retained, len(before))))
        for feature, cuts in (("probability", (.01, .1, .25, .5, .75, .9, 1.)),
                              ("area", (256, 512, 1024, 2048)),
                              ("rival_fraction", (.05, .1, .25, .5, .75, 1.))):
            from bisect import bisect_right
            groups = [[] for _ in range(len(cuts)+1)]
            for r in active:
                groups[bisect_right(cuts, r[method + "_" + feature])].append(r)
            for j, group in enumerate(groups):
                stratified.append(dict(dataset=dataset, method=method, feature=feature,
                                       low_inclusive=cuts[j-1] if j else 0,
                                       high_exclusive=cuts[j] if j < len(cuts) else None,
                                       **summarize_survival(group, method)))
    return summary, stratified


def edit_tables(dataset, rows):
    totals = []
    for method in ("F", "D"):
        active = [r for r in rows if r[method + "_nonempty"]]
        for scope in ("box", "patch", "map"):
            prefix = method + "_" + scope + "_"
            keys = [k for k in rows[0] if k.startswith(prefix)]
            counts = {k[len(prefix):]: sum(r[k] for r in active) for k in keys}
            n = counts["edited"]
            require(n == counts["supported"] + counts["unsupported"]
                    == counts["conflict"] + counts["self"] + counts["unsupported"],
                    "edit partition incomplete")
            totals.append(dict(dataset=dataset, method=method, scope=scope, n_nonempty=len(active),
                               **counts, edit_rate=ratio(n, counts["pixels"]),
                               supported_share=ratio(counts["supported"], n),
                               unsupported_share=ratio(counts["unsupported"], n),
                               conflict_share=ratio(counts["conflict"], n),
                               self_share=ratio(counts["self"], n)))
    return totals


def geometry_tables(dataset, rows):
    result = []
    for case in ("direct", "mode3"):
        prefix = "geo_" + case + "_"
        for subset, data in (("all_routes", rows),
                             ("detected", [r for r in rows if r[prefix + "rank"] == 1])):
            active = [r for r in data if r[prefix + "nonempty"]]
            n = len(active)
            clamp = [r for r in active if r[prefix + "bracket"]]
            miss = [r for r in active if not r[prefix + "bracket"]]
            bad = lambda group: sum(r[prefix + "violation"] for r in group)
            result.append(dict(dataset=dataset, case=case, subset=subset,
                               total_routes=len(data), nonempty=n, empty=len(data)-n,
                               empty_fraction=ratio(len(data)-n, len(data)), bracketed=len(clamp),
                               bracket_rate=ratio(len(clamp), n),
                               core_in_truth_rate=average(active, prefix+"core_in_truth"),
                               truth_in_outer_rate=average(active, prefix+"truth_in_outer"),
                               below_bound=bad(active), below_bound_rate=ratio(bad(active), n),
                               bracketed_below=bad(clamp), bracketed_below_rate=ratio(bad(clamp), len(clamp)),
                               unbracketed=len(miss), unbracketed_below=bad(miss),
                               unbracketed_below_rate=ratio(bad(miss), len(miss)),
                               mean_bound=average(active, prefix+"bound"), mean_iou=average(active, prefix+"iou")))
    return result


def write_csv(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def cache(out, rows, meta):
    out.mkdir(exist_ok=True, parents=True)
    path = out / ("cache_" + meta["dataset"] + ".csv")
    write_csv(path, rows)
    sidecar = dict(meta, csv_sha256=sha(path))
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path.with_suffix(".json"))


def numeric(s):
    if s == "":
        return None
    return int(s) if s.isdecimal() else float(s)


def merge(caches):
    result = {}
    for folder in caches:
        paths = sorted(folder.glob("cache_*.json"))
        require(paths, "no cache manifests in " + str(folder))
        for sidecar in paths:
            source = sidecar.with_suffix(".csv")
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
            name = meta["dataset"]
            require(name in SPECS and name not in result, "unknown or duplicate dataset " + name)
            require(meta["schema"] == SCHEMA and sha(source) == meta["csv_sha256"],
                    "wrong schema or invalid cache checksum")
            with source.open(encoding="utf-8", newline="") as f:
                rows = [{k: (v if k == "dataset" else numeric(v)) for k, v in r.items()}
                        for r in csv.DictReader(f)]
            n = SPECS[name][2]
            require(len(rows) == meta["rows"] == 2*n and meta["images"] == n and
                    {(r["dataset"], r["index"], r["rep"]) for r in rows}
                    == set(itertools.product([name], range(n), range(2))), "incomplete offline table")
            result[name] = rows, meta
    return result


def output(dest, data):
    summary, grouped, changes, intervals = [], [], [], []
    for name in SPECS:
        if name not in data:
            continue
        rows, meta = data[name]
        a, b = distributions(name, rows)
        summary.extend(a)
        grouped.extend(b)
        changes.extend(edit_tables(name, rows))
        intervals.extend(geometry_tables(name, rows))
        cache(dest, rows, meta)
    for filename, entries in (("survival", summary), ("groups", grouped),
                              ("edits", changes), ("geometry", intervals)):
        write_csv(dest / (filename+".csv"), entries)
    (dest / "definitions.txt").write_text(__doc__ + "\n" + (
        "All rows refer to positive primary routes only. Classes are recalculated per selected "
        "clean kernel. Areas count raw pixels before any dilation. All scopes in edits.csv share "
        "the same nonempty-selected routes for each method. 'supported' includes 'self' and "
        "'conflict'. 'rival_fraction' averages distinct competing alternatives / (classes-1). "
        "'expected_blockers' counts expected conflicts for F and all expected changes for D. "
        "Groups use inclusive lower and exclusive upper bounds, blank upper is unbounded. "
        "full_* fields are unconditional route counts or retention conditional on a clean "
        "detection, repeated across subsets of a given search. Geometry rates use nonempty "
        "intervals only, with empty fraction measured over each full stated subset. "
        "below_bound outside the bracket is descriptive, not a failure of the theorem. "
        "No simultaneous or sampling uncertainty is claimed.\n"), encoding="utf-8")
    if any(row["bracketed_below"] for row in intervals):
        raise ValueError("conditional geometry violation found, inspect geometry.csv and caches")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    run = commands.add_parser("build")
    run.add_argument("root", type=Path)
    run.add_argument("out", type=Path)
    run.add_argument("--datasets", nargs="+", choices=list(SPECS), default=list(SPECS))
    join = commands.add_parser("merge")
    join.add_argument("out", type=Path)
    join.add_argument("caches", nargs="+", type=Path)
    args = parser.parse_args(argv)
    if args.action == "build":
        require(len(set(args.datasets)) == len(args.datasets), "repeated dataset argument")
        data = {}
        for name in args.datasets:
            data[name] = read_dataset(args.root, name)
            cache(args.out, *data[name])
            print(name, len(data[name][0]), "positive route pairs verified", flush=True)
    else:
        data = merge(args.caches)
    output(args.out, data)


if __name__ == "__main__":
    main()
