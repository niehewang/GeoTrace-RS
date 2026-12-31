"""Model bank summaries, with no model, CUDA or native decoder dependencies.

    python -B tools/panel_report.py path/to/benchmark path/to/report

Read an incremental benchmark tree (or a single named dataset folder), writing
separate CSV files and status.json. A score group requires its complete.json,
all declared NPZ chunks, matching hashes and all expected paired rows. Missing
groups are listed, not imputed. Four-dataset means are never partial means.
Use --require-complete when running the final all-branch report.

Primary contrasts are F minus a fixed alternative chosen by the largest
four-dataset mean gated IoU in each declared pool. The bootstrap additionally
reselects the strongest alternative in each draw as a sensitivity diagnostic.
Intervals describe individual contrasts across the sampled clusters.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import tempfile
from zipfile import BadZipFile

import numpy as np

if __package__:
    from . import cluster
else:
    import cluster


# Standalone mirror of the frozen suite. Never import its training/runner modules.
DATA = {"LandCover": (800, 120, 10, 3), "Mass": (1233, 90, 10, 3),
        "DeepEarthMY": (2344, 112, 7, 4), "LoveDA": (2522, 120, 120, 4)}
BANKS = ("R50", "Repeat", "CNX", "UNet")
PRIMARY = ("direct", "mode3", "noise64", "mode7")
BASE = ("mode3", "noise64")
SUB = {"shape": ("notched", "thin", "oval", "edge", "separate", "complex", "plain"),
       "change": ("noise256", "noise16", "regular", "shift1", "shift2", "mode5",
                  "mode9", "resample", "twice"),
       "size": tuple("side"+str(s) for s in (12, 18, 24, 32, 48, 64)),
       "params": BASE}
MAP_ONLY = ("agreement", "SAC-normal", "ModelDiff-natural", "CKA", "kappa", "mIoU")
TRUTH = ("AKH", "SAC-source", "FBI3070", "EC")
Y = ("global", "area_exact", "area", "binarycos", "excess", "support")
Z = ("F", "D", "unscaled", "inner", "outer", "mid", "nofilter")
H = ("G", "log", "grid_F")
SWEEP = ("radius1", "radius3", "radius7", "radius11", "min4", "min12", "min16")
TOL = 1e-8
SEED = 20261230
MACRO = "Macro"
SIZE = 128
PIXELS = SIZE * SIZE
STAGES = ("F", "variants", "X_grid_and_shared", "grid_scans", "rectangle_controls")
MAIN = ("gIoU", "TPR", "FPR", "IoU")
METRICS = MAIN + ("rankAUC", "IoU_detected", "empty_pos", "empty_neg", "flat_pos",
                  "flat_neg", "any_winner_neg", "rank1_gap_neg", "mask_fraction",
                  "pred_fraction", "op1", "op3", "op5", "op7")
IDENT = ("dataset", "bank", "registered", "background", "group", "case")
METHOD = ("method", "family", "pool", "uses_truth")
COUNTS = ("pairs", "N_pos", "N_neg", "TP", "FP")
TABLE = METHOD + COUNTS + METRICS + tuple("F_minus_"+k for k in MAIN)
GEOMETRY = ("rectangular", "nonempty", "bracket", "bracket_given_nonempty",
            "worst_IoU_nonempty", "below_bound_nonempty", "below_bound_bracketed")
FIELDS = ("index", "rep", "seed", "route", "case", "reuse", "mask", "scores", "loc",
          "op", "ranks", "iou", "inner", "outer", "elapsed")
CATCH = (ValueError, OSError, TypeError, KeyError, IndexError, OverflowError, BadZipFile, EOFError)


def require(test, reason):
    if not test:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def design(ds, bank):
    _, n, _, stride = DATA[ds]
    all_ids, sub = list(range(n)), list(range(0, n, stride))
    if bank == "R50":
        yield "primary", all_ids, PRIMARY, 2
        for label, cases in SUB.items():
            yield label, sub, cases, 1
        yield "natural", list(range(100)), ("mode3",), 1
    else:
        yield "base", all_ids, BASE, 1
        if bank in ("CNX", "UNet"):
            yield "host", sub, BASE, 1


def x_names(scope, measures):
    return tuple(scope+"-"+z+k for z in ("", "Z-") for k in measures)


XG, XS = (x_names(s, MAP_ONLY) for s in ("Grid", "Shared"))
TG, TS = (x_names(s, TRUTH) for s in ("Grid", "Shared"))
X = XG + XS + TG + TS


def names(group):
    return Z + Y + X + (H if group == "primary" else SWEEP if group == "params" else ())


@lru_cache(maxsize=None)
def descriptor(key):
    if key in X:
        pool = ("grid" if key.startswith("Grid-") else "shared")
        truth = key in TG+TS
        return key, "X", pool+("_truth" if truth else "_map"), int(truth)
    if key in Y:
        return key, "Y", "map_controls", 0
    if key in H:
        return key, "H", "full_or_grid_controls", 0
    return key, "Z", ("sweep" if key in SWEEP else "proposed" if key == "F" else "ablation"), 0


def pools(methods):
    sets = {"X_grid": XG, "X_Shared": XS, "X_truth_grid": TG, "X_truth_Shared": TS,
            "X_truth": TG + TS, "Y": Y, "same_input": XG + XS + Y + ("G",)}
    for key in ("D", "unscaled", "G", "global", "area_exact", "support", "grid_F", "log",
                "inner", "outer", "mid", "nofilter"):
        sets[key] = (key,)
    return {k: tuple(sorted(x for x in v if x in methods))
            for k, v in sets.items() if any(x in methods for x in v)}


def identity(ds, bank, group, case):
    return ds, bank, "R50" if group == "host" else bank, bank, group, case


@lru_cache(maxsize=4096)
def route(seed, rep):
    """The locked draw first takes two distinct IDs, even for a one-replicate job."""
    src = np.random.default_rng(np.random.SeedSequence([seed, 1])).choice(20, 2, replace=False)[rep]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2, rep]))
    back, ctrl = rng.choice(np.arange(20, 28), 2, replace=False)
    u, v = rng.random(2)
    h, w = rng.integers(26, 47, size=2)
    return [int(src), int(back), int(ctrl), int(u*(129-h)), int(v*(129-w)),
            int(h), int(w), int(rng.integers(0, 2**31))]


def roster(path, ds):
    _, size, ngroup, _ = DATA[ds]
    items = read(path)["test"]
    require(len(items) == size, "incorrect test roster size")
    require(len({r["chip"] for r in items}) == size, "repeated test chip")
    require(all(r["role"] == "test" and r["name"] == ds and r["grouper"]
                and r["domain"] and r["chip"] for r in items),
            "roster identity mismatch")
    counts = Counter(r["grouper"] for r in items)
    require(len(counts) == ngroup and set(counts.values()) == {size//ngroup}, "wrong area counts")
    return items


def rect_area(box):
    return (box[..., 2]-box[..., 0])*(box[..., 3]-box[..., 1])


def inside(smaller, larger):
    return ((smaller[..., :2] >= larger[..., :2]).all(-1)
            & (smaller[..., 2:] <= larger[..., 2:]).all(-1))


def minimum_iou(p, inner, outer):
    ends = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(bool)
    vs = np.where(ends[None], outer[:, None], inner[:, None])
    z = p[:, None]
    lengths = np.minimum(vs[..., 2:], z[..., 2:])-np.maximum(vs[..., :2], z[..., :2])
    common = np.maximum(0, lengths).prod(-1)
    return (common/np.maximum(1, rect_area(vs)+rect_area(z)-common)).min(1)


def check_chunk(d, methods, base):
    n, m = len(d["index"]), len(methods)
    shapes = dict(route=(8,), loc=(m, 4), op=(m,), ranks=(m,), iou=(m,), inner=(4,),
                  outer=(4,), mask=(PIXELS//8,), elapsed=(len(STAGES),), scores=(m, 20))
    for field in FIELDS:
        require(d[field].shape == (n, *shapes.get(field, ())), "invalid shape "+field)
    require(n > 0 and d["reuse"].dtype.kind == "b" and d["mask"].dtype == np.uint8,
            "invalid polarity or mask type")
    for key in ("index", "rep", "seed", "route", "loc", "inner", "outer", "op", "ranks"):
        require(d[key].dtype.kind in "iu", "non-integer field "+key)
    require(np.all(d["seed"] == base+d["index"]) and np.isin(d["rep"], [0, 1]).all(),
            "invalid seed or replication index")
    expected = np.asarray([route(int(a), int(b)) for a, b in zip(d["seed"], d["rep"])])
    require(np.array_equal(expected, d["route"]), "route differs from locked independent streams")
    scores = d.pop("scores")
    require(np.isfinite(scores).all() and np.isfinite(d["elapsed"]).all()
            and (d["elapsed"] >= 0).all(), "non-finite score or invalid time")
    require(np.isin(d["op"], (0, 1, 3, 5, 7)).all(), "unknown filter")
    focal = scores[np.arange(n), :, expected[:, 0]]
    ranks = (scores >= focal[:, :, None]-TOL).sum(2)
    require(np.array_equal(ranks, d["ranks"]), "rank mismatch")
    top = np.partition(scores, -2, axis=-1)[..., -2:]
    d["gap"] = top[..., 1] - top[..., 0]
    d["flat"] = scores.max(2)-scores.min(2) <= TOL
    for key in ("loc", "inner", "outer"):
        v = d[key] = d[key].astype(np.int64)
        require(((v >= 0) & (v <= SIZE)).all() and (v[..., 2:] >= v[..., :2]).all(),
                "invalid box "+key)
    for key in ("inner", "outer"):
        require(np.array_equal(d[key], d["loc"][:, methods.index(key)]), key+" location mismatch")
    f = d["loc"][:, methods.index("F")]
    require(inside(d["inner"], f).all() and inside(f, d["outer"]).all(), "non-nested F decision")
    # The packed routing mask, not the nominal route box, sets the target for
    # shifted, disjoint, notched and host-driven cases.
    mv = np.unpackbits(d["mask"], axis=1).reshape(n, SIZE, SIZE)
    area = mv.sum((1, 2), dtype=np.int64)
    require((area > 0).all(), "empty route")
    rows, cols = mv.any(2), mv.any(1)
    d["bbox"] = np.stack((rows.argmax(1), cols.argmax(1), SIZE-rows[:, ::-1].argmax(1),
                          SIZE-cols[:, ::-1].argmax(1)), axis=1)
    d["pixels"] = area
    v = np.pad(mv, ((0, 0), (1, 0), (1, 0))).cumsum(1, dtype=np.int32).cumsum(2, dtype=np.int32)
    a, b, c, e = d["loc"].transpose(2, 0, 1)
    j = np.arange(n)[:, None]
    hit = v[j, c, e]+v[j, a, b]-v[j, a, e]-v[j, c, b]
    overlap = hit/(area[:, None]+rect_area(d["loc"])-hit)
    require(np.allclose(overlap, d["iou"], rtol=0, atol=1e-10), "routing IoU mismatch")
    d["iou"] = overlap


def load_group(path, meta, ds, group, ids, cases, reps):
    base = 150000+1000*list(DATA).index(ds)
    nrows = 2*len(ids)*len(cases)*reps
    require(meta["indices"] == list(ids) and tuple(meta["cases"]) == tuple(cases)
            and meta["replicas"] == reps and meta["rows"] == nrows and meta["seed"] == base,
            "manifest differs from protocol")
    files = meta["hashes"]
    require(isinstance(files, dict) and files, "empty score manifest")
    pieces, offsets, methods = [], [], None
    for key in sorted(files):
        require(key.startswith(group+"_") and key.endswith(".npz") and Path(key).name == key,
                "unexpected chunk name")
        file = path/key
        require(sha(file) == files[key], "checksum mismatch "+key)
        with np.load(file, allow_pickle=False) as part:
            keys = tuple(part["methods"].tolist())
            require(len(keys) == len(names(group)) and set(keys) == set(names(group)),
                    "unexpected or duplicate method")
            require(methods is None or keys == methods, "inconsistent method order")
            methods = keys
            d = {field: part[field] for field in FIELDS}
        check_chunk(d, methods, base)
        pieces.append(d)
        offsets.extend((key, i) for i in range(len(d["index"])))
    require(len(offsets) == nrows, "incomplete product count")
    data = {k: np.concatenate([a[k] for a in pieces]) for k in pieces[0]}
    lookup = {(int(i), int(r), str(c), bool(y)): pos for pos, (i, r, c, y) in
              enumerate(zip(data["index"], data["rep"], data["case"], data["reuse"]))}
    require(len(lookup) == nrows, "duplicate observation")
    splits = {}
    for case in cases:
        p, q = (np.array([lookup[(i, j, case, positive)] for i in ids for j in range(reps)])
                for positive in (True, False))
        require(np.array_equal(data["mask"][p], data["mask"][q]), "unpaired routing masks")
        splits[case] = (p, q)
    return methods, data, offsets, splits

def auc_rank(pos, neg):
    """Within-dataset P(rank+ < rank-) plus half the tie probability."""
    m = pos.shape[1]
    def hist(a):
        idx = a.astype(np.int64)+21*np.arange(m)
        return np.bincount(idx.ravel(), minlength=21*m).reshape(m, 21)
    a, b = hist(pos), hist(neg)
    return (a*(b.sum(1)[:, None]-b.cumsum(1)+0.5*b)).sum(1)/(len(pos)*len(neg))


def frac(values, valid):
    return float(values[valid].mean()) if valid.any() else math.nan


class Pairs:
    """Keep aligned positive/negative vectors. No method-specific dropping."""
    def __init__(self, methods, d, p, q, entries, natural):
        self.natural = natural
        self.m = tuple(k for k in names("natural") if k not in TG+TS) if natural else methods
        ix = np.array([methods.index(k) for k in self.m])
        self.i, self.s = d["index"][p], d["route"][p, 0]
        self.g = np.asarray([str(entries[j]["grouper"]) for j in self.i]) if not natural else None
        self.rp, self.rn = d["ranks"][p][:, ix], d["ranks"][q][:, ix]
        self.hit, self.fp = self.rp == 1, self.rn == 1
        self.iou = d["iou"][p][:, ix]
        self.gated = self.iou*self.hit
        self.values = {"gIoU": self.gated, "TPR": self.hit, "FPR": self.fp, "IoU": self.iou}
        self.values.update(empty_pos=rect_area(d["loc"][p][:, ix]) == 0,
                           empty_neg=rect_area(d["loc"][q][:, ix]) == 0,
                           flat_pos=d["flat"][p][:, ix], flat_neg=d["flat"][q][:, ix],
                           any_winner_neg=d["gap"][q][:, ix] > TOL,
                           rank1_gap_neg=d["gap"][q][:, ix],
                           mask_fraction=np.broadcast_to(d["pixels"][p, None]/PIXELS, self.hit.shape),
                           pred_fraction=rect_area(d["loc"][p][:, ix])/PIXELS)
        for k in (1, 3, 5, 7):
            self.values["op"+str(k)] = d["op"][p][:, ix] == k
        self.rect = rect_area(d["bbox"][p]) == d["pixels"][p]
        a, b, f = d["inner"][p], d["outer"][p], d["loc"][p, methods.index("F")]
        self.valid = rect_area(a) > 0
        self.bracket = self.valid & self.rect & inside(a, d["bbox"][p]) & inside(d["bbox"][p], b)
        self.bound = minimum_iou(f, a, b)
        self.below = self.iou[:, self.m.index("F")] < self.bound-1e-10
        require(not (self.below & self.bracket).any(), "conditional F bound violated")

    def geometry(self):
        return (self.rect.mean(), self.valid.mean(), frac(self.bracket, self.rect),
                frac(self.bracket, self.valid & self.rect), frac(self.bound, self.valid),
                frac(self.below, self.valid), frac(self.below, self.bracket))

    def summary(self, select=slice(None)):
        n = len(self.i[select])
        tp, fp = self.hit[select].sum(0), self.fp[select].sum(0)
        use = ("FPR", "empty_neg", "flat_neg", "any_winner_neg", "rank1_gap_neg")
        table = {k: v[select].mean(0) for k, v in self.values.items() if not self.natural or k in use}
        if self.natural:
            rows = [(0, 0, n, None, x) for x in fp]
        else:
            table["rankAUC"] = auc_rank(self.rp[select], self.rn[select])
            table["IoU_detected"] = np.divide(self.gated[select].sum(0), tp,
                                               out=np.full(len(tp), np.nan), where=tp > 0)
            rows = [(n, n, n, x, y) for x, y in zip(tp, fp)]
        return {k: (rows[j], {s: a[j] for s, a in table.items()}) for j, k in enumerate(self.m)}


def macro(tables):
    """Each metric is an equal mean of four within-dataset estimates."""
    result = {}
    for name in tables[0]:
        rows = [t[name] for t in tables]
        counts = tuple(None if x[0] is None else sum(x) for x in zip(*(r[0] for r in rows)))
        values = {k: math.fsum(float(r[1][k]) for r in rows)/4 for k in rows[0][1]}
        result[name] = counts, values
    return result


def table_rows(summary):
    f = summary["F"][1]
    for key, (counts, data) in summary.items():
        yield (*descriptor(key), *counts, *(data.get(k) for k in METRICS),
               *(f[k]-data[k] if k in data else None for k in MAIN))


def best_pools(summary):
    # One fixed method is selected per family on the four-library mean.
    # Sorting by method name supplies an outcome-independent exact-tie rule.
    return {name: (max(keys, key=lambda k: summary[k][1]["gIoU"]), keys)
            for name, keys in pools(summary).items()}


def labels_for(pair, axis):
    return pair.g if axis == "area" else pair.s.astype(str)


def contrasts(paired, winners, reps, seed):
    """Paired, independent area/source resampling with a common draw per contrast."""
    selected = sorted({v[0] for v in winners.values()})
    names_all = sorted({k for _, keys in winners.values() for k in keys})
    targets = [("gIoU", k) for k in names_all]
    targets.extend((metric, k) for k in selected for metric in MAIN if metric != "gIoU")
    targets_ix = {t: j for j, t in enumerate(targets)}
    streams = np.random.SeedSequence(seed).spawn(2)
    for axis, stream in zip(("area", "source"), streams):
        draws = np.zeros((reps, len(targets)))
        points, deletions = {}, []
        for ds, rng in zip(sorted(DATA), stream.spawn(4)):
            pair = paired[ds]
            ids, inv, counts = np.unique(labels_for(pair, axis), return_inverse=True, return_counts=True)
            f = pair.m.index("F")
            values = np.column_stack([pair.values[k][:, f].astype(float) -
                                      pair.values[k][:, pair.m.index(key)].astype(float)
                                      for k, key in targets])
            totals = np.zeros((len(ids), len(targets)))
            np.add.at(totals, inv, values)
            # Same sampling distribution and within-dataset weighting as cluster.analyze.
            draw = cluster._draw((ids, counts, totals), reps, np.random.Generator(np.random.PCG64(rng)))
            draws += draw/4
            points[ds] = totals.sum(0)/len(values)
            if len(ids) > 1:
                for i, label in enumerate(ids):
                    remaining = (totals.sum(0)-totals[i])/(len(values)-counts[i])
                    deletions.append((ds+"|"+str(label), (remaining-points[ds])/4))
        point = sum(points.values())/4
        omissions = np.array([point+d for _, d in deletions])
        percentiles = np.quantile(draws, [.025, .975], axis=0, method="linear")
        for family, (best, options) in winners.items():
            ix = [targets_ix["gIoU", k] for k in options]
            worst = draws[:, ix].min(1)
            lo, hi = np.quantile(worst, [.025, .975], method="linear")
            same = (draws[:, targets_ix["gIoU", best]] <= worst+1e-12).mean()
            for metric in MAIN:
                j = targets_ix[metric, best]
                omit = (None,)*4
                if deletions:
                    a, b = int(omissions[:, j].argmin()), int(omissions[:, j].argmax())
                    omit = (omissions[a, j], omissions[b, j], deletions[a][0], deletions[b][0])
                extra = (None,)*5
                if metric == "gIoU":
                    by_omit = omissions[:, ix].min(1) if deletions else None
                    extra = (lo, hi, same, by_omit.min() if deletions else None,
                             by_omit.max() if deletions else None)
                yield (family, best, len(options), axis, metric, reps, seed, point[j],
                       *percentiles[:, j], *omit, *extra)


def clean(v):
    if isinstance(v, (float, np.floating)):
        return "" if not math.isfinite(v) else format(v, ".15g")
    return v


def csv_outputs(out, stack):
    files = {}
    def add(name, header):
        w = csv.writer(stack.enter_context((out/(name+".csv")).open("w", newline="", encoding="utf-8")))
        w.writerow(header)
        def write(row):
            require(len(row) == len(header), "CSV width mismatch "+name)
            w.writerow(map(clean, row))
        files[name] = write
    add("coverage", ("dataset", "bank", "group", "expected_rows", "loaded_rows",
                     "status", "reason", "score_manifest_sha256"))
    add("methods", IDENT+TABLE)
    add("areas", IDENT+("area",)+TABLE)
    add("sources", IDENT+("source",)+TABLE)
    add("geometry", IDENT+("N_pos",)+GEOMETRY)
    add("routing", IDENT+("index", "rep", "chip", "area", "domain", "source", "host", "control",
                         "edit_seed", "nominal_top", "nominal_left", "nominal_h", "nominal_w",
                         "actual_top", "actual_left", "actual_bottom", "actual_right", "target_pixels",
                         "pos_file", "pos_row", "neg_file", "neg_row", "F_rank_pos", "F_rank_neg",
                         "F_IoU", "F_gIoU", "F_op_pos", "F_op_neg", "F_bracket", "F_worst_IoU"))
    add("timing", IDENT+("stage", "products", "mean_ms", "median_ms", "p95_ms"))
    add("quality", ("dataset", "bank", "scope", "n", "mIoU", "mIoU_sd", "mIoU_min",
                    "mIoU_max", "accuracy", "mean_fit_predict_s", "params"))
    add("quality_models", ("dataset", "bank", "model", "scope", "seed", "epochs", "mIoU",
                           "accuracy", "seconds", "params", "final_training_loss"))
    add("margins", IDENT+("pool", "baseline", "pool_size", "metric", "F", "comparison", "F_minus"))
    add("sensitivity", ("bank", "group", "case", "pool", "baseline", "pool_size", "axis", "metric",
                        "replicates", "seed", "F_minus", "p025", "p975", "omit_min", "omit_max",
                        "omit_min_id", "omit_max_id", "reselect_p025", "reselect_p975",
                        "winner_still_best", "reselect_omit_min", "reselect_omit_max"))
    return files

def quality(folder, ds, bank, writers):
    meta = read(folder/"complete.json")
    path = folder/"quality.json"
    require(meta["quality"] == sha(path), "quality digest mismatch")
    models = read(path)
    require(len(models) == 28 and meta["experiment"] == ds and meta["kind"] == bank,
            "incomplete quality log")
    seed = 130001+1000*list(DATA).index(ds)+100*BANKS.index(bank)
    epochs = 16 if bank == "UNet" else 10
    require(meta["train"] == DATA[ds][0] and meta["test"] == DATA[ds][1] and
            meta["seed"] == seed and meta["epochs"] == epochs, "unexpected training counts or seed")
    require(len({x["weights"] for x in models}) == 28, "duplicate model weight digest")
    for i, model in enumerate(models):
        require(model["seed"] == seed+i and len(model["loss"]) == epochs,
                "unexpected model seed or epoch count")
        values = [model[k] for k in ("miou", "accuracy", "seconds", "params")]
        require(np.isfinite(values+model["loss"]).all() and 0 <= model["miou"] <= 1
                and 0 <= model["accuracy"] <= 1, "non-finite or invalid model quality")
    for i, model in enumerate(models):
        writers["quality_models"]((ds, bank, i, "registered" if i < 20 else "external",
                                   model["seed"], epochs, model["miou"], model["accuracy"],
                                   model["seconds"], model["params"], model["loss"][-1]))
    for tag, sub in (("all", models), ("registered", models[:20]), ("external", models[20:])):
        m = np.array([a["miou"] for a in sub])
        writers["quality"]((ds, bank, tag, len(m), m.mean(), m.std(ddof=1), m.min(), m.max(),
                            np.mean([x["accuracy"] for x in sub]),
                            np.mean([x["seconds"] for x in sub]), sub[0]["params"]))


def export_case(w, ident, pair, entries, d, p, q, offsets, method_order):
    table = pair.summary()
    for row in table_rows(table):
        w["methods"](ident+row)
    for axis, field in (("areas", pair.g), ("sources", pair.s)):
        if field is None:
            continue
        for label in (range(20) if axis == "sources" else np.unique(field)):
            selected = field == label
            if not selected.any():
                for method in pair.m:
                    w[axis](ident+(label,)+descriptor(method)+(0, 0, 0, None, None)
                            +(None,)*(len(METRICS)+len(MAIN)))
                continue
            for row in table_rows(pair.summary(selected)):
                w[axis](ident+(label,)+row)
    if not pair.natural:
        w["geometry"](ident+(len(p),)+pair.geometry())
    ix = q if pair.natural else np.concatenate((p, q))
    for k, stage in enumerate(STAGES):
        ms = d["elapsed"][ix, k]*1000
        w["timing"](ident+(stage, len(ms), ms.mean(), np.median(ms), np.quantile(ms, .95)))
    j = method_order.index("F")
    for k, (a, b) in enumerate(zip(p, q)):
        src, host, ctrl, top, left, h, width, edit = d["route"][a]
        i = int(pair.i[k])
        if pair.natural:
            chip, area, domain = f"ImageNetV2/{i}", "", "ImageNetV2"
            positive, true_box = (None, None), (None,)*5
            report = (None, d["ranks"][b, j], None, None, None, d["op"][b, j], None, None)
        else:
            item = entries[i]
            chip, area, domain = item["chip"], item["grouper"], item["domain"]
            positive = offsets[a]
            true_box = (*d["bbox"][a], d["pixels"][a])
            report = (d["ranks"][a, j], d["ranks"][b, j], d["iou"][a, j],
                      d["iou"][a, j] * (d["ranks"][a, j] == 1), d["op"][a, j], d["op"][b, j],
                      int(pair.bracket[k]) if pair.rect[k] else None,
                      pair.bound[k] if pair.valid[k] else None)
        w["routing"](ident+(i, d["rep"][a], chip, area, domain, src, host, ctrl, edit,
                            top, left, h, width, *true_box, *positive, *offsets[b], *report))
    return table


def aggregate(tables, paired, writers, reps):
    complete = []
    for (bank, group, case), by_ds in tables.items():
        if set(by_ds) != set(DATA):
            continue
        avg = macro([by_ds[ds] for ds in DATA])
        for row in table_rows(avg):
            writers["methods"](identity(MACRO, bank, group, case)+row)
        complete.append([bank, group, case])
        if group == "natural":
            continue
        winners = best_pools(avg)
        for ds, summary in [*by_ds.items(), (MACRO, avg)]:
            for pool, (winner, keys) in winners.items():
                for metric in MAIN+("rankAUC",):
                    f, b = summary["F"][1][metric], summary[winner][1][metric]
                    writers["margins"](identity(ds, bank, group, case)+
                                       (pool, winner, len(keys), metric, f, b, f-b))
        if bank == "R50" and group == "primary":
            for row in contrasts(paired[case], winners, reps, SEED):
                writers["sensitivity"]((bank, group, case)+row)
    return complete


def report(root, output, reps=10_000):
    """Emit fixed-name reports from a read-only root, even with missing datasets."""
    root, output = Path(root).resolve(), Path(output).resolve()
    require(root.is_dir(), "input directory is missing")
    require(root != output and root not in output.parents and output not in root.parents,
            "input and output must be separate, non-overlapping folders")
    require(type(reps) is int and reps >= 2, "invalid bootstrap count")
    output.parent.mkdir(exist_ok=True, parents=True)
    single = root.name if root.name in DATA else None
    with tempfile.TemporaryDirectory(prefix="panel-report-", dir=output.parent) as name:
        temp = Path(name)
        with ExitStack() as stack:
            w = csv_outputs(temp, stack)
            status = summarize(root, single, w, reps)
        status["files"] = {p.name: sha(p) for p in sorted(temp.glob("*.csv"))}
        (temp/"status.json").write_text(json.dumps(status, indent=2, ensure_ascii=False,
                                                  allow_nan=False)+"\n", encoding="utf8")
        output.mkdir(exist_ok=True, parents=True)
        for p in sorted(temp.glob("*.csv")):
            p.replace(output/p.name)
        (temp/"status.json").replace(output/"status.json")
    return status


def summarize(root, single, writers, reps):
    tables, paired = defaultdict(dict), defaultdict(dict)
    missing, invalid, loaded, expected, natural_omitted = [], [], 0, 0, 0
    coverage = {}
    for ds in DATA:
        folder = root if single == ds else root/ds
        present = (single in (None, ds)) and folder.is_dir()
        entries, reason = None, "missing dataset"
        if present:
            try:
                entries = roster(folder/"roster.json", ds)
            except CATCH as err:
                reason = f"roster: {err}"
                (missing if isinstance(err, FileNotFoundError) else invalid).append([ds, reason])
        for bank in BANKS:
            tag = ds+"/"+bank
            branch, info, digest = folder/bank, {}, ""
            scores = branch/"scores"
            if present:
                try:
                    quality(branch, ds, bank, writers)
                except CATCH as err:
                    (missing if isinstance(err, FileNotFoundError) else invalid).append(
                        [tag, "model quality: "+str(err)])
                try:
                    source = scores/"complete.json"
                    meta = read(source)
                    digest = sha(source)
                    info = {v["group"]: v for v in meta}
                    require(len(info) == len(meta) and set(info) <= {x[0] for x in design(ds, bank)},
                            "duplicate or unexpected score group")
                except FileNotFoundError:
                    info = {}
                except CATCH as err:
                    invalid.append([tag, "score manifest: "+str(err)])
                    info = {}
            coverage[tag] = []
            for group, ids, cases, replicas in design(ds, bank):
                total = len(ids)*len(cases)*replicas*2
                expected += total
                count, state, message = 0, "missing", ""
                key = tag+"/"+group
                try:
                    if group not in info:
                        raise FileNotFoundError("no completed manifest for this group")
                    if entries is None and group != "natural":
                        raise FileNotFoundError(reason)
                    methods, d, offsets, splits = load_group(
                        scores, info[group], ds, group, ids, cases, replicas)
                    groups = {case: Pairs(methods, d, p, q, entries, group == "natural")
                              for case, (p, q) in splits.items()}
                    for case, pair in groups.items():
                        p, q = splits[case]
                        ident = identity(ds, bank, group, case)
                        tables[bank, group, case][ds] = export_case(
                            writers, ident, pair, entries, d, p, q, offsets, methods)
                        if group == "primary":
                            paired[case][ds] = pair
                    del d, groups
                    loaded += total
                    if group == "natural":
                        natural_omitted += total//2
                    count, state = total, "complete"
                    coverage[tag].append(group)
                except FileNotFoundError as err:
                    message = str(err)
                    missing.append([key, message])
                except CATCH as err:
                    state, message = "invalid", str(err)
                    invalid.append([key, message])
                writers["coverage"]((ds, bank, group, total, count, state, message, digest))
    completed = aggregate(tables, paired, writers, reps)
    bench_status = "missing"
    if not single and (root/"status.json").is_file():
        try:
            bench_status = read(root/"status.json")["status"]
        except CATCH as err:
            invalid.append(["status.json", str(err)])
    if bench_status != "completed":
        missing.append(["status.json", f"benchmark terminal status: {bench_status}"])
    return dict(complete=not missing and not invalid and loaded == expected and reps == 10_000,
                scores_complete=loaded == expected, expected_products=expected,
                loaded_products=loaded, reported_products=loaded-natural_omitted,
                excluded_natural_positives=natural_omitted, bench_status=bench_status,
                completed_groups=coverage,
                macro_conditions=completed, missing=missing, invalid=invalid,
                bootstrap=dict(reps=reps, seed=SEED, quantile="linear", numpy=np.__version__,
                               frozen_reps=reps == 10_000),
                notes=[
                    "Tables cover completed paired score groups only. No missing groups imputed.",
                    "Counts are totals. Macro metrics are equal means of four within-dataset estimates.",
                    "Ranks are recomputed from 20 scores with ties within 1e-8. Rank 1 is detection.",
                    "gIoU is mean positive full-mask IoU with non-detections zeroed. IoU is ungated.",
                    "Rank AUC compares all positive/negative ranks within dataset, half credit on ties.",
                    "Empty denotes a zero-area report. Flat denotes a score range at most 1e-8.",
                    "Any-winner is post-hoc rejection of any ID on a negative, never a valid fixed-ID FPR.",
                    "Natural uses only negatives, excludes label-dependent X, and has no geographic groups.",
                    "Unobserved source IDs have zero denominators and blank rates, not zero errors.",
                    "Reported product counts include repeated cases and do not count independent scenes.",
                    "In host runs registered is R50, external maps are from the named bank.",
                    "Margins choose one method per pool by maximum four-dataset mean gIoU; ties by name.",
                    "Sensitivity resamples whole areas or sources independently within each fixed dataset.",
                    "Sources are model indices within the registered bank and dataset. Axes are separate.",
                    "Reselection minimizes mean paired gIoU differences over pool members on each draw.",
                    "Ranges are descriptive, without joint or post-selection significance guarantees.",
                    "Bracket is over all rectangular positives. The bound concerns only nested boxes.",
                    "Timing in ms per product, stage bundles not per-method or end-to-end latency.",
                    "Host, base and primary use the locked two-ID draw before truncating replicas.",
                    "Coverage and summary checks use recorded scores and per-model quality metrics."
                ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reps", type=int, default=10_000, help="use 10000 for the main comparison")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    if args.require_complete and args.reps != 10_000:
        parser.error("The primary comparison requires 10000 replicates")
    try:
        status = report(args.benchmark, args.output, args.reps)
    except CATCH as err:
        parser.error(str(err))
    print(json.dumps({k: status[k] for k in ("complete", "loaded_products", "expected_products",
                                               "invalid")}, ensure_ascii=False))
    if status["invalid"]:
        raise SystemExit(2)
    if args.require_complete and not status["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
