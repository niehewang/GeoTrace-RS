"""Exploratory paired-identity audit of stored categorical maps (NumPy).

python -B tools/counterfactual.py BENCHMARK NEW_OUTPUT [--require-complete]
python -B tools/counterfactual.py --self-test

Each run reads all locally completed branches. Rerun to a fresh directory
as branches arrive. No training, inference, filtering or product generation.
The strict mode additionally checks all four dataset inventories.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

import numpy as np

DATA = {"LandCover": (0, 5, 120, 3), "Mass": (1, 2, 90, 3),
        "DeepEarthMY": (2, 7, 112, 4), "LoveDA": (3, 7, 120, 4)}
BANKS = {"R50": ("primary", "shape", "change", "size", "params", "natural"),
         "Repeat": ("base",), "CNX": ("base", "host"), "UNet": ("base", "host")}
BASE = ("mode3", "noise64")
CASES = dict(primary=("direct", *BASE, "mode7"),
             shape=("notched", "thin", "oval", "edge", "separate", "complex", "plain"),
             change=("noise256", "noise16", "regular", "shift1", "shift2", "mode5",
                     "mode9", "resample", "twice"),
             size=tuple("side"+str(n) for n in (12, 18, 24, 32, 48, 64)),
             params=BASE, natural=("mode3",), base=BASE, host=BASE)
EXTERNAL = ("agreement", "AKH", "SAC-normal", "SAC-source", "FBI3070", "EC",
            "ModelDiff-natural", "CKA", "kappa", "mIoU")
METHODS = {"F", "D", "unscaled", "inner", "outer", "mid", "nofilter", "global",
           "binarycos", "support", "area", "excess", "area_exact"}
METHODS.update(scope + norm + measure for scope in ("Grid-", "Shared-")
               for norm in ("", "Z-") for measure in EXTERNAL)
EXTRA = dict(primary={"G", "log", "grid_F"},
             params={"radius1", "radius3", "radius7", "radius11", "min4", "min12", "min16"})
IDENT = ("dataset", "bank", "registered", "group", "case")
TOL = 1e-8
M, SIDE = 20, 128
SAME_FIELDS = ("scores", "ranks", "loc", "op", "inner", "outer", "iou")
TOTAL = 20344


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def spec(ds, group):
    code, _, count, step = DATA[ds]
    indices = range(count) if group in ("base", "primary") else range(0, count, step)
    if group == "natural":
        indices = range(100)
    reps = 2 if group == "primary" else 1
    return dict(cases=list(CASES[group]), indices=list(indices), replicas=reps,
                seed=150000+1000*code, rows=2*reps*len(indices)*len(CASES[group]))


@lru_cache(maxsize=2048)
def route(seed, rep):
    """Check stored metadata only. The second stream is independent of the query index."""
    src = np.random.default_rng([seed, 1]).choice(M, 2, replace=False)[rep]
    rng = np.random.default_rng([seed, 2, rep])
    bg, ext = rng.choice(np.arange(M, M+8), 2, replace=False)
    y, x = rng.random(2)
    h, w = rng.integers(26, 47, 2)
    return tuple(map(int, (src, bg, ext, y*(129-h), x*(129-w), h, w, rng.integers(0, 2**31))))


def patch_mask(mask, case, path):
    """Shifted evaluation masks cannot in general be inverted at the crop boundary."""
    if case not in ("shift1", "shift2"):
        return mask
    _, _, _, y, x, h, w, _ = path
    initial = np.zeros_like(mask)
    initial[y:y+h, x:x+w] = True
    offset = int(case[-1])
    check(np.array_equal(mask, initial[:, np.maximum(0, np.arange(mask.shape[1])-offset)]),
          "shifted evaluation mask inconsistent with the splice")
    return initial


def partition(registry, control, mask, src):
    """Count exact equality of *raw* hard labels on the actual splice.

    Keys are entire byte strings. Dictionary collisions are resolved by exact
    bytes equality. No output rerendering or thresholding is used.
    """
    check(mask.any() and registry.shape == (M, *mask.shape) and control.shape == mask.shape,
          "invalid splice")
    ids = defaultdict(list)
    keys = [z.tobytes() for z in registry[:, mask]]
    for j, key in enumerate(keys):
        ids[key].append(j)
    same = ids[keys[src]]
    control_class = ids.get(control[mask].tobytes(), [])
    return dict(patch_classes=len(ids), patch_top1_upper_uniform=len(ids)/M,
                query_class_size=len(same), query_peers=len(same)-1,
                query_peer_ids=" ".join(str(i) for i in same if i != src),
                control_matching_ids=len(control_class), query_eq_control_raw=int(src in control_class))


def check_paired_outputs(d, p, n, same, tag):
    if same:
        for key in SAME_FIELDS:
            check(np.array_equal(d[key][p], d[key][n]), tag+" identical products differ on "+key)


def shared_noise(d, clean_indices, noise_indices, c, tag):
    """Compare both modular offsets and complete pixelwise difference sets."""
    i, j = clean_indices
    p, q = noise_indices
    g = d["product"]
    check(np.array_equal(d["mask"][i], d["mask"][p]), tag+" clean/noisy masks differ")
    check(np.array_equal(g[i] != g[j], g[p] != g[q]), tag+" changed-set mismatch")
    plus = (g[p].astype(np.int16)-g[i]) % c
    minus = (g[q].astype(np.int16)-g[j]) % c
    check(np.array_equal(plus, minus), tag+" different noise offsets")
    return int(np.count_nonzero(plus))


def pair(d, pos, neg, f_index, registry, control, path, case, tag):
    src = path[0]
    check(np.array_equal(d["mask"][pos], d["mask"][neg]), tag+" pair mask")
    mask = np.unpackbits(d["mask"][pos]).reshape(SIDE, SIDE).astype(bool)
    raw_mask = patch_mask(mask, case, path)
    g, h = d["product"][pos], d["product"][neg]
    change = g != h
    raw = (registry[src] != control) & raw_mask
    changed = int(change.sum())
    same = int(changed == 0)
    check_paired_outputs(d, pos, neg, same, tag)
    check(raw.any() or same, tag+" identical raw splice changed the product")
    if case == "direct":
        check(np.array_equal(change, raw), tag+" direct difference set")
    equivalence = partition(registry, control, raw_mask, src)
    check(equivalence["query_eq_control_raw"] == int(not raw.any()), tag+" patch identity mismatch")
    rank_pos, rank_neg = map(int, d["ranks"][[pos, neg], f_index])
    hit, false_hit = int(rank_pos == 1), int(rank_neg == 1)
    beyond = int(np.count_nonzero(change & ~mask))
    return dict(raw_pixels=int(raw_mask.sum()), eval_pixels=int(mask.sum()),
                raw_changed=int(raw.sum()), changed=changed, inside=changed-beyond, outside=beyond,
                outside_any=int(beyond > 0), same=same, collapsed=int(same and raw.any()),
                F_pos_rank=rank_pos, F_neg_rank=rank_neg,
                F_pos=hit, F_neg=false_hit, F_delta=hit-false_hit,
                **equivalence)


def read_chunk(file, group, classes):
    with np.load(file, allow_pickle=False) as data:
        names = data["methods"].tolist()
        d = {k: data[k] for k in ("index", "rep", "seed", "route", "case", "reuse",
                                   "product", "mask", *SAME_FIELDS)}
    expected = METHODS | EXTRA.get(group, set())
    check(set(names) == expected and len(names) == len(expected), file.name+" method roster")
    n, m = len(d["index"]), len(names)
    shapes = dict(index=(), rep=(), seed=(), case=(), reuse=(), route=(8,),
                  product=(SIDE, SIDE), mask=(SIDE*SIDE//8,), scores=(m, M),
                  loc=(m, 4), ranks=(m,), op=(m,), iou=(m,), inner=(4,), outer=(4,))
    check(n > 0 and all(d[k].shape == (n, *s) for k, s in shapes.items()), file.name+" bad shape")
    check(d["reuse"].dtype == np.bool_ and d["mask"].dtype == d["product"].dtype == np.uint8
          and d["product"].max() < classes, file.name+" bad dtype/range")
    for key in ("index", "rep", "seed", "route", "ranks", "loc", "op", "inner", "outer"):
        check(d[key].dtype.kind in "iu", file.name+" noninteger "+key)
    values = d["scores"]
    check(np.isfinite(values).all() and np.isfinite(d["iou"]).all(), file.name+" nonfinite")
    target = d["route"][:, 0]
    check(np.all((0 <= target) & (target < M)), file.name+" bad target")
    # All methods use the same preassigned identity and frozen conservative rank.
    designated = np.take_along_axis(values, target[:, None, None], axis=2)
    check(np.array_equal(d["ranks"], (values >= designated-TOL).sum(axis=2)),
          file.name+" stored rank inconsistency")
    return d, names.index("F")


def analyze_chunk(file, ds, bank, group, spec0, registered, outside, seen):
    c = DATA[ds][1]
    d, f_index = read_chunk(file, group, c)
    groups = defaultdict(dict)
    accepted = set(spec0["indices"])
    for i in range(len(d["index"])):
        j, rep = int(d["index"][i]), int(d["rep"][i])
        label = str(d["case"][i]), bool(d["reuse"][i])
        seed = spec0["seed"] + j
        check(j in accepted and 0 <= rep < spec0["replicas"] and d["seed"][i] == seed
              and tuple(d["route"][i]) == route(seed, rep), file.name+" route mismatch")
        check(label not in groups[j, rep] and label[0] in spec0["cases"], file.name+" duplicate case")
        groups[j, rep][label] = i
    out = []
    for (j, rep), rows in sorted(groups.items()):
        tag = f"{ds}/{bank}/{group}/{j}/{rep}"
        check((j, rep) not in seen and len(rows) == 2*len(spec0["cases"]), tag+" incomplete pair")
        seen.add((j, rep))
        path = route(spec0["seed"]+j, rep)
        src, bg, ext, *_, edit_seed = path
        def indices(case):
            return rows[case, True], rows[case, False]
        noise_pixels = None
        if "noise64" in spec0["cases"]:
            noise_pixels = shared_noise(d, indices("mode3"), indices("noise64"), c, tag)
        for case in spec0["cases"]:
            values = pair(d, *indices(case), f_index, registered[:M, j], outside[ext, j],
                          path, case, tag+"/"+case)
            out.append(dict(dataset=ds, bank=bank, registered="R50" if group == "host" else bank,
                            group=group, case=case, index=j, rep=rep, source=src, background=bg,
                            control=ext, edit_seed=edit_seed,
                            verified_noise_pixels=noise_pixels if case == "noise64" else None, **values))
    return out


def ratio(a, b):
    return a/b if b else None


def summary(records, quantiles=True):
    n = len(records)
    def total(k):
        return sum(r[k] for r in records)
    same, visible = total("same"), n-total("same")
    plus, minus = total("F_pos"), total("F_neg")
    eq_hits = sum(r["same"] * r["F_neg"] for r in records)
    check(eq_hits == sum(r["same"] * r["F_pos"] for r in records), "F decisions disagree")
    check(abs(plus-minus) <= visible and 0 <= plus-eq_hits <= visible, "empirical pair bound")
    result = dict(pairs=n, equal_pairs=same, equal_rate=ratio(same, n),
                  equal_raw_pairs=total("query_eq_control_raw"), post_collapses=total("collapsed"),
                  distinct_pairs=visible, changed_pixels=total("changed"), inside_pixels=total("inside"),
                  outside_pixels=total("outside"), fraction_outside=ratio(total("outside"), total("changed")),
                  outside_pair_rate=ratio(total("outside_any"), n),
                  F_same_hit_count=eq_hits, F_pos_count=plus, F_neg_count=minus,
                  F_pos_rate=ratio(plus, n), F_neg_rate=ratio(minus, n), F_gap=ratio(plus-minus, n),
                  abs_gap_upper=ratio(visible, n), F_gap_upper_given_neg=ratio(visible+eq_hits-minus, n),
                  F_gap_if_distinct=ratio(plus-minus, visible),
                  query_shared_rate=ratio(sum(r["query_peers"] > 0 for r in records), n),
                  mean_query_class=ratio(total("query_class_size"), n),
                  mean_patch_classes=ratio(total("patch_classes"), n),
                  uniform_top1_upper=ratio(total("patch_classes"), M*n))
    if quantiles:
        for key in ("raw_changed", "changed", "inside", "outside", "query_class_size"):
            values = np.asarray([r[key] for r in records])
            result[key+"_mean"] = float(values.mean())
            for p, val in zip((0, 5, 25, 50, 75, 95, 100),
                              np.percentile(values, (0, 5, 25, 50, 75, 95, 100), method="linear")):
                result[f"{key}_p{p:02d}"] = float(val)
    return result


def tables(records):
    groups = defaultdict(list)
    for row in records:
        groups[tuple(row[k] for k in IDENT)].append(row)
    condition, fixed, histogram = [], [], []
    for key, rows in sorted(groups.items()):
        index = dict(zip(IDENT, key))
        condition.append(dict(index, **summary(rows)))
        for src in range(M):
            sub = [r for r in rows if r["source"] == src]
            fixed.append(dict(index, source=src, **summary(sub, quantiles=False)))
        counts = Counter(r["query_class_size"] for r in rows)
        for size in range(1, M+1):
            histogram.append(dict(index, query_class_size=size, pairs=counts[size],
                                  fraction=counts[size]/len(rows)))
    # Never pool unrelated conditions. Only linear per-pair rates get macro means.
    pooled = defaultdict(list)
    for row in condition:
        pooled[tuple(row[k] for k in IDENT[1:])].append(row)
    macro = []
    for key, rows in sorted(pooled.items()):
        if {r["dataset"] for r in rows} != set(DATA):
            continue
        values = {k: sum(r[k] for r in rows)/len(DATA) for k in (
            "equal_rate", "outside_pair_rate", "changed_mean", "inside_mean", "outside_mean",
            "F_pos_rate", "F_neg_rate", "F_gap", "abs_gap_upper", "F_gap_upper_given_neg",
            "query_shared_rate", "mean_query_class", "mean_patch_classes", "uniform_top1_upper")}
        macro.append(dict(zip(IDENT[1:], key), total_pairs=sum(r["pairs"] for r in rows), **values))
    return {"pairs": records, "conditions": condition, "fixed_source": fixed,
            "class_counts": histogram, "macro": macro}


def receipt(root, strict):
    if not strict:
        return None
    index = load(root/"all_files.json")
    status = load(root/"status.json")
    expected = {k: h for k, h in index.items() if "/weights/" not in k}
    expected["all_files.json"] = sha(root/"all_files.json")
    check(status["status"] == "completed" and status["outputs"] == expected,
          "incomplete benchmark file inventory")
    verified = [[ds, bank, sum(spec(ds, g)["rows"] for g in labels)]
                for ds in DATA for bank, labels in BANKS.items()]
    check(sha(root/"verified.json") == index["verified.json"] and load(root/"verified.json") == verified
          and sum(row[2] for row in verified) == TOTAL, "global branch counts")
    return index


def run(root, dest, strict=False):
    root, dest = root.resolve(), dest.resolve()
    check(root.is_dir(), "missing benchmark root")
    check(not dest.exists() and not dest.is_relative_to(root), "use a fresh output outside the input tree")
    index = receipt(root, strict)
    sources, processed, skipped, records = {}, {}, {}, []

    def verify(path, expected=None):
        key = path.relative_to(root).as_posix()
        actual = sha(path)
        if expected is not None:
            check(actual == expected, "manifest mismatch "+key)
        if index is not None:
            check(index[key] == actual, "global hash mismatch "+key)
        sources[key] = actual

    def read(path):
        verify(path)
        return load(path)

    def predictions(ds, bank, natural=False):
        folder = root/ds/bank
        meta = read(folder/"complete.json")
        _, classes, n, _ = DATA[ds]
        check((meta["kind"], meta["experiment"], meta["classes"], meta["test"]) == (bank, ds, classes, n),
              f"{ds}/{bank} wrong model-bank metadata")
        filename = folder/("outside.npz" if natural else "maps.npz")
        verify(filename, None if natural else meta["maps"])
        with np.load(filename, allow_pickle=False) as data:
            arr = data["maps"]
        check(arr.shape == (28, 100 if natural else n, SIDE, SIDE)
              and arr.dtype == np.uint8 and arr.max() < classes, "invalid map stack "+filename.name)
        return arr

    for ds in DATA:
        r50 = None
        for bank, labels in BANKS.items():
            folder = root/ds/bank
            branch = ds+"/"+bank
            if not (folder/"scoring.json").is_file():
                skipped[branch] = "no scoring receipt"
                continue
            status = read(folder/"scoring.json")
            if status["status"] != "completed":
                skipped[branch] = str(status["status"])
                continue
            check(status["exit"] == 0, branch+" failed process")
            if "host" in labels and r50 is None:
                if not (root/ds/"R50"/"maps.npz").is_file():
                    skipped[branch] = "missing R50 maps needed by host"
                    continue
                r50 = predictions(ds, "R50")
            scores = folder/"scores"
            groups = read(scores/"complete.json")
            check([g["group"] for g in groups] == list(labels), branch+" group roster")
            own = predictions(ds, bank)
            if bank == "R50":
                r50 = own
            group_counts = {}
            for group in groups:
                label = group["group"]
                spec0 = spec(ds, label)
                check(all(group[k] == v for k, v in spec0.items()), branch+" wrong design "+label)
                check(set(group["hashes"]) == {p.name for p in scores.glob(label+"_*.npz")},
                      branch+" chunk roster "+label)
                registered = outside = own
                if label == "host":
                    registered = r50
                if label == "natural":
                    registered = outside = predictions(ds, bank, True)
                seen = set()
                count = len(records)
                for filename, digest in sorted(group["hashes"].items()):
                    check(re.fullmatch(label+r"_[0-9]+\.npz", filename), "unexpected chunk name")
                    file = scores/filename
                    verify(file, digest)
                    records.extend(analyze_chunk(file, ds, bank, label, spec0, registered, outside, seen))
                pairs = len(records)-count
                check(2*pairs == group["rows"] and len(seen) == len(group["indices"])*group["replicas"],
                      branch+" incomplete pair roster "+label)
                group_counts[label] = pairs
            processed[branch] = group_counts
            print(branch, sum(group_counts.values()), "pairs", flush=True)
            del own, registered, outside
    check(processed, "no complete branches")
    if strict or not skipped:
        check(not skipped and len(processed) == 16 and len(records)*2 == TOTAL, "incomplete four-library return")
    results = tables(records)
    files = {}
    dest.mkdir(parents=True, exist_ok=False)
    for name, rows in results.items():
        if not rows:
            continue
        path = dest/(name+".csv")
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["analysis", *rows[0]])
            writer.writeheader()
            writer.writerows(dict(analysis="exploratory", **row) for row in rows)
        files[path.name] = sha(path)
    report = dict(analysis="exploratory", schema="paired-identity-v1", complete_receipt=strict,
                  full_branch_counts=not skipped, script_sha256=sha(Path(__file__)),
                  active=processed, pending=skipped, sources=sources,
                  pairs=len(records), products=len(records)*2, equal_outputs_checked=sum(r["same"] for r in records),
                  paired_noise_checks=sum(r["case"] == "noise64" for r in records),
                  checked_fields=list(SAME_FIELDS), outputs=files)
    (dest/"status.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                                    encoding="utf-8")
    print("exploratory", report["pairs"], "pairs in", len(processed), "branches")


def self_test():
    """Hand-built fixtures only. Never opens input trees or creates files."""
    from io import BytesIO
    def rejects(fn, part):
        try:
            fn()
        except ValueError as err:
            check(part in str(err), str(err))
            return
        raise AssertionError("expected failure "+part)

    check(sum(spec(ds, g)["rows"] for ds in DATA for groups in BANKS.values() for g in groups)
          == TOTAL, "design total")
    h = SIDE
    mask = np.zeros((h, h), bool)
    mask[48:72, 99:128] = True
    path = (0, 21, 22, 48, 99, 24, 29, 0)
    shifted = np.pad(mask[:, :-2], ((0, 0), (2, 0)), mode="edge")
    check(np.array_equal(patch_mask(shifted, "shift2", path), mask), "edge inversion")
    registry = np.zeros((M, h, h), "uint8")
    registry[1, 0, 0] = 2   # differences outside the mask do not split a class
    registry[2:, 54, 101] = 1
    other = np.zeros((h, h), "uint8")
    other[54, 101] = 1
    grouped = partition(registry, other, mask, 0)
    check(grouped["patch_classes"] == 2 and grouped["query_class_size"] == 2
          and grouped["query_peer_ids"] == "1" and grouped["control_matching_ids"] == 18
          and grouped["patch_top1_upper_uniform"] == .1, "identity partition")
    d = dict(product=np.zeros((4, h, h), "uint8"), mask=np.tile(np.packbits(mask), (4, 1)),
             scores=np.zeros((4, 1, M)), loc=np.zeros((4, 1, 4), int), op=np.ones((4, 1), int),
             inner=np.zeros((4, 4), int), outer=np.zeros((4, 4), int), iou=np.zeros((4, 1)),
             ranks=np.full((4, 1), M, int))
    def example(case="mode3"):
        return pair(d, 0, 1, 0, registry, other, path, case, "synthetic")
    a = example()
    check(a["same"] == a["collapsed"] == 1 and a["raw_changed"] == 1, "lost difference")
    for key in SAME_FIELDS:
        d[key][0].flat[0] += 1
        rejects(example, key)
        d[key][0].flat[0] -= 1
    other[54, 101] = 0
    b = example()
    check(b["same"] and b["query_eq_control_raw"] and not b["collapsed"], "raw alias")
    d["product"][1, 54, 101] = 1
    rejects(example, "identical raw")
    other[54, 101] = 1
    check(example("direct")["changed"] == 1, "direct")
    d["product"][0, 47, 104] = 2
    d["ranks"][0, 0] = 1
    c = example()
    check(c["changed"] == 2 and c["outside"] == 1 and c["F_delta"] == 1, "outside")
    rejects(lambda: example("direct"), "direct difference")
    d["product"][2:] = (d["product"][:2] + 1) % 3
    verify = lambda: shared_noise(d, (0, 1), (2, 3), 3, "synthetic")
    check(verify() == SIDE*SIDE, "common addition")
    d["product"][2, 54, 101] = 0
    rejects(verify, "offsets")
    d["product"][2, 54, 101] = 2
    rejects(verify, "changed-set")
    result = summary([a, b, c])
    check(result["equal_rate"] == 2/3 and result["F_gap"] == result["abs_gap_upper"] == 1/3
          and result["F_gap_if_distinct"] == 1 and result["outside_pixels"] == 1, "summary")
    same_only = summary([a, b])
    check(same_only["F_gap_if_distinct"] is None and same_only["fraction_outside"] is None, "empties")
    rows = [dict(c, dataset=ds, bank="R50", registered="R50", group="primary", case="mode3",
                 source=0) for ds in DATA]
    check(not tables(rows[:3])["macro"] and tables(rows)["macro"][0]["F_gap"] == 1, "macro")
    check(summary([], False)["F_pos_rate"] is None, "unobserved fixed query")
    # Shuffled rows and method order in a synthetic, in-memory NPZ chunk.
    arr = np.zeros((M+8, 1, SIDE, SIDE), np.uint8)
    names = sorted(METHODS, reverse=True)
    m = len(names)
    spec0 = spec("LandCover", "base")
    trace = route(spec0["seed"], 0)
    inputs = dict(index=np.zeros(4, int), rep=np.zeros(4, int),
                  seed=np.full(4, spec0["seed"]), route=np.tile(trace, (4, 1)),
                  methods=np.array(names), mask=d["mask"],
                  case=np.array(["noise64", "mode3", "mode3", "noise64"]),
                  reuse=np.array([False, True, False, True]), product=np.zeros((4, h, h), "uint8"),
                  scores=np.zeros((4, m, M)), ranks=np.full((4, m), M, "uint8"),
                  loc=np.zeros((4, m, 4), "int16"), iou=np.zeros((4, m)),
                  op=np.ones((4, m), "uint8"), inner=d["inner"], outer=d["outer"])
    inputs["product"][[0, 3], 12, 13] = 1
    def analyze():
        stream = BytesIO()
        stream.name = "base_000.npz"
        np.savez(stream, **inputs)
        stream.seek(0)
        return analyze_chunk(stream, "LandCover", "Repeat", "base", spec0, arr, arr, set())
    clean, noisy = analyze()
    check(clean["query_class_size"] == M and noisy["same"] == 1
          and noisy["verified_noise_pixels"] == 1, "end-to-end synthetic chunk")
    inputs["ranks"][0, 0] -= 1
    rejects(analyze, "rank inconsistency")
    inputs["ranks"][0, 0] += 1
    inputs["route"][0, 1] += 1
    rejects(analyze, "route mismatch")
    print("synthetic checks passed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", nargs="?", type=Path)
    p.add_argument("output", nargs="?", type=Path)
    p.add_argument("--require-complete", action="store_true")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        if args.root or args.output or args.require_complete:
            p.error("--self-test has no input or output paths")
        self_test()
    else:
        if not args.root or not args.output:
            p.error("supply BENCHMARK and a new output directory")
        run(args.root, args.output, args.require_complete)


if __name__ == "__main__":
    main()
