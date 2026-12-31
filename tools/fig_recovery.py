"""Post-edit source recovery conditional on detection before editing.

Run python -B tools/fig_recovery.py out out/plots/recovery.pdf after
the four per-dataset mechanism caches have been computed.
"""
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

from figure_style import ORANGE, TEAL, final, make, number_axis, read, sha


DATASETS = {
    "LandCover": ("LandCover.ai", 240),
    "Mass": ("Massachusetts", 180),
    "DeepEarthMY": ("DeepEarthMY", 224),
    "LoveDA": ("LoveDA", 240),
}

METHODS = {"F": ("GeoTrace", TEAL), "D": ("Strict scan", ORANGE)}

def score_overlaps(root, name, data):
    base = root / "benchmark" / name / "R50" / "scores"
    info = json.loads((base / "complete.json").read_text(encoding="utf8"))
    groups = [g for g in info if g["group"] == "primary"]
    assert len(groups) == 1
    files = groups[0]["hashes"]
    assert set(files) == {p.name for p in base.glob("primary_*.npz")}
    routes = {(int(r["index"]), int(r["rep"])): r for r in data}
    seen = set()
    for filename, digest in sorted(files.items()):
        path = base / filename
        assert sha(path) == digest
        with np.load(path, allow_pickle=False) as z:
            methods = list(z["methods"])
            cols = {method: methods.index(method) for method in METHODS}
            t = {k: z[k] for k in ("reuse", "case", "index", "rep", "route", "mask",
                                    "scores", "ranks", "iou", "loc")}
        for i in np.flatnonzero(t["reuse"] & (t["case"] == "noise64")):
            key = int(t["index"][i]), int(t["rep"][i])
            assert key in routes and key not in seen
            seen.add(key)
            r = routes[key]
            source, back, control, y, x, h, w, seed = map(int, t["route"][i])
            assert (source, back, control, seed) == tuple(
                int(r[k]) for k in ("source", "back", "ctrl", "edit_seed"))
            assert (y, x, y + h, x + w) == tuple(int(r["truth_" + u]) for u in "tlbr")
            truth = np.unpackbits(t["mask"][i]).reshape(128, 128).astype(bool)
            assert truth.sum() == h * w and truth[y:y+h, x:x+w].all()
            for method, j in cols.items():
                scores = t["scores"][i, j]
                rank = int((scores >= scores[source] - 1e-8).sum())
                assert rank == t["ranks"][i, j] == int(r[method + "_post_rank"])
                a, b, c, d = map(int, t["loc"][i, j])
                assert 0 <= a <= c <= 128 and 0 <= b <= d <= 128
                overlap = int(truth[a:c, b:d].sum())
                union = int(truth.sum()) + (c-a) * (d-b) - overlap
                assert abs(overlap / union - t["iou"][i, j]) < 1e-10
                r[method + "_overlap"] = overlap
                r[method + "_union"] = union
    assert seen == set(routes)
    return sha(base / "complete.json")


def collect(root):
    rows, inputs = [], {}
    for name, (_, size) in DATASETS.items():
        path = root / ("mech_" + name) / ("cache_" + name + ".csv")
        data = read(path)
        inputs[name] = dict(cache=sha(path), scores=score_overlaps(root, name, data))
        assert all(row["dataset"] == name for row in data)
        assert len(data) == size
        assert {(int(r["index"]), int(r["rep"])) for r in data} == {
            (i, j) for i in range(size // 2) for j in (0, 1)
        }
        rows.extend(data)
    selected = []
    for m in METHODS:
        for r in rows:
            if r[m + "_rank"] != "1":
                continue
            assert r[m + "_nonempty"] == "1"
            observed = int(r[m + "_observed"])
            post = int(r[m + "_post_rank"])
            assert 1 <= post <= 20 and observed in (0, 1)
            blocked = int(r[m + ("_box_conflict" if m == "F" else "_box_edited")]) > 0
            assert observed == int(not blocked)
            selected.append(
                dict(method=m, dataset=r["dataset"], index=r["index"], rep=r["rep"],
                     source=r["source"], seed=r["edit_seed"], survived=observed,
                     rank_after=post, hit=int(post == 1),
                     intersection=r[m + "_overlap"], union=r[m + "_union"])
            )
    return selected, inputs


def profile(selected):
    """Each ordinate counts hits with IoU at least the threshold.

    The value at zero includes detections with zero intersection. A miss
    always contributes zero. The denominator includes every selected case.
    """
    n = len(selected)
    assert n > 0
    overlap = np.array([r["intersection"] / r["union"] for r in selected if r["hit"]])
    thresholds = np.unique(np.r_[0., overlap, .5, 1.])
    counts = (overlap[None, :] >= thresholds[:, None]).sum(axis=1)
    assert counts[0] == len(overlap)
    assert np.all(counts[:-1] >= counts[1:])
    assert counts[thresholds == .5].item() == sum(
        r["hit"] and 2 * r["intersection"] >= r["union"] for r in selected)
    rate = counts / n
    # A pre-step spans (threshold[i-1], threshold[i]]. Its area is the
    # average IoU across the selected cases, counting each miss as zero.
    assert abs(np.dot(rate[1:], np.diff(thresholds)) - overlap.sum() / n) < 1e-12
    return thresholds, rate, dict(blocked=n, detected=len(overlap),
                                  detected_at_half=int(sum(overlap >= .5)))


def draw(source, dest):
    rows, inputs = collect(Path(source))
    summary = {m: {} for m in METHODS}
    w, h = 516, 161
    fig, axes = make(w, h, 4)
    fig.subplots_adjust(left=.083, right=.989, top=.748, bottom=.2, wspace=.14)
    legend = []
    for j, (ds, (name, _)) in enumerate(DATASETS.items()):
        ax = axes[j]
        ax.set(xlim=(-.028, 1.023), ylim=(-.034, 1.035))
        ax.set_xticks([0, .25, .5, .75, 1], ["0", "0.25", "0.5", "0.75", "1"])
        ax.tick_params(axis="x", pad=2.5)
        number_axis(ax, [0, .25, .5, .75, 1], perc=True)
        if j == 0:
            ax.set_ylabel("Fraction recovered", labelpad=2.1)
        else:
            ax.tick_params(axis="y", labelleft=False)
        ax.set_title(name, pad=14.0)
        for k, (m, (label, color)) in enumerate(METHODS.items()):
            selected = [r for r in rows if r["dataset"] == ds and r["method"] == m
                        and not r["survived"]]
            x, y, stats = profile(selected)
            summary[m][ds] = stats
            fill = ("#BBE4DD", "#F9D6AB")[k]
            marker = ("o", "s")[k]
            face = (color, "white")[k]
            ax.fill_between(x, y, 0, step="pre", color=fill, alpha=.85, lw=0, zorder=1.1)
            trace, = ax.step(x, y, where="pre", color=color, lw=1.2, linestyle=('solid', (0, (3.5, 1.3)))[k], zorder=3)
            assert np.array_equal(trace.get_xdata(), x) and np.array_equal(trace.get_ydata(), y)
            at = (x == 0) | (x == .5)
            ax.plot(x[at], y[at], ls="none", marker=marker, ms=4.25, mfc=face, mec=color,
                    mew=.95, clip_on=False, zorder=5)
            xp = (.139, .654)[k]
            ax.plot([xp-.065], [1.068], transform=ax.transAxes, ls="none", marker=marker,
                    ms=4.25, mfc=face, mec=color, mew=.95, clip_on=False)
            ax.text(xp, 1.068, f"{stats['detected_at_half']}/{stats['blocked']}",
                    transform=ax.transAxes, ha="left", va="center",
                    color=color, fontsize=9.55, weight="bold")
            if j == 0:
                legend.append(Line2D([0], [0], label=label, lw=1.28, color=color, marker=marker,
                                     linestyle=('solid', (0, (3.5, 1.3)))[k], mfc=face, mec=color, ms=4.5, mew=.95))
        ax.axvline(.5, color="#668298", lw=.65, ls=(0, (3, 2)), zorder=2)
    fig.text(.532, .039, "Minimum localization IoU", ha="center", fontsize=9.75)
    for m, handle in zip(METHODS, legend):
        n = sum(t["blocked"] for t in summary[m].values())
        h0 = sum(t["detected"] for t in summary[m].values())
        handle.set_label(f"{METHODS[m][0]}   ({h0}/{n} at IoU threshold 0)")
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.532, .995), ncol=2,
               borderaxespad=.16, handlelength=2.05, columnspacing=2.2)
    final(fig, dest, rows, dict(
        inputs=inputs, counts=summary,
        selection="Positives detected after 3 by 3 mode filtering with the original box blocked by edits.",
        condition="Independent edit probability 1/64. Evaluate original box at its original scale.",
        endpoint="Post-edit rank one and localization IoU at least the threshold.",
        weighting="Individual routes. Pooled ratios divide summed counts.",
    ))


if __name__ == "__main__":
    draw(*sys.argv[1:3])
