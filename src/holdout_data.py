"""Outcome-blind primary chip lists from verified manifests, plus explicit pixel I/O.

protocol(name, records) returns (train, test). It does not open images.
Use 'with cached():' around a sequential loop over decode(entry, assets).
"""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image

# mirror_data and its dependencies use sibling imports when run as scripts.
if __package__:
    from . import geo_split, my_split
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from . import mirror_data
    finally:
        sys.path.pop(0)
else:
    import geo_split, my_split, mirror_data

md = mirror_data.md
_SIZES = {"Mass": (151, 1233, 90), "LandCover": (41, 800, 120),
          "DeepEarthMY": (4007, 2344, 112), "LoveDA": (4191, 2522, 120)}
_MASS = {"train": 137, "val": 4, "test": 10}
_MY = {"Selangor": 1079, "Perak": 755, "Kedah": 510, "Johor": 319,
       "W.P Kuala Lumpur": 189, "Water": 295, "Terengganu": 212, "Pahang": 191,
       "Penang": 128, "Perlis": 125, "Sarawak": 76, "Kelantan": 64, "Sabah": 64}
_LOVE = {("train", "Rural"): 1366, ("train", "Urban"): 1156,
         ("val", "Rural"): 992, ("val", "Urban"): 677}
_PARENT = ContextVar("holdout_parent", default=None)


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _metadata(name, r):
    _require(isinstance(r, dict) and r.get("name") == name, "wrong dataset")
    _require(r.get("archive") in md._ARCHIVES[name], "unexpected archive")
    if "container" in r:
        _require(name in mirror_data.ARCH and r["container"] == mirror_data.ARCH[name],
                 "unexpected mirror")
    for field in ("image", "mask"):
        _require(isinstance(r.get(field), str), "missing member name")
        item = md._identify(name, r["archive"], r[field])
        _require(item is not None and item[1] == field and
                 all(r.get(k) == v for k, v in item[0].items()), "member/metadata mismatch")
    for field in ("pixel_sha256", "label_sha256"):
        digest = r.get(field)
        _require(isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest),
                 "unverified pixel or label digest")
    shape = r.get("shape")
    _require(isinstance(shape, (list, tuple)) and len(shape) == 2 and
             all(type(v) is int and v > 0 for v in shape), "invalid native dimensions")
    if name == "LandCover":
        geo = r.get("geo")
        _require(isinstance(geo, (list, tuple)) and len(geo) == 2 and
                 all(isinstance(v, (list, tuple)) and len(v) == n
                     for v, n in zip(geo, (3, 6))) and
                 all(type(a) in (float, int) and math.isfinite(a) for v in geo for a in v)
                 and geo[0][0] == geo[0][1] and geo[0][0] in (.25, .5),
                 "invalid GeoTIFF scale or tiepoint")
    else:
        side = 1500 if name == "Mass" else 1024
        _require(tuple(shape) == (side, side), "unexpected native dimensions")


def _roles(name, rows):
    if name == "Mass":
        roles = [r["split"] for r in rows]
        _require(Counter(roles) == _MASS, "Mass requires all 137/4/10 source sheets")
    elif name == "LandCover":
        try:
            roles, _ = geo_split.split(rows)
        except AssertionError as err:
            raise ValueError("LandCover sheet groups or spatial separation invalid") from err
        _require(Counter(roles) == {"train": 25, "val": 6, "test": 10}, "invalid sheet roles")
    elif name == "DeepEarthMY":
        _require(Counter(map(my_split.state, rows)) == _MY, "unexpected state counts")
        _require(len({r["group"] for r in rows}) == 51, "invalid MY locality count")
        roles = list(map(my_split.role, rows))
        _require(Counter(roles) == {"train": 2344, "val": 508, "test": 860, "unassigned": 295},
                 "invalid MY roles")
    else:
        _require(Counter((r["split"], r["domain"]) for r in rows) == _LOVE,
                 "unexpected LoveDA split/domain counts")
        # LoveDA's published Val is reserved solely for this project's test.
        roles = ["train" if r["split"] == "train" else "test" for r in rows]
    return roles


def _role_at(r, index):
    name = r["name"]
    if name == "LandCover":
        if index in geo_split.VALID:
            return "val"
        return "test" if index in geo_split.TEST else "train"
    if name == "DeepEarthMY":
        return my_split.role(r)
    if name == "LoveDA" and r["split"] == "val":
        return "test"
    return r["split"]


@lru_cache(maxsize=64)
def _grid(uid, h, w, n):
    _require((h // 512) * (w // 512) >= n, "sheet has too few disjoint windows")
    return tuple(geo_split.grid(h, w, uid, n))


def _boxes(r, role):
    if r["name"] == "Mass":
        return [(y, x, 500) for y in (0, 500, 1000) for x in (0, 500, 1000)]
    if r["name"] == "LandCover":
        positions = _grid(r["uid"], *r["shape"], 32 if role == "train" else 12)
        return [(y, x, 512) for y, x in positions]
    return [(0, 0, 1024)]


def _entry(r, index, role, top, left, side):
    name, uid = r["name"], r["uid"]
    return {"name": name, "role": role, "uid": uid, "group": r["group"],
            "grouper": my_split.state(r) if name == "DeepEarthMY" else uid,
            "domain": r["domain"], "parent_index": index, "top": top, "left": left,
            "side": side, "chip": f"{uid}|{top}|{left}|{side}", "record": r}


def protocol(name, records):
    """Build two deterministic lists from a complete, already verified records array.

    Parent order is the native manifest's (split, uid) order. Subsampling
    depends only on immutable identifiers and the declared geographic roles.
    """
    if not __debug__:
        raise RuntimeError("the upstream geographic and mirror checks require assertions")
    _require(name in _SIZES, "unknown dataset")
    size, ntrain, ntest = _SIZES[name]
    _require(isinstance(records, (list, tuple)) and len(records) == size,
             f"{name} requires exactly {size} verified records")
    for r in records:
        _metadata(name, r)
    _require(len({r["uid"] for r in records}) == size, "duplicate parent UID")
    _require(len({r.get("container") for r in records}) == 1, "mixed archive sources")
    rows = sorted(records, key=lambda r: (md._SPLIT_ORDER[r["split"]], r["uid"]))
    roles = _roles(name, rows)
    seen = {}
    for i, (r, role) in enumerate(zip(rows, roles)):
        _require(role == _role_at(r, i), "role mismatch")
        prev = seen.setdefault(r["pixel_sha256"], role)
        _require(prev == role, "identical RGB across source roles")
    if name in ("LandCover", "DeepEarthMY"):
        _require(len(seen) == size, "duplicate RGB in frozen geographic index")

    train_ids = [i for i, role in enumerate(roles) if role == "train"]
    test_ids = [i for i, role in enumerate(roles) if role == "test"]
    if name in ("DeepEarthMY", "LoveDA"):
        if name == "DeepEarthMY":
            blocks, quota, key = my_split.TEST, 16, my_split.state
        else:
            blocks, quota, key = ("Rural", "Urban"), 60, lambda r: r["domain"]
        selected = []
        for block in blocks:
            pool = [i for i in test_ids if key(rows[i]) == block]
            _require(len(pool) >= quota, "insufficient held-out block")
            pool.sort(key=lambda i: (my_split.sortkey(rows[i]), rows[i]["uid"]))
            selected.extend(pool[:quota])
        test_ids = selected

    def entries(ids, role):
        return [_entry(rows[i], i, role, *box) for i in ids for box in _boxes(rows[i], role)]

    train, test = entries(train_ids, "train"), entries(test_ids, "test")
    _require((len(train), len(test)) == (ntrain, ntest), "incorrect chip count")
    _require(len({e["chip"] for e in train + test}) == ntrain + ntest, "duplicate chip")
    for field in ("group", "grouper", "uid"):
        _require({e[field] for e in train}.isdisjoint(e[field] for e in test),
                 f"{field} crosses train/test")
    return train, test


@contextmanager
def cached():
    """Within a sequential worker, retain at most one decoded multi-chip parent."""
    with md.cached_archives():
        token = _PARENT.set({})
        try:
            yield
        finally:
            _PARENT.reset(token)


def _load_parent(r, assets):
    cache = _PARENT.get()
    key = (os.getpid(), Path(assets).absolute(), r["archive"], r.get("container"),
           r["image"], r["mask"], tuple(r["shape"]), r["pixel_sha256"], r["label_sha256"])
    if cache is not None:
        if key in cache:
            return cache[key]
        cache.clear()  # release the preceding full-size sheet before reading its successor
    x, y = mirror_data.read(r, assets)
    _require(x.shape == (*r["shape"], 3) and y.shape == tuple(r["shape"])
             and x.dtype == y.dtype == np.uint8, "decoded shape or dtype mismatch")
    for a, field in ((x, "pixel_sha256"), (y, "label_sha256")):
        _require(hashlib.sha256(a).hexdigest() == r[field], f"{r['uid']} {field} mismatch")
    if cache is not None and r["name"] in ("Mass", "LandCover"):
        cache[key] = (x, y)
    return x, y


def _resized(a, side, method):
    with Image.fromarray(a) as im, im.resize((side, side), method) as out:
        return np.array(out, dtype=np.uint8, copy=True)


def decode(entry, assets):
    """Return independent uint8 (512,512,3) RGB and (128,128) label arrays."""
    if not __debug__:
        raise RuntimeError("the upstream mirror checks require assertions")
    name, role, index = entry["name"], entry["role"], entry["parent_index"]
    _require(name in _SIZES and role in ("train", "test"), "invalid dataset or role")
    _require(type(index) is int and 0 <= index < _SIZES[name][0], "invalid parent index")
    r = entry["record"]
    _metadata(name, r)
    _require(_role_at(r, index) == role, "split or geographic role mismatch")
    t, l, s = entry["top"], entry["left"], entry["side"]
    _require(all(type(v) is int for v in (t, l, s)) and (t, l, s) in _boxes(r, role),
             "invalid chip coordinates")
    desc = _entry(r, index, role, t, l, s)
    _require(all(entry.get(k) == v for k, v in desc.items() if k != "record"),
             "entry does not match its parent")
    x, y = _load_parent(r, assets)
    if name == "Mass":
        rgb = _resized(x[t:t+s, l:l+s], 512, Image.Resampling.BILINEAR)
        label = _resized(y[t:t+s, l:l+s], 128, Image.Resampling.NEAREST)
    elif name == "LandCover":
        rgb = x[t:t+s, l:l+s].copy()
        label = y[t+2:t+s:4, l+2:l+s:4].copy()
    else:
        rgb = _resized(x, 512, Image.Resampling.BOX)
        label = y[4::8, 4::8].copy()
    _require(rgb.shape == (512, 512, 3) and label.shape == (128, 128), "invalid chip shape")
    return rgb, label
