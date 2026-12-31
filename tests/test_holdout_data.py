"""No real assets. Exercise metadata plans, memory-only arrays and temporary toy ZIPs."""
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from src import holdout_data as hd


def digest(s):
    return hashlib.sha256(s.encode("utf8") if isinstance(s, str) else s).hexdigest()


def fake(name, archive, image, mask, side):
    r = hd.md._identify(name, archive, image)[0]
    return dict(r, image=image, mask=mask, shape=[side, side],
                pixel_sha256=digest(image), label_sha256=digest("common mask"))


def mass():
    return [fake("Mass", "Mass.zip", f"png/{p}/{p}{j:03d}.png",
                 f"png/{p}_labels/{p}{j:03d}.png", 1500)
            for p, count in [("train", 137), ("val", 4), ("test", 10)] for j in range(count)]


def land():
    rows = []
    for i in range(41):
        r = fake("LandCover", "LandCover.zip", f"images/t{i:02d}.tif", f"masks/t{i:02d}.tif", 3072)
        dx = (.25, .5)[i % 2]
        r["geo"] = [[dx, dx, 0], [0, 0, 0, i*5000, 10000, 0]]
        if i in hd.geo_split.TEST:
            r["shape"] = [1536, 2048]
        rows.append(r)
    return rows


def love():
    rows = []
    for split, dom, n in [("Train", "Rural", 1366), ("Train", "Urban", 1156),
                          ("Val", "Rural", 992), ("Val", "Urban", 677)]:
        for k in range(n):
            pre, uid = f"{split}/{dom}", f"{split}{k:05d}.png"
            rows.append(fake("LoveDA", f"LoveDA_{split}.zip", f"{pre}/images_png/{uid}",
                             f"{pre}/masks_png/{uid}", 1024))
    return rows


def my():
    rows = []
    for i, (state, n) in enumerate(hd._MY.items()):
        for k in range(n):
            sub = "" if state == "Water" else f"/Area{k % (5 if i < 2 else 4)}"
            domain = ("Rural", "Urban")[k % 2]
            pre = f"DeepEarthMY/{domain}/{state}{sub}"
            rows.append(fake("DeepEarthMY", "DeepEarthMY.zip", f"{pre}/images/{k}.png",
                             f"{pre}/masks/{k}.png", 1024))
    return sorted(rows, key=lambda r: r["uid"])


def fields(r):
    h, w = r["shape"]
    row = np.arange(h, dtype=np.uint16)[:, None]
    col = np.arange(w, dtype=np.uint16)[None, :]
    x = np.empty((h, w, 3), dtype=np.uint8)
    x[..., 0], x[..., 1], x[..., 2] = row % 256, col % 256, (row + 3*col) % 256
    y = ((row + col) % len(hd.md.CLASS_NAMES[r["name"]])).astype(np.uint8)
    if r["name"] == "LoveDA":
        y[4, 4] = 255
    r["pixel_sha256"], r["label_sha256"] = digest(x), digest(y)
    return x, y


def png(arr):
    buf = BytesIO()
    with Image.fromarray(arr) as im:
        im.save(buf, format="PNG")
    return buf.getvalue()


class TestPlan(unittest.TestCase):
    def plan(self, name, rows, counts):
        with patch.object(hd.mirror_data, "read", side_effect=AssertionError("pixel access")):
            train, test = hd.protocol(name, list(reversed(rows)))
            self.assertEqual((len(train), len(test)), counts)
            self.assertTrue(all(q["role"] == "train" for q in train))
            self.assertTrue(all(q["role"] == "test" for q in test))
            self.assertTrue({e["grouper"] for e in train}.isdisjoint(e["grouper"] for e in test))
            self.assertEqual(len({e["chip"] for e in train + test}), sum(counts))
            self.assertEqual(json.loads(json.dumps(test[0])), test[0])
            # No dependence on label statistics, labels or incoming index order.
            changed = [dict(r, label_sha256=digest("different"), counts=[999]) for r in rows]
            second = hd.protocol(name, changed)
            for ref, actual in zip((train, test), second):
                self.assertEqual([e["chip"] for e in ref], [e["chip"] for e in actual])
        return train, test

    def test_mass_official_and_row_major(self):
        rows = mass()
        train, test = self.plan("Mass", rows, (1233, 90))
        for chips, n in [(train, 137), (test, 10)]:
            self.assertEqual(sorted(Counter(e["grouper"] for e in chips).values()), [9]*n)
            self.assertEqual([(e["top"], e["left"]) for e in chips[:9]],
                             [(i*500, j*500) for i in range(3) for j in range(3)])
            self.assertTrue(all(e["record"]["split"] == e["role"] for e in chips))
        with self.assertRaisesRegex(ValueError, "151"):
            hd.protocol("Mass", rows[:141])

    def test_landcover_core_order_and_roles(self):
        rows = land()
        train, test = self.plan("LandCover", rows, (800, 120))
        roles, _ = hd.geo_split.split(rows)
        for entries, role, quota in [(train, "train", 32), (test, "test", 12)]:
            want = [(r["uid"], y, x) for r, rr in zip(rows, roles) if rr == role
                    for y, x in hd.geo_split.grid(*r["shape"], r["uid"], quota)]
            self.assertEqual([(e["uid"], e["top"], e["left"]) for e in entries], want)
        rows[4]["geo"] = rows[0]["geo"]
        with self.assertRaisesRegex(ValueError, "spatial"):
            hd.protocol("LandCover", rows)

    def test_my_state_groups_and_holdout_order(self):
        rows = my()
        train, test = self.plan("DeepEarthMY", rows, (2344, 112))
        self.assertEqual([e["uid"] for e in train],
                         [r["uid"] for r in rows if hd.my_split.role(r) == "train"])
        self.assertEqual(Counter(e["grouper"] for e in test), {s: 16 for s in hd.my_split.TEST})
        expected = []
        for state in hd.my_split.TEST:
            ids = [r["uid"] for r in rows if hd.my_split.state(r) == state]
            expected += sorted(ids, key=lambda u: (digest("GeoTrace-RS-region|"+u), u))[:16]
        self.assertEqual([e["uid"] for e in test], expected)
        mirror = [dict(r, container="MYMirror.zip") for r in rows]
        self.assertEqual([e["chip"] for e in hd.protocol("DeepEarthMY", mirror)[1]],
                         [e["chip"] for e in test])
        with self.assertRaisesRegex(ValueError, "mixed"):
            hd.protocol("DeepEarthMY", mirror[:2]+rows[2:])

    def test_loveda_validation_is_evaluation_only(self):
        rows = love()
        train, test = self.plan("LoveDA", rows, (2522, 120))
        self.assertTrue(all(e["record"]["split"] == "train" for e in train))
        self.assertTrue(all(e["record"]["split"] == "val" for e in test))
        self.assertEqual([e["domain"] for e in test], ["Rural"]*60+["Urban"]*60)
        expected = []
        for domain in ("Rural", "Urban"):
            ids = [r["uid"] for r in rows if r["domain"] == domain and r["split"] == "val"]
            expected += sorted(ids, key=lambda u: (digest("GeoTrace-RS-region|"+u), u))[:60]
        self.assertEqual([e["uid"] for e in test], expected)
        mirror = [dict(r, container="LoveMirror.zip") for r in rows]
        self.assertEqual([e["chip"] for e in hd.protocol("LoveDA", mirror)[1]],
                         [e["chip"] for e in test])

    def test_reject_bad_identity_shape_counts_and_leak(self):
        rows = mass()
        for replacement in [dict(rows[0], split="test"), dict(rows[0], shape=[1499, 1500]),
                            dict(rows[0], group="other"), dict(rows[0], mask=rows[1]["mask"]),
                            dict(rows[0], label_sha256=""), dict(rows[0], container="Mass.zip"),
                            dict(rows[0], pixel_sha256=rows[-1]["pixel_sha256"]), rows[1],
                            fake("Mass", "Mass.zip", "png/val/extra.png",
                                 "png/val_labels/extra.png", 1500)]:
            with self.assertRaises(ValueError):
                hd.protocol("Mass", [replacement]+rows[1:])
        with self.assertRaises(ValueError):
            hd.protocol("Unknown", [])
        small = land()
        small[2]["shape"] = [1024, 1024]
        with self.assertRaisesRegex(ValueError, "few disjoint"):
            hd.protocol("LandCover", small)


class TestDecode(unittest.TestCase):
    def check(self, a, b):
        self.assertEqual((a.shape, b.shape), ((512, 512, 3), (128, 128)))
        for v in (a, b):
            self.assertEqual(v.dtype, np.uint8)
            self.assertTrue(v.flags.writeable and v.flags.c_contiguous and v.flags.owndata)

    def test_mass_crop_cache_and_no_aliasing(self):
        entries, _ = hd.protocol("Mass", mass())
        e = entries[5]
        x, y = fields(e["record"])
        with patch.object(hd.mirror_data, "read", return_value=(x, y)) as read:
            with hd.cached():
                a, b = hd.decode(e, ".")
                self.check(a, b)
                ref = (1000, 500, 1500, 1000)
                np.testing.assert_array_equal(a, np.asarray(Image.fromarray(x).crop(ref).resize(
                    (512, 512), Image.Resampling.BILINEAR)))
                np.testing.assert_array_equal(b, np.asarray(Image.fromarray(y).crop(ref).resize(
                    (128, 128), Image.Resampling.NEAREST)))
                hd.decode(entries[0], ".")
                self.assertEqual(read.call_count, 1)
            hd.decode(e, ".")
            self.assertEqual(read.call_count, 2)

    def test_native_crop_hash_and_coordinate_checks(self):
        _, entries = hd.protocol("LandCover", land())
        e = entries[0]
        t, l = e["top"], e["left"]
        x, y = fields(e["record"])
        with patch.object(hd.mirror_data, "read", return_value=(x, y)) as read, hd.cached():
            a, b = hd.decode(e, ".")
            self.check(a, b)
            np.testing.assert_array_equal(a, x[t:t+512, l:l+512])
            np.testing.assert_array_equal(b, y[t+2:t+512:4, l+2:l+512:4])
            a.fill(0)
            b.fill(255)
            c, d = hd.decode(e, ".")
            self.assertTrue(c.any() and (d != 255).all())
            for bad in [dict(e, top=-1), dict(e, role="train"), dict(e, grouper="other"),
                        dict(e, parent_index=0), dict(e, side=500), dict(e, chip="replacement")]:
                with self.assertRaises(ValueError):
                    hd.decode(bad, ".")
            self.assertEqual(read.call_count, 1)
            for key in ("pixel_sha256", "label_sha256"):
                changed = dict(e, record=dict(e["record"], **{key: "0"*64}))
                with self.assertRaisesRegex(ValueError, key):
                    hd.decode(changed, ".")

    def test_toy_zip_official_and_mirror_for_both_sources(self):
        for name, rows in [("LoveDA", love()), ("DeepEarthMY", my())]:
            train, _ = hd.protocol(name, rows)
            e = train[0]
            r = e["record"]
            x, y = fields(r)
            raw = np.where(y == 255, 0, y.astype(np.int16)+1).astype(np.uint8)
            with TemporaryDirectory() as tmp:
                for zipped in (False, True):
                    origin = r["archive"]
                    if zipped:
                        r["container"] = hd.mirror_data.ARCH[name]
                        origin = r["container"]
                    with ZipFile(Path(tmp)/origin, "w") as z:
                        for key, image in [("image", x), ("mask", raw)]:
                            m = hd.mirror_data.physical(name, r[key]) if zipped else r[key]
                            z.writestr(m, png(image))
                    a, b = hd.decode(e, tmp)
                    self.check(a, b)
                    with Image.fromarray(x) as image:
                        expected = np.asarray(image.resize((512, 512), Image.Resampling.BOX))
                    np.testing.assert_array_equal(a, expected)
                    np.testing.assert_array_equal(b, y[4::8, 4::8])
                    if name == "LoveDA":
                        self.assertEqual(b[0, 0], 255)


if __name__ == "__main__":
    unittest.main()
