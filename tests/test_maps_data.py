"""Unit tests use only artificial arrays and tiny in-memory images in temporary ZIPs."""
from io import BytesIO
import tempfile
from pathlib import Path
from unittest import TestCase, mock
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image

from src import maps_data as d


def encoded(array, fmt="PNG", **params):
    buf = BytesIO()
    im = array if isinstance(array, Image.Image) else Image.fromarray(array)
    im.save(buf, fmt, **params)
    return buf.getvalue()


RGB = np.arange(4 * 8 * 3, dtype=np.uint8).reshape(4, 8, 3)
GRAY = np.arange(32, dtype=np.uint8).reshape(4, 8)
PNG = encoded(RGB)


class TestMapsData(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def put(self, filename, members):
        with ZipFile(self.folder / filename, "w", ZIP_DEFLATED) as z:
            for member, value in members:
                z.writestr(member, value)

    def get(self, name):
        return d.records(name, self.folder)

    def verify(self, record, expected):
        rgb, labels = d.read(record, self.folder)
        np.testing.assert_array_equal(rgb, RGB)
        np.testing.assert_array_equal(labels, expected)
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertEqual(labels.dtype, np.uint8)
        self.assertTrue(rgb.flags.c_contiguous and labels.flags.c_contiguous)
        self.assertTrue(rgb.flags.writeable and labels.flags.writeable)

    def love(self, domain="Urban", raw=None):
        if raw is None:
            raw = GRAY % 8
        for part, uid in (("Train", "7"), ("Val", "42")):
            prefix = f"{part}/{domain}"
            self.put(f"LoveDA_{part}.zip", [
                (f"{prefix}/masks_png/{uid}.png", encoded(raw)),
                (f"{prefix}/images_png/{uid}.png", PNG),
            ])

    def mass(self, raw):
        self.put("Mass.zip", [
            ("png/train/123_15.png", PNG),
            ("png/train_labels/123_15.png", encoded(raw)),
            ("tiff/train/123_15.tiff", b"do not decode"),
            ("tiff/train_labels/123_15.tif", b"do not decode"),
            ("label_class_dict.csv", b"do not decode"),
        ])
        return self.get("Mass")[0]

    def test_love_domains_classes_and_void(self):
        self.love("Rural")
        rows = self.get("LoveDA")
        self.assertEqual([r["split"] for r in rows], ["train", "val"])
        self.assertEqual([r["domain"] for r in rows], ["Rural", "Rural"])
        for row in rows:
            self.verify(row, np.tile([255, 0, 1, 2, 3, 4, 5, 6], (4, 1)))
        self.assertEqual(d.CLASS_NAMES["LoveDA"][0], "background")
        self.assertEqual(d.CLASS_NAMES["LoveDA"][6], "agriculture")

    def test_love_unknown_is_not_void(self):
        self.love(raw=np.full_like(GRAY, 255))
        with self.assertRaisesRegex(ValueError, "unknown mask value 255"):
            d.read(self.get("LoveDA")[0], self.folder)

    def test_landcover_native_tiff_in_stripes(self):
        members = []
        for stem in ("tile_z", "tile_a"):
            members.extend([
                (f"masks/{stem}.tif", encoded(GRAY % 5, "TIFF", compression="tiff_lzw")),
                (f"images/{stem}.tif", encoded(RGB, "TIFF", compression="tiff_lzw")),
            ])
        members += [("split.py", b"unused"), ("test.txt", b"tile_a_0_1")]
        self.put("LandCover.zip", members)
        rows = self.get("LandCover")
        self.assertEqual([r["uid"] for r in rows], ["LandCover/tile_a", "LandCover/tile_z"])
        self.assertEqual(len({r["group"] for r in rows}), 2)
        self.assertEqual({r["split"] for r in rows}, {"none"})
        self.put("LandCover.zip", reversed(members))
        self.assertEqual(rows, self.get("LandCover"))
        with mock.patch.object(d, "_STRIPE_PIXELS", 8):
            self.verify(rows[0], GRAY % 5)
        self.assertEqual(d.CLASS_NAMES["LandCover"], ("background", "building", "woodland", "water", "road"))

    def test_landcover_invalid_high_bit_depth_label_is_not_wrapped(self):
        self.put("LandCover.zip", [
            ("masks/a.tif", encoded(np.full(GRAY.shape, 256, np.uint16), "TIFF")),
            ("images/a.tif", encoded(RGB, "TIFF")),
        ])
        with self.assertRaisesRegex(ValueError, "256"):
            d.read(self.get("LandCover")[0], self.folder)

    def test_mass_rgb_gray_and_binary(self):
        foreground = GRAY % 2
        gray = foreground * 255
        for raw in (gray, np.repeat(gray[..., None], 3, axis=2), Image.fromarray(gray).convert("1")):
            row = self.mass(raw)
            self.assertEqual(len(self.get("Mass")), 1)
            self.assertEqual(row["group"], row["uid"])
            self.assertEqual(row["split"], "train")
            self.verify(row, foreground)

    def test_mass_invalid_colors_rejected(self):
        for value in ([255, 0, 255], [128, 128, 128]):
            mask = np.zeros_like(RGB)
            mask[-1, -1] = value
            with self.assertRaisesRegex(ValueError, "unknown"):
                d.read(self.mass(mask), self.folder)

    def test_deep_locality_and_pairing(self):
        members = []
        for area, stem in (("Johor/Johor Bahru/Tiram", "Tanjung_Langsat2_1-1"),
                           ("Johor/Johor Bahru/Tiram", "Tanjung_Langsat2_1-2"),
                           ("Water", "Tanjung_Langsat2_1-2")):
            for role in ("images", "masks"):
                members.append((f"DeepEarthMY/Rural/{area}/{role}/{stem}.png", PNG))
        self.put("DeepEarthMY.zip", members)
        rows = self.get("DeepEarthMY")
        self.assertEqual(len(rows), 3)
        self.assertEqual(len({r["group"] for r in rows}), 2)
        self.assertEqual({r["domain"] for r in rows}, {"Rural"})
        self.assertEqual({r["split"] for r in rows}, {"none"})
        self.assertEqual(len({r["uid"] for r in rows}), 3)

    def test_deep_index_labels_and_unsupported_codes(self):
        root = "DeepEarthMY/Urban/Some State/Fake District/Town"
        raw = 1 + (GRAY % 7)
        for mask in (raw, GRAY % 8, raw + 1, RGB):
            self.put("DeepEarthMY.zip", [
                (root + "/images/Town_2-5.png", PNG),
                (root + "/masks/Town_2-5.png", encoded(mask)),
            ])
            row = self.get("DeepEarthMY")[0]
            if mask is raw:
                self.verify(row, GRAY % 7)
            else:
                with self.assertRaisesRegex(ValueError, "unknown|single-channel"):
                    d.read(row, self.folder)

    def test_reject_ambiguous_and_missing_members(self):
        for members, problem in (
            ([("png/train/only.png", PNG)], "unpaired"),
            ([("png/test_labels/b.png", PNG)], "unpaired"),
            ([("png/train/a.png", PNG), ("png/test_labels/a.png", PNG)], "cross-split"),
            ([("png/extra/x.png", PNG)], "unexpected"),
            ([("metadata.csv", b"")], "no matching"),
        ):
            self.put("Mass.zip", members)
            with self.assertRaisesRegex(ValueError, problem):
                self.get("Mass")

    def test_unknown_or_legacy_data_rejected(self):
        self.put("LoveDA_Train.zip", [("Val/Urban/images_png/1.png", PNG)])
        with self.assertRaisesRegex(ValueError, "split mismatch"):
            self.get("LoveDA")
        self.put("DeepEarthMY.zip", [("DeepEarthMY/Rural/Old/images/old.jpg", b"")])
        with self.assertRaisesRegex(ValueError, "unexpected raster"):
            self.get("DeepEarthMY")

    def test_member_selection_and_cache_lifetime(self):
        row = self.mass(np.zeros_like(GRAY))
        opened = []
        original = ZipFile.open

        def trace(z, member, mode="r", *args, **kwargs):
            opened.append((z, member, mode))
            return original(z, member, mode, *args, **kwargs)

        with mock.patch.object(ZipFile, "open", trace):
            with d.cached_archives():
                self.get("Mass")
                self.assertEqual(opened, [])
                for _ in range(2):
                    self.verify(row, np.zeros_like(GRAY))
        self.assertEqual([(n, m) for _, n, m in opened], [(row["image"], "r"), (row["mask"], "r")] * 2)
        self.assertEqual(len({z for z, _, _ in opened}), 1)
        self.assertIsNone(opened[0][0].fp)

    def test_shape_alpha_and_size_checks(self):
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            d.read(self.mass(np.zeros((8, 4), np.uint8)), self.folder)
        with self.assertRaisesRegex(ValueError, "alpha"):
            d.read(self.mass(np.zeros((4, 8, 4), np.uint8)), self.folder)
        row = self.mass(np.zeros_like(GRAY))
        with mock.patch.object(d, "_MAX_PIXELS", 15):
            with self.assertRaisesRegex(ValueError, "exceeds"):
                d.read(row, self.folder)

    def test_tampered_pair_rejected_before_read(self):
        row = self.mass(np.zeros_like(GRAY))
        for update in ({"archive": "../Mass.zip"}, {"mask": "png/train_labels/wrong.png"},
                       {"image": row["mask"]}, {"group": "wrong"}):
            with self.assertRaises(ValueError):
                d.read({**row, **update}, self.folder)
