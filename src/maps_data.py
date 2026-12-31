"""Native-resolution, read-only loading of the four GeoTrace-RS ZIP releases.

records() reads the central directory only. read() opens just the matched pair.
Use 'with cached_archives():' around a sequential loop inside each worker to
reuse the ZIP directories. No decoded rasters are cached or resized.
"""
from __future__ import annotations

import os
import re
import warnings
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image


CLASS_NAMES = {
    "LoveDA": ("background", "building", "road", "water", "barren", "forest", "agriculture"),
    "LandCover": ("background", "building", "woodland", "water", "road"),
    "DeepEarthMY": ("background", "building", "road", "water", "barren", "forest", "agriculture"),
    "Mass": ("background", "building"),
}
_ARCHIVES = {
    "LoveDA": ("LoveDA_Train.zip", "LoveDA_Val.zip"),
    "LandCover": ("LandCover.zip",),
    "DeepEarthMY": ("DeepEarthMY.zip",),
    "Mass": ("Mass.zip",),
}
# The layouts deliberately select one native representation (Mass has two).
_LAYOUT = {
    "LoveDA": re.compile(r"(Train|Val)/(Urban|Rural)/(images_png|masks_png)/([^/]+)\.png"),
    "LandCover": re.compile(r"(images|masks)/([^/]+)\.tif"),
    "DeepEarthMY": re.compile(r"DeepEarthMY/(Urban|Rural)/(.+?)/(images|masks)/([^/]+)\.png"),
    "Mass": re.compile(r"png/(train|val|test)(_labels)?/([^/]+)\.png"),
}
_SPLIT_ORDER = {"train": 0, "val": 1, "test": 2, "none": 3}
_MAX_PIXELS = 128_000_000
_STRIPE_PIXELS = 512 * 1024
_ARCHIVE_CONTEXT = ContextVar("map_archive_context", default=None)


def _identify(name, archive, member):
    """Return the sample description and role, independent of ZIP entry order."""
    match = _LAYOUT[name].fullmatch(member)
    if not match:
        if member.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff")):
            if name != "Mass" or not member.startswith("tiff/"):
                raise ValueError(f"{archive}: unexpected raster path {member!r}")
        return None
    if any(part in ("", ".", "..") for part in member.split("/")) or "\\" in member:
        raise ValueError(f"{archive}: invalid member name {member!r}")
    split = "none"
    if name == "LoveDA":
        part, domain, kind, stem = match.groups()
        split = part.lower()
        if archive != f"LoveDA_{part}.zip":
            raise ValueError(f"{archive}: split mismatch in {member}")
        # No city or parent mosaic identifier in the published ZIP index.
        uid = group = f"{name}/{domain}/{stem}"
    elif name == "LandCover":
        kind, stem = match.groups()
        domain = "Poland"
        uid = group = f"{name}/{stem}"
    elif name == "Mass":
        split, suffix, stem = match.groups()
        domain = "Boston"
        uid = group = f"{name}/{stem}"
        kind = "masks" if suffix else "images"
    else:
        domain, region, kind, stem = match.groups()
        # Drop the tile stem. All adjacent tiles and source mosaics within
        # this labelled locality must stay on the same side of a split.
        group = f"{name}/{region}"
        uid = f"{name}/{domain}/{region}/{stem}"
    return {"name": name, "uid": uid, "group": group, "domain": domain,
            "split": split, "archive": archive}, ("image" if kind.startswith("image") else "mask")


def records(name, assets):
    """Return a stable list of plain string dictionaries, ordered by split then uid."""
    by_uid = {}
    for archive in _ARCHIVES[name]:
        found = False
        with ZipFile(Path(assets) / archive, "r") as z:
            for info in z.infolist():
                if info.is_dir():
                    continue
                item = _identify(name, archive, info.filename)
                if item is None:
                    continue
                found = True
                desc, role = item
                pair = by_uid.setdefault(desc["uid"], desc.copy())
                if role in pair or any(pair[k] != v for k, v in desc.items()):
                    raise ValueError(f"{archive}: duplicate or cross-split sample {info.filename}")
                pair[role] = info.filename
        if not found:
            raise ValueError(f"{archive}: no matching raster members")
    for pair in by_uid.values():
        if not {"image", "mask"}.issubset(pair):
            raise ValueError(f"{name}: unpaired image or mask for {pair['uid']}")
    return sorted(by_uid.values(), key=lambda x: (_SPLIT_ORDER[x["split"]], x["uid"]))


@contextmanager
def cached_archives():
    """Reuse read-only ZIP handles for this context, closing them on exit."""
    with ExitStack() as stack:
        token = _ARCHIVE_CONTEXT.set((os.getpid(), stack, {}))
        try:
            yield
        finally:
            _ARCHIVE_CONTEXT.reset(token)


@contextmanager
def _archive(path):
    ctx = _ARCHIVE_CONTEXT.get()
    if ctx is None or ctx[0] != os.getpid():
        with ZipFile(path, "r") as z:
            yield z
    else:
        _, stack, handles = ctx
        if path not in handles:
            handles[path] = stack.enter_context(ZipFile(path, "r"))
        yield handles[path]


def _decode(name, pixels):
    """Decode a bounded stripe. Never quantize, round, or guess unknown labels."""
    if name == "Mass":
        if pixels.ndim == 3:
            same = ((pixels[..., 0] == pixels[..., 1]) & (pixels[..., 0] == pixels[..., 2]))
            if not same.all():
                raise ValueError(f"Mass: unknown RGB label {pixels[~same][0].tolist()}")
            pixels = pixels[..., 0]
        bad = (pixels != 0) & (pixels != 255)
        if bad.any():
            raise ValueError(f"Mass: unknown mask value {pixels[bad][0]}")
        return (pixels == 255).astype(np.uint8)
    if pixels.ndim != 2:
        raise ValueError(f"{name}: expected single-channel class IDs")
    # In DeepEarthMY 14242124 all ten checked PNG masks use one-based IDs.
    # Do not transfer LoveDA's explicit void code to another data source.
    minimum = 1 if name == "DeepEarthMY" else 0
    maximum = 4 if name == "LandCover" else 7
    bad = (pixels < minimum) | (pixels > maximum)
    if bad.any():
        raise ValueError(f"{name}: unknown mask value {pixels[bad][0]}")
    if name in ("LoveDA", "DeepEarthMY"):
        # Code 0 is reachable only on LoveDA.
        return np.array([255, 0, 1, 2, 3, 4, 5, 6], dtype=np.uint8)[pixels]
    return pixels.astype(np.uint8, copy=False)


def _stripes(im, name, is_mask):
    """Avoid full-raster RGB triplicates and full-raster int64 temporaries."""
    width, height = im.size
    if not is_mask and im.mode not in ("RGB", "RGBA"):
        raise ValueError(f"{name}: expected RGB input, received {im.mode}")
    if is_mask and im.mode not in ("1", "L", "P", "RGB", "RGBA", "I", "I;16", "I;16B"):
        raise ValueError(f"{name}: unsupported mask mode {im.mode}")
    im.load()
    step = max(1, _STRIPE_PIXELS // width)
    out = np.empty((height, width) if is_mask else (height, width, 3), np.uint8)
    for y in range(0, height, step):
        end = min(y + step, height)
        with im.crop((0, y, width, end)) as tile:
            if tile.mode == "P" and name == "Mass":
                tile = tile.convert("RGBA")
            elif tile.mode == "1":
                tile = tile.convert("L")
            pixels = np.asarray(tile)
            if pixels.ndim == 3 and pixels.shape[2] == 4:
                if (pixels[..., 3] != 255).any():
                    raise ValueError(f"{name}: nonopaque alpha channel")
                pixels = pixels[..., :3]
            out[y:end] = _decode(name, pixels) if is_mask else pixels
    return out


def _member(z, member, name, is_mask, expected=None):
    with z.open(member, "r") as stream:
        with warnings.catch_warnings():
            # The public orthophotos can exceed Pillow's soft size warning.
            # Keep Pillow's hard limit, plus the explicit tighter bound below.
            if name == "LandCover":
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            # DeepEarthMY 14242124 uses JFIF streams for RGB despite the .png suffix.
            # Never relax the mask decoder to accept lossy labels.
            formats = ("TIFF",) if name == "LandCover" else ("PNG",)
            if name == "DeepEarthMY" and not is_mask:
                formats = ("JPEG", "PNG")
            im = Image.open(stream, formats=formats)
        with im:
            if im.width * im.height > _MAX_PIXELS:
                raise ValueError(f"{member}: exceeds {_MAX_PIXELS} pixels")
            if expected is not None and im.size != expected:
                raise ValueError(f"{member}: size mismatch, {im.size} vs {expected}")
            if name == "LandCover" and im.tag_v2.get(274, 1) != 1:
                raise ValueError(f"{member}: unsupported TIFF orientation")
            try:
                return _stripes(im, name, is_mask)
            except ValueError as exc:
                raise ValueError(f"{member}: {exc}") from exc


def read(record, assets):
    """Return uint8 RGB [H,W,3] and zero-based uint8 labels [H,W], 255 = void."""
    name, archive = record["name"], record["archive"]
    if archive not in _ARCHIVES[name]:
        raise ValueError(f"{name}: invalid archive {archive!r}")
    for role in ("image", "mask"):
        item = _identify(name, archive, record[role])
        if item is None or item[1] != role or any(record.get(k) != v for k, v in item[0].items()):
            raise ValueError(f"record does not match {role} path: {record[role]}")
    with _archive((Path(assets) / archive).absolute()) as z:
        rgb = _member(z, record["image"], name, False)
        label = _member(z, record["mask"], name, True, (rgb.shape[1], rgb.shape[0]))
    return rgb, label
