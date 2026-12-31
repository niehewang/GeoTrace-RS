"""Single-threaded batch form of src.external.scores for 1 to 7 classes.

From the repository root on Linux:
    g++ -O3 -std=c++17 -fPIC -shared src/external_fast.cpp -o src/libexternal_fast.so
    python -B tests/test_external_fast.py -v
    python -B tests/test_external_fast.py --benchmark

The library needs the 'lib' prefix so it does not shadow this Python module.
Do not enable fast-math: the interface intentionally returns NaN on empty or
degenerate evidence. No automatic compilation or fallback is performed.
"""
import ctypes as ct
from operator import index
from pathlib import Path
import sys

import numpy as np


NAMES = ("agreement", "AKH", "SAC-normal", "SAC-source", "FBI3070", "EC",
         "ModelDiff-natural", "CKA", "kappa", "mIoU")
_EXT = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
_PATH = Path(__file__).resolve().with_name("libexternal_fast" + _EXT)


def _load_native(path):
    call = ct.CDLL(str(path)).external_scores_v1
    flags = ("C_CONTIGUOUS", "ALIGNED")
    ptr = np.ctypeslib.ndpointer
    image = ptr(dtype=np.uint8, ndim=2, flags=flags)
    call.argtypes = [ptr(dtype=np.uint8, ndim=3, flags=flags), image, image,
                     ptr(dtype=np.int32, ndim=2, flags=flags), *([ct.c_size_t] * 4),
                     ct.c_int, ptr(dtype=np.float64, ndim=3, flags=flags + ("WRITEABLE",))]
    call.restype = ct.c_int
    return call


_NATIVE = _load_native(_PATH) if _PATH.is_file() else None
HAS_NATIVE = _NATIVE is not None


def scores(F, g, y, windows, nclass):
    """Return one float64 M-by-N array per score in src.external.

    F has shape (M, H, W). Both g and y have shape (H, W). Only pixels with
    y != 255 participate. Labels there must be in [0, nclass). Windows have
    shape (N, 4) with [top, left, bottom, right) coordinates in pixel units.
    Submitting different data to concurrent calls is safe. Do not mutate
    input buffers while a call is in progress.
    """
    F, g, y, windows = map(np.asarray, (F, g, y, windows))
    classes = index(nclass)
    if not 1 <= classes <= 7:
        raise ValueError("nclass must be in [1, 7]")
    if F.ndim != 3 or F.shape[1:] != g.shape or y.shape != g.shape:
        raise ValueError("F must be M x H x W, with g and y both H x W")
    if windows.ndim != 2 or windows.shape[1] != 4:
        raise ValueError("windows must have shape (N, 4)")
    if any(a.dtype.kind not in "iu" for a in (F, g, y, windows)):
        raise TypeError("maps and windows must have integer dtype")
    m, h, w = F.shape
    n = len(windows)
    if max(h, w, h*w) > np.iinfo(np.int32).max:
        raise OverflowError("map dimensions and pixel count must fit in signed int32")
    t, l, b, r = windows.T
    if np.any((t < 0) | (l < 0) | (t > b) | (l > r) | (b > h) | (r > w)):
        raise ValueError("window out of bounds or reversed")
    valid = y != 255
    for name, a in (("y", y), ("g", g), ("F", F)):
        # Common uint8 maps need just a reduction. Ignore out-of-range values
        # on void pixels, but check everything before narrowing integer types.
        if a.size and (a.max() >= classes or (a.dtype.kind == "i" and a.min() < 0)):
            if np.any(valid & ((a < 0) | (a >= classes))):
                raise ValueError(f"{name} has invalid class id on a valid pixel")
    result = np.empty((len(NAMES), m, n), dtype=np.float64)
    if not (m and h and w and n):
        result.fill(np.nan)
    else:
        if _NATIVE is None:
            raise RuntimeError(f"Build {_PATH.name} first. See src/external_fast.py")
        F, g, y = (np.require(a, dtype=np.uint8, requirements=("C", "A")) for a in (F, g, y))
        windows = np.require(windows, dtype=np.int32, requirements=("C", "A"))
        status = _NATIVE(F, g, y, windows, m, h, w, n, classes, result)
        if status == 2:
            raise MemoryError("Unable to allocate integral histograms")
        if status:
            raise RuntimeError(f"external_scores_v1 failed with status {status}")
    return dict(zip(NAMES, result))
