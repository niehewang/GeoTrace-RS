"""Verify a synthetic local insert and inspect one unsupported edit."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from exact_integer import best
from scan import rank
from trace import trace
from witness import prepare


def locate(maps, product, nominee, classes):
    """Evaluate a prespecified model in aligned categorical predictions."""
    bank = prepare(maps, classes, (1, 3, 5, 7))
    peaks, inner, outer, scales = trace(bank, product)["F"]
    box, _ = best(inner[nominee], outer[nominee])
    return float(rank(peaks)[nominee]), int(scales[nominee]), box.tolist()


if __name__ == "__main__":
    maps = np.zeros((20, 32, 32), dtype=np.uint8)
    maps[3] = 1
    product = np.zeros((32, 32), dtype=np.uint8)
    product[8:24, 6:22] = maps[3, 8:24, 6:22]
    product[15, 15] = 2
    result = locate(maps, product, 3, 3)
    print("Rank fraction, filter size and [top, left, bottom, right]", result)
    assert result == (0.05, 1, [8, 6, 24, 22])
    tie = locate(np.zeros_like(maps), np.zeros_like(product), 3, 3)
    assert tie[0] == 1
