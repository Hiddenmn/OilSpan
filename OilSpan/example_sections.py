"""Create a small artificial five-plane example, with two kinds of connectivity.

Use this input to test installation and inspect file formats only.
"""

from pathlib import Path
import argparse
import numpy as np


def generate(width=96):
    z, y, x = np.mgrid[:33, :width, :width]
    t = 2 * np.pi * z / 32
    a = ((x - 28 - 5 * np.sin(t)) ** 2 + (y - 30 - 3 * np.cos(t)) ** 2) < (7 + 2 * np.sin(t)) ** 2
    b = ((x - 58 + 6 * np.sin(t)) ** 2 + (y - 30 + 4 * np.cos(t)) ** 2) < (5 + 2 * np.cos(t)) ** 2
    c = (x - 44) ** 2 + (y - 62) ** 2 + (z - 12) ** 2 < 13**2
    bridge = (z >= 18) & (z <= 20) & (x > 24) & (x < 63) & (abs(y - 30) <= 4)
    labels = np.zeros(z.shape, dtype=np.uint8)
    labels[a | b | bridge] = 7
    labels[b & (z < 18)] = 6
    labels[c] = 5
    labels[c & (z < 8)] = 3
    labels[a & (z >= 24)] = 4
    return labels[::8].copy()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("example"))
    opt = p.parse_args()
    opt.output.mkdir(exist_ok=True, parents=True)
    a = generate()
    np.save(opt.output / "five_forms.npy", a)
    np.save(opt.output / "oil_mask.npy", a >= 3)
    print("Two encodings of a single artificial field. Run them separately.")
