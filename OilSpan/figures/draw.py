"""Draw selected figures without fitting models or re-running the performance comparisons."""

import argparse
import importlib
import sys
from pathlib import Path

from threadpoolctl import threadpool_limits

import figstyle as draw

sys.path.insert(1, str(draw.ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path, help="New directory for PDFs")
    p.add_argument(
        "--only",
        nargs="+",
        choices=draw.ids,
        default=draw.ids,
        help="Figure IDs (01 to 10, S1 to S4)",
    )
    p.add_argument("--labels", type=Path, help="OilSpan_labels_v1.0.0.zip")
    p.add_argument("--hydrogen", type=Path, help="Output directory from clashach_example.py")
    p.add_argument(
        "--extra", action="store_true", help="Also export editable SVGs and 600 dpi PNG previews"
    )
    a = p.parse_args()
    draw.extra = a.extra
    if len(set(a.only)) != len(a.only):
        p.error("Each figure should only be requested once.")
    if set(a.only) - {"03", "05", "06", "10", "S3"} and not (a.labels and a.labels.is_file()):
        p.error("These figures require the label archive. See figures/README.md.")
    if "10" in a.only and not (
        a.hydrogen and all((a.hydrogen / f"case_{k}.npz").is_file() for k in [7, 10])
    ):
        p.error("Figure 10 requires both sections from clashach_example.py.")
    draw.output = a.output
    draw.labels = a.labels
    draw.hydrogen = a.hydrogen
    draw.output.mkdir(exist_ok=False, parents=True)
    with threadpool_limits(1):
        for idx in a.only:
            mod = importlib.import_module("draw_" + draw.keys[draw.ids.index(idx)])
            mod.draw()
            if not (draw.output / f"Figure_{idx}.pdf").is_file():
                raise RuntimeError(f"Failed to create Figure_{idx}.pdf")


if __name__ == "__main__":
    main()
