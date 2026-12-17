"""Common plotting settings. Coordinates are in points from the upper left of a 166 mm plate."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import zipfile
from functools import lru_cache

import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

__all__ = ["Rectangle", "Circle", "FancyArrowPatch", "to_rgb", "Line2D"]
ROOT = Path(__file__).resolve().parents[1]
F = ROOT / "paper_values" / "figures"
output = None
extra = False
labels = None
hydrogen = None
keys = [
    "sections",
    "flow",
    "chain",
    "turn",
    "gain",
    "composition",
    "sequence",
    "density",
    "question",
    "gas",
    "trace",
    "context",
    "probability",
    "area",
]
ids = [f"{i:02d}" for i in range(1, 11)] + ["S1", "S2", "S3", "S4"]


def csv(key):
    return pd.read_csv(F / (key + ".csv"), float_precision="round_trip")


def volume(stack="NPI-006", z=625, row=192, col=352, width=160):
    """Read only the required slices and check each one against the label catalogue."""
    from verify_benchmark import indexed_labels, read_volume

    with zipfile.ZipFile(labels) as archive:
        files = indexed_labels(archive)[stack]
        cube, origin = read_volume(archive, {i: files[i] for i in range(z, z + 33)})
    x = cube[:, row : row + width, col : col + width].copy()
    assert origin == z and x.shape == (33, width, width)
    return x


@lru_cache(maxsize=1)
def field():
    """The five native sections and four-connected island indices used throughout the example."""
    from graph import extract, label_slices
    from patches import getpatch

    x = volume()
    sampled = x[::8].copy()
    d = extract(sampled, 8)
    assert len(d["a"]) == 81
    d["node"], d["link"] = getpatch(d, sampled)
    d["ids"] = label_slices(sampled)[0]
    d["sampled"] = sampled
    # Restore the non-oil context for the illustration after extracting graph inputs.
    with np.load(F / "field97_background.npz", allow_pickle=False) as src:
        background = src["background"]
    if background.shape != x.shape or np.any(background > 2) or np.any((background > 0) & (x > 0)):
        raise ValueError("Field 97 background and oil mask disagree")
    d["cube"] = np.where(x >= 3, x, background)
    return d


def activations():
    with np.load(F / "flow_activations.npz", allow_pickle=False) as archive:
        a = dict(archive)
    d = field()
    e = np.flatnonzero((d["ij"] == [34, 53]).all(1)).item()
    a.update(
        sampled=d["sampled"],
        ids=d["ids"],
        pos=d["pos"],
        marks=d["form"],
        area=d["a"],
        ij=d["ij"],
        node=d["node"][53],
        link=d["link"][e],
    )
    assert a["hazard"].shape[0] == len(a["ij"])
    np.testing.assert_allclose(a["mass"].T @ a["P"] @ a["mass"], a["U"], atol=1e-11)
    return a


W = 470
INK = "#182332"
DARK = "#2c3e59"
MUTED = "#53677e"
GRID = "#d9e1e7"
OIL = "#009E93"
TEAL = "#007D78"
PURPLE = "#70469B"
RED = "#C43C6C"
MID = "#4A83BD"
BLUE = "#2D498C"
CHIP = ["#D72F79", "#8852A6", "#009E93", "#539EE0", "#25366F"]
FORMS = ["Film", "Corner", "Droplet", "Column", "Cluster"]
HUE = LinearSegmentedColormap.from_list(
    "lagoon", ["#F5F8FA", "#BEE9E0", "#4EB1A5", "#126E8B", "#1B3063"]
)
SHIFT = LinearSegmentedColormap.from_list(
    "delta", ["#a63660", "#ebb7c3", "#fbfaf9", "#a2dacf", "#006c69"]
)
matplotlib.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.edgecolor": MUTED,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.62,
        "legend.frameon": False,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "mathtext.fontset": "dejavusans",
        "axes.unicode_minus": True,
        "hatch.linewidth": 0.4,
        "lines.linewidth": 1.1,
        "legend.fontsize": 7.6,
        "svg.hashsalt": "oilspan",
        "lines.solid_capstyle": "round",
        "image.interpolation": "nearest",
        "savefig.facecolor": "white",
    }
)


class Plate:
    def __init__(self, height, width=W):
        self.w = width
        self.h = height
        self.fig = plt.figure(figsize=(width / 72, height / 72), dpi=300)
        self.axs = {}
        self.tags = {}

    def axis(self, name, x, y, w, h, empty=False):
        assert name not in self.axs
        ax = self.fig.add_axes(
            [x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h], label=name
        )
        if empty:
            ax.set_axis_off()
        self.axs[name] = ax
        return ax

    def text(self, x, y, s, size=8, align="center", va="center", color=INK, bold=False, **kwargs):
        return self.fig.text(
            x / self.w,
            1 - y / self.h,
            s,
            ha=align,
            va=va,
            fontsize=size,
            color=color,
            fontweight="bold" if bold else "normal",
            **kwargs,
        )

    def tag(self, k, x, y):
        # One baseline per row and one left edge per column, independent of the glyph.
        assert k not in self.tags
        self.tags[k] = [x, y]
        self.text(x, y + 2.6, k, 10.4, align="left", va="baseline", bold=True)

    def key(self, x, y, c, s, marker="s", w=6, size=7.65):
        self.fig.add_artist(
            Line2D(
                [x / self.w],
                [1 - y / self.h],
                transform=self.fig.transFigure,
                ls="",
                marker=marker,
                ms=w,
                color=c,
                mec=c,
                mew=0.4,
            )
        )
        self.text(x + w / 2 + 3.2, y, s, align="left", size=size)

    def line(self, x, y, u, v, color=GRID, lw=0.6, **kw):
        self.fig.add_artist(
            Line2D(
                [x / self.w, u / self.w],
                [1 - y / self.h, 1 - v / self.h],
                transform=self.fig.transFigure,
                lw=lw,
                color=color,
                **kw,
            )
        )

    def save(self, name, rows=None, cols=None, labels=None, skip=(), exempt=(), dpi=665):
        self.fig.canvas.draw()
        for key, ax in self.axs.items():
            x0, y0, x1, y1 = (
                ax.get_window_extent().transformed(self.fig.dpi_scale_trans.inverted()).extents * 72
            )
            assert -0.01 <= x0 < x1 <= self.w + 0.01 and -0.01 <= y0 < y1 <= self.h + 0.01, (
                key,
                x0,
                y0,
                x1,
                y1,
            )
        dest = output / ("Figure_" + ids[keys.index(name)] + ".pdf")
        if dest.exists():
            raise FileExistsError(dest)
        self.fig.savefig(
            dest, dpi=dpi, metadata={"Creator": "Matplotlib", "CreationDate": None, "ModDate": None}
        )
        if extra:
            self.fig.savefig(dest.with_suffix(".svg"), dpi=dpi, metadata={"Date": None})
            self.fig.savefig(dest.with_suffix(".png"), dpi=600)
        plt.close(self.fig)
        print("Created", dest.name, flush=True)


def clean(ax):
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(axis="both", length=0)


def grid(ax, axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, lw=0.46, color=GRID)


def halo(col="white", w=1.75):
    return [pe.withStroke(linewidth=w, foreground=col)]


def bar_grid(ax):
    """Draw light y grid lines with clear space around the printed observations."""
    renderer = ax.figure.canvas.get_renderer()
    ax.figure.canvas.draw()
    labels = [
        t.get_window_extent(renderer).padded(0.95 * ax.figure.dpi / 72)
        for t in ax.texts
        if t.get_visible()
    ]
    x0, x1 = ax.get_xlim()
    inv = ax.transData.inverted()
    for value in ax.get_yticks():
        if not ax.get_ylim()[0] < value < ax.get_ylim()[1]:
            continue
        h = ax.transData.transform((x0, value))[1]
        gaps = sorted(
            (inv.transform((b.x0, h))[0], inv.transform((b.x1, h))[0])
            for b in labels
            if b.y0 < h < b.y1
        )
        start = x0
        for left, right in gaps + [(x1, x1)]:
            if left > start:
                ax.plot([start, left], [value, value], zorder=0, color=GRID, lw=0.46)
            start = max(start, right)
