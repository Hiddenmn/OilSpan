"""Changing section spacing on a common set of fields."""

from figstyle import (
    CHIP,
    FORMS,
    INK,
    MUTED,
    Line2D,
    Plate,
    W,
    bar_grid,
    csv,
    field,
    np,
    to_rgb,
)

SPECS = {"Post": "P", "aB": "B1", "aK": "K"}
TICKS = [3, 5, 9]
COLS = ["#8655A2", "#4286CA", "#00847A"]


def draw():
    d = csv("density_blocks")
    example = csv("density_example").set_index("m")
    data = field()["cube"][::4]
    pal = np.array([to_rgb(c) for c in ["#f4f7f9", "#e7edf1", "#f4f7f9"] + CHIP])
    p = Plate(254)
    p.tag("a", 1.5, 7.2)
    for j, (col, label) in enumerate(zip(CHIP, FORMS)):
        p.key([50, 110, 181, 260, 342][j], 6, col, label, w=5.5)
    a = p.axis("a", 39, 27, 339, 36, True)
    a.set(xlim=(0, 339), ylim=(36, 0))
    p.text(21, 18, "z", size=8.3, color=MUTED)
    for n, v in enumerate(data):
        l = n * 37.875
        a.imshow(pal[v], extent=(l, l + 36, 36, 0), aspect="auto", interpolation="nearest")
        p.text(39 + l + 18, 18, str(n * 4), size=7.7)
    p.text(402, 54, "Pair Brier", size=7.75)
    p.text(447, 54, "Matrix error", size=7.75)
    for y in [79.5, 92.5, 105.5]:
        p.line(386, y, 465, y, color="#D9E2E9", lw=0.45, solid_capstyle="butt")
    p.line(386, 62, 465, 62)
    for j, (m, c) in enumerate(zip(TICKS, COLS)):
        y = 73 + j * 13
        p.text(32, y, str(m), align="right", size=8.3, bold=True, color=c)
        p.line(57, y, 360, y, color=c, lw=0.76)
        for xx in np.linspace(57, 360, 9):
            p.line(xx, y - 2.05, xx, y + 2.05, color="#B0BDCF", lw=0.65)
        for t in np.linspace(57, 360, m):
            p.fig.add_artist(
                Line2D(
                    [t / W],
                    [1 - y / p.h],
                    transform=p.fig.transFigure,
                    marker=("s", "D", "o")[j],
                    mfc=c,
                    mec="white",
                    mew=0.52,
                    ls="",
                    ms=5.7,
                )
            )
        for h, k in enumerate(["fixed", "err"]):
            p.text(402 + h * 45, y, f"{example.at[m, k]:.4f}", size=7.6, color=c, bold=True)
    p.text(10, 85, "Planes", size=7.8, rotation=90)
    for j, (name, idx, vscale, top, yt, label) in enumerate(
        [
            ("b", "fixed", 1000.0, 62, [0, 20, 40, 60, 80], r"Pair Brier score  ($\times10^{-3}$)"),
            ("c", "err", 1.0, 0.206, [0, 0.04, 0.08, 0.12, 0.16, 0.20], "Matrix error"),
        ]
    ):
        off = j * 234
        p.tag(name, (1.5, 238.5)[j], 127)
        if not j:
            for x, k, c, mk in zip([136, 216, 296], TICKS, COLS, ("s", "D", "o")):
                p.key(x, 116, c, str(k) + " planes", mk, w=5.0, size=7.65)
        ax = p.axis(name, 34 + off, 130, 197, 108)
        ax.set(
            xlim=(-0.55, 2.55),
            ylim=(0, top),
            xticks=np.arange(3),
            xticklabels=list(SPECS.values()),
            yticks=yt,
            ylabel=label,
        )
        if j:
            ax.set_yticklabels(["0"] + [f"{u:.2f}" for u in yt[1:]])
        for jx, (q, c) in enumerate(zip(TICKS, COLS)):
            for l, plug in enumerate(SPECS):
                r = d[(d.metric == idx) & (d.plug == plug) & (d.m == q)].iloc[0]
                x0 = l + (jx - 1) * 0.285
                val = r["mean"] * vscale
                lo, hi = r.minimum * vscale, r.maximum * vscale
                ax.bar(x0, val, width=0.246, color=c, edgecolor=c, lw=0.75, alpha=0.68, zorder=3)
                ax.plot([x0, x0], [lo, hi], lw=0.79, color=INK, zorder=5)
                ax.plot(
                    [x0, x0], [lo, hi], marker="_", ls="", ms=3.8, mew=0.77, color=INK, zorder=5
                )
                tag = f"{val:.1f}" if idx == "fixed" else f"{val:.3f}"
                ax.annotate(
                    tag,
                    (x0, hi),
                    xytext=(0, 2.1),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    color=INK,
                    fontsize=7.28,
                    weight="bold",
                    zorder=7,
                )
        ax.set_ylim(0, max(top, d.loc[d.metric == idx, "maximum"].max() * vscale * 1.14))
        bar_grid(ax)
    p.save("density", rows=[["b", "c"]])
