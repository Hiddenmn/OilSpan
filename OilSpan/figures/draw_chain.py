"""The four-island construction in Proposition 1."""

from fractions import Fraction as F

from figstyle import DARK, PURPLE, TEAL, Circle, Plate, csv, grid, halo, np


def law(t):
    t = F(t)
    assert 2 <= t <= 4
    v = 16 / t**2
    parameters = (((5 - t), v, (5 - t)), ((5 + t), v, (5 + t)), (5, 12 - 2 * v, 5))
    return [[F(x, 36) for x in row] for row in parameters]


def draw():
    pl = Plate(135)
    pl.tag("a", 1.5, 7.2)
    pl.tag("b", 238.5, 7.2)
    a = pl.axis("a", 3, 22, 222, 88, True)
    a.set(xlim=(0, 222), ylim=(88, 0))
    pl.text(19, 8, "Fit", 8)
    for x, s in [(76, 2), (178, 4)]:
        pl.text(x, 8, rf"$t={s}$", 8.2)
    pl.line(4, 16, 226, 16)
    for j in range(3):
        y = 17 + 30 * j
        a.text(16, y + 0.15, str(j + 1), ha="center", va="center", fontsize=8)
        for x, s in [(73, 2), (175, 4)]:
            p = law(s)[j]
            nodes = x + 24 * (np.arange(4) - 1.5)
            for k, v in enumerate(p):
                u = int(v * 36)
                color = TEAL if k != 1 else PURPLE
                a.plot(
                    [nodes[k] + 5.6, nodes[k + 1] - 5.6],
                    [y, y],
                    lw=0.45 + 0.37 * u,
                    c=color,
                    solid_capstyle="butt",
                )
                a.text(
                    nodes[k] + 12,
                    y - 8.4,
                    str(u),
                    ha="center",
                    va="center",
                    fontsize=7.8,
                    color=color,
                    fontweight="bold",
                )
            for k, u in enumerate(nodes):
                a.add_patch(Circle((u, y), 5.9, fc="#f6f9fb", ec=DARK, lw=0.84, zorder=3))
                a.text(u, y + 0.15, str(k + 1), ha="center", va="center", fontsize=7.5, zorder=4)
    pl.line(4, 113, 226, 113)
    b = pl.axis("b", 280, 22, 183, 88)
    data = csv("chain")
    grid(b)
    x0 = data.loc[data.a == 12, "t"].to_numpy()
    end = 1000 * data.loc[data.a == 12, "scalar_gain"].to_numpy()
    middle = 1000 * data.loc[data.a == 23, "scalar_gain"].to_numpy()
    np.testing.assert_allclose(x0, data.loc[data.a == 23, "t"])
    b.fill_between(
        x0, end, middle, where=(middle > end), interpolate=True, color="#E3DAF0", zorder=1
    )
    b.fill_between(
        x0, end, middle, where=(middle <= end), interpolate=True, color="#BCE5DE", zorder=1
    )
    for k, color, mark in [(23, PURPLE, "s"), (12, TEAL, "o")]:
        y = data[data.a == k]
        b.plot(y.t, 1000 * y.scalar_gain, color=color, lw=1.7, ls="-" if k == 12 else "--")
        for p in (2, 4):
            v = 1000 * y.loc[y.t == p, "scalar_gain"].item()
            b.scatter(p, v, s=24, color=color, marker=mark, edgecolor="white", lw=0.6, zorder=3)
            b.annotate(
                f"{v:.3f}",
                (p, v),
                textcoords="offset points",
                xytext=(
                    5 if p == 2 else -5,
                    -9 if p == 4 and k == 23 else 10 if p == 2 and k == 12 else 7,
                ),
                color=color,
                ha="left" if p == 2 else "right",
                va="center",
                fontsize=7.5,
                path_effects=halo(),
                weight="bold",
            )
    pl.key(282, 8, TEAL, "End pair (1–2 or 3–4)", "o", 5)
    pl.key(379, 8, PURPLE, "Middle pair (2–3)", "s", 5)
    b.set_yticks(
        [2.45, 2.5, 2.55, 2.6, 2.65, 2.70], ["2.45", "2.50", "2.55", "2.60", "2.65", "2.70"]
    )
    b.set_ylim(2.435, 2.735)
    b.set_xlim(1.94, 4.06)
    b.set_xticks([2, 2.5, 3, 3.5, 4], ["2", "2.5", "3", "3.5", "4"])
    b.set_xlabel(r"Mixture parameter $t$", labelpad=1)
    b.set_ylabel("Expected gain (×10⁻³)", fontfamily="DejaVu Sans", labelpad=2, fontsize=7.6)
    pl.save("chain", rows=[["a", "b"]])
