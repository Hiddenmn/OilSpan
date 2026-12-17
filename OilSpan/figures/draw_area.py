"""Equal area used for tracing oil or adding intermediate planes."""

from figstyle import (
    BLUE,
    INK,
    MUTED,
    PURPLE,
    TEAL,
    F,
    Line2D,
    Plate,
    Rectangle,
    W,
    csv,
    field,
    grid,
    halo,
    np,
    to_rgb,
)


def draw():
    with np.load(F / "area_exposed.npz", allow_pickle=False) as f:
        mask = f["visible"]
    x = field()["cube"][16:25] >= 3
    ex = {
        "sequential": np.where(mask, x, -1),
        "midpoint": np.where(np.arange(16, 25)[:, None, None] % 4 == 0, x, -1),
    }
    f = csv("area_means")
    r = csv("area_rocks")
    p = Plate(289)
    p.tag("a", 1.5, 7.2)
    cols = ["#e7ecf2", "#75cec0", "#114c5a"]
    for j, (c, lab) in enumerate(zip(cols, ["Unseen", "No oil", "Oil"])):
        p.key(154 + 68 * j, 6, c, lab)
    p.text(48, 19, "z", align="right", size=8, color=MUTED)
    for i in range(9):
        p.text(77 + 43.5 * i, 19, str(16 + i), bold=i % 4 == 0)
    for j, (k, txt) in enumerate(zip(["midpoint", "sequential"], ["Midpoints", "Traces"])):
        y = 27 + j * 43.5
        p.text(48, y + 20.5, txt, align="right", size=8)
        a = p.axis(k, 56.5, y, 389, 41, True)
        a.set(xlim=(0, 389), ylim=(41, 0))
        for i, v in enumerate(ex[k]):
            a.imshow(
                np.array([to_rgb(c) for c in cols])[1 + v],
                extent=(i * 43.5, i * 43.5 + 41, 41, 0),
                aspect="auto",
            )
            if 0 < i < 8 and v.max() >= 0:
                a.add_patch(
                    Rectangle(
                        (i * 43.5, 0), 41, 41, fill=False, lw=0.65, ec=BLUE if j == 0 else TEAL
                    )
                )
    p.tag("b", 1.5, 126)
    p.tag("c", 238.5, 126)
    p.key(44, 126, TEAL, "Centre", "o")
    p.key(96, 126, PURPLE, "Outer", "o")
    p.key(151, 126, INK, "Midpoints", "D", w=5)
    p.fig.add_artist(
        Line2D(
            [151 / W],
            [1 - 126 / p.h],
            transform=p.fig.transFigure,
            marker="D",
            mfc="white",
            mec=INK,
            ls="",
            mew=0.75,
            ms=5,
        )
    )
    p.key(291, 126, TEAL, "Traces", "s", 5.3)
    p.key(356, 126, BLUE, "Midpoints", "s", 5.3)
    a = p.axis("b", 34, 141, 195, 118)
    b = p.axis("c", 295, 141, 170, 118)
    a.set(
        xlim=(-0.09, 4.12),
        ylim=(0, 24),
        xticks=np.arange(5),
        yticks=np.arange(0, 25, 5),
        xlabel="Additional area (sections)",
        ylabel=r"Pair Brier score ($\times10^{-3}$)",
    )
    grid(a)
    for j, (k, color) in enumerate(zip(["centre", "rim"], [TEAL, PURPLE])):
        d = f[(f.panel == k) & (f.rule == "repeat")].sort_values("allowance")
        x = np.r_[0, d.actual]
        y = np.r_[d.prior.iloc[0], d.after] * 1000
        a.fill_between(x, 0, y, color=color, alpha=0.08, lw=0, zorder=0)
        a.plot(x, y, marker="o", mec="white", mew=0.6, color=color, lw=1.28, ms=5.25, zorder=4)
        v = d.nine.iloc[0] * 1000
        a.plot(4, v, marker="D", mec=color, mfc="white", mew=0.98, color=color, ms=4.8, zorder=5)
        for tx, ty, val, c in [
            (0.48, y[0], y[0], color),
            (x[-1] - 0.49, y[-1] - (0.91 if j else 1.07), y[-1], color),
            (3.98, v + (1.74 if j else 2.1), v, INK),
        ]:
            if j == 0 and c == INK:
                tx = 4.0
                ty = 3.47
            if j == 1 and c == color and val == y[-1]:
                tx = 2.88
                ty = 1.28
            if c == INK:
                c = color
            a.text(
                tx,
                ty,
                f"{val:.2f}",
                fontsize=7.5,
                ha="center",
                va="center",
                color=c,
                weight="bold",
                path_effects=halo(),
                zorder=6,
            )
    b.set(
        ylim=(5.75, -0.75),
        xlim=(0, 7.55),
        xticks=[0, 2, 4, 6],
        yticks=np.arange(6),
        yticklabels=["P", "B1", "K"] * 2,
        xlabel=r"Pair Brier score ($\times10^{-3}$)",
    )
    b.tick_params(axis="y", length=0)
    for j, (k, name) in enumerate(zip(["centre", "rim"], ["Centre", "Outer"])):
        p.text(261, 141 + (1.75 + 3 * j) * 118 / 6.5, name, size=8.1, bold=True, rotation=90)
        for i, plug in enumerate(["Post", "aB", "aK"]):
            d = r.query('panel==@k & rule=="repeat" & plug==@plug & allowance==4').iloc[0]
            x, y = d.after * 1000, d.nine * 1000
            z = i + j * 3
            for v, c, shift in [(x, TEAL, -0.207), (y, BLUE, 0.207)]:
                b.barh(z + shift, v, height=0.33, color=c, zorder=2)
                b.text(
                    v + 0.12,
                    z + shift,
                    f"{v:.2f}",
                    color=c,
                    va="center",
                    ha="left",
                    fontsize=7.22,
                    weight="bold" if shift < 0 else "normal",
                )
    b.axhline(2.5, c="#bac9d4", lw=0.7)
    p.save("area", rows=[["b", "c"]], cols=[["midpoint", "sequential"]])
