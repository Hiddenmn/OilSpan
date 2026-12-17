"""An oil path can turn back in depth."""

from figstyle import (
    BLUE,
    GRID,
    MUTED,
    PURPLE,
    RED,
    Plate,
    csv,
    field,
    grid,
    halo,
    np,
    to_rgb,
)


def draw():
    pl = Plate(288)
    pl.tag("a", 1.5, 7.2)
    pl.tag("b", 238.5, 7.2)
    pl.tag("c", 1.5, 151)
    pl.key(36, 8, "#a8bfd9", "Oil")
    pl.key(75, 8, BLUE, "Sampled oil")
    pl.key(151, 8, RED, "Path", "o", 5.6)
    pl.key(274, 8, PURPLE, "Excursion")
    pl.key(347, 8, "#4EB1A5", "Reversal within interval")
    a = pl.axis("a", 30, 23, 191, 94)
    v = field()["cube"]
    path = csv("turn_path")[["z", "y", "x"]].to_numpy(dtype=int)
    assert (v[tuple(path.T)] >= 3).all()
    assert np.all(np.abs(np.diff(path, axis=0)).sum(axis=1) == 1)
    assert len(path) == 22 and np.all(path[:, 2] == 58)
    lo = 14
    hi = 52
    ab = 15
    seg2 = v[ab:, lo:hi, 58]
    colors = np.array([to_rgb(e) for e in ["#fcfdff", "#ecf0f4", "white", "#a8bfd9", BLUE]])
    code = np.minimum(seg2, 3).astype(int)
    code[1::8] = np.where(code[1::8] == 3, 4, code[1::8])
    a.imshow(
        colors[code],
        extent=(lo - 0.5, hi - 0.5, 32.5, ab - 0.5),
        aspect="auto",
        interpolation="nearest",
    )
    for k in [16, 24, 32]:
        a.plot([lo - 0.5, hi - 0.5], [k, k], ls=":", color="white", lw=0.47)
    a.plot(path[:, 1], path[:, 0], lw=1.5, c=RED, path_effects=halo(w=3))
    a.plot(path[0, 1], path[0, 0], "o", ms=5.0, mfc=RED, mec="white", mew=0.67, zorder=6)
    a.plot(path[-1, 1], path[-1, 0], "^", ms=6.0, mfc=RED, mec="white", mew=0.67, zorder=6)
    a.set_xticks([16, 24, 32, 40, 48])
    a.set_yticks([16, 20, 24, 28, 32])
    a.set_xlabel("Lateral position, y (voxels)", labelpad=1.5)
    a.set_ylabel("Depth, z (voxels)", labelpad=1.5)
    specs = ["Post", "aB", "aK"]
    labels = ["Carbonate", "Bentheimer 1", "Ketton"]
    b = pl.axis("b", 300, 23, 164, 94)
    d = csv("turn_shares").set_index(["rock", "weight"])
    b.set(xlim=(0, 42), ylim=(8.25, -0.6))
    b.set_xticks([0, 10, 20, 30, 40])
    b.set_xlabel("Reversals among connected pairs (%)", labelpad=1.5)

    grid(b, "x")
    for j, s in enumerate(specs):
        for r in range(2):
            k = 3.1 * j + 1.15 * r
            item = d.loc[(s, ("count", "area")[r])]
            e, u = item.excursion, item.share
            for x, w, c in [(0, e, PURPLE), (e, u - e, "#4EB1A5")]:
                b.barh(k, w, left=x, height=0.88, color=c, lw=0.25, edgecolor="white")
            b.text(e * 0.5, k, f"{e:.1f}", color="white", ha="center", va="center", fontsize=7.05)
            b.text(
                u + 0.75,
                k,
                f"{u:.1f}",
                ha="left",
                va="center",
                fontsize=7.5,
                path_effects=halo(w=2.4),
            )
            b.text(
                -1.1, k, ["Pairs", "Area"][r], ha="right", va="center", fontsize=7.4, color=MUTED
            )
        pl.text(271, 35 + j * 32.93, ["P", "B1", "K"][j], align="right", bold=True)
    b.set_yticks([])
    b.spines["left"].set_visible(False)
    pl.key(40, 151, MUTED, "Separate")
    pl.key(111, 151, "#a8bfd9", "Forward path")
    pl.key(198, 151, "#4EB1A5", "Reversal within interval")
    pl.key(339, 151, PURPLE, "Excursion")
    c = pl.axis("c", 30, 163, 434, 95)
    tab = csv("turn_scores").set_index(["group", "model"])
    loc = []
    names = []
    for j, name in enumerate(specs):
        for v, lbl in enumerate(["Any", "Interval", "Forward"]):
            s = ["any", "interval", "forward"][v]
            item = tab.loc[(name, s)] * 1000
            x = j * 3.45 + v
            loc.append(x)
            names.append(lbl)
            total = 0
            for f, col in zip(
                ["neg", "loss_straight", "loss_bend", "loss_out"],
                [MUTED, "#a8bfd9", "#4EB1A5", PURPLE],
            ):
                y = item[f]
                c.bar(x, y, bottom=total, color=col, width=0.734, lw=0.28, edgecolor="white")
                total += y
            np.testing.assert_allclose(total, item.brier, atol=1.0e-6)
            c.text(
                x,
                total + 0.89,
                f"{total:.2f}",
                fontsize=7.7,
                ha="center",
                va="bottom",
                weight="bold" if not v else "normal",
                path_effects=halo(w=2.4),
            )

        if j < 2:
            c.axvline(3.45 * j + 2.725, lw=0.6, c=GRID)
    c.set(ylim=(0, 49), xlim=(-0.7, 9.6), yticks=[0, 10, 20, 30, 40])
    c.set_xticks(loc, names)
    c.tick_params("x", length=0, pad=4)
    c.set_ylabel("Brier score (×10⁻³)", fontsize=7.6, fontfamily="DejaVu Sans", labelpad=1.2)
    grid(c)
    for j, name in enumerate(labels):
        pl.text(30 + 434 * (3.45 * j + 1.7) / 10.3, 282, name, 8, bold=True)

    pl.save("turn", rows=[["a", "b"]])
