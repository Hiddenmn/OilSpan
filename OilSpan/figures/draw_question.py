"""The observed pair and the probabilities conditional on both possible answers."""

from figstyle import (
    HUE,
    INK,
    PURPLE,
    TEAL,
    Plate,
    Rectangle,
    csv,
    field,
    halo,
    np,
    to_rgb,
)


def draw():
    f = field()
    area = f["a"]
    loc = f["pos"]
    names = ["Q", "R", "S", "T"]
    ids = csv("question_group").set_index("name").loc[names, "node"].to_numpy(int)
    data = csv("question_probabilities")
    totals = (
        data.drop_duplicates("answer")
        .set_index("answer")
        .loc[["Prior", "Apart", "Together"], "section_mean"]
        .to_numpy()
    )
    pl = Plate(263)
    for lab, x, y in [("a", 1.5, 7.2), ("b", 238.5, 7.2), ("c", 1.5, 149), ("d", 238.5, 149)]:
        pl.tag(lab, x, y)
    palette = [TEAL, "#4298c9", PURPLE, "#c54975"]
    for x, nm, c in zip([49, 91, 133, 175], names, palette):
        pl.key(x, 7, c, nm, w=5.6)
    a = pl.axis("a", 3, 29, 228, 83, True)
    a.set(xlim=(0, 228), ylim=(83, 0))
    colour = dict(zip(ids, palette))
    # Colour the complete observed masks. Keep their native spacing and field edges.
    for j, k in enumerate((1, 2)):
        x = 115.5 * j
        h = f["ids"][k, :100, 24:] - 1
        rgb = np.array([to_rgb("#eff3f6"), to_rgb("#a6b5c6")])[(h >= 0).astype(int)]
        for ix in ids:
            rgb[h == ix] = to_rgb(colour[ix])
        a.imshow(rgb, extent=(x, x + 112.2, 82.5, 0), interpolation="nearest", aspect="auto")
        pl.text(3 + x + 56.1, 21, "z = " + str(8 * k), 7.7)
        for ix in ids:
            if int(loc[ix, 0]) == k:
                assert (h == ix).sum() == area[ix]
        if k == 1:
            a.plot(
                [x + 6, x + 6 + 500 / 13.25 * 0.825],
                [74, 74],
                lw=2.0,
                c=INK,
                solid_capstyle="butt",
                path_effects=halo(w=4.0),
            )
            a.text(
                x + 6, 69, "500 µm", ha="left", fontsize=7.35, color=INK, path_effects=halo(w=2.0)
            )
    b = pl.axis("b", 274, 29, 192, 83, True)
    b.set(xlim=(0, 3), ylim=(6, 0))
    for j, title in enumerate(["Prior", "Q–R apart", "Q–R together"]):
        pl.text(274 + 64 * (j + 0.5), 21, title, 7.7)
        for i, pair in enumerate(["QR", "QS", "QT", "RS", "RT", "ST"]):
            if not j:
                pl.text(
                    269,
                    29 + 83 * (i + 0.5) / 6,
                    "–".join(pair),
                    7.75,
                    align="right",
                    bold=i in (0, 5),
                    color=INK,
                )
            value = data.loc[
                (data.pair == pair) & (data.answer == ["Prior", "Apart", "Together"][j]),
                "probability",
            ].iloc[0]
            b.add_patch(Rectangle((j + 0.009, i + 0.028), 0.982, 0.944, fc=HUE(value), ec="none"))
            b.text(
                j + 0.5,
                i + 0.5,
                f"{value:.3f}",
                fontsize=7.8,
                color="white" if value >= 0.62 else INK,
                ha="center",
                va="center",
                weight="bold" if i in (0, 5) else "normal",
            )
        pl.text(274 + 64 * (j + 0.5), 122, f"{totals[j]:.4f}", bold=True)
    pl.text(269, 122, r"$\widehat{\Gamma}_{\rm s}$", 8, align="right")
    df = csv("question_gains").set_index(["panel", "plug", "update"])
    groups = ["Post", "aB", "aK", "equal"]
    labels = ["P", "B1", "K", "Mean"]

    for lab, left, region in [("c", 0, "centre"), ("d", 237.5, "rim")]:
        if lab == "c":
            pl.key(108, 137, "#3F71AF", "Selected pair", w=5.1)
            pl.key(205, 137, PURPLE, "Other incident pairs", w=5.1)
            pl.key(328, 137, TEAL, "Disjoint pairs", w=5.1)
        x = pl.axis(lab, left + 33, 149, 196, 89)
        x.set(
            xlim=(0, 91),
            ylim=(3.56, -0.52),
            xticks=[0, 20, 40, 60, 80],
            yticks=range(4),
            yticklabels=labels,
        )
        x.set_xlabel("Brier score reduction (%)", labelpad=1.5)
        x.tick_params(axis="y", length=0, pad=3)
        x.spines["left"].set_visible(False)
        x.set_axisbelow(True)
        for xg in [20, 40, 60, 80]:
            for ylow, yhigh in (
                (-0.51, -0.39),
                (0.39, 0.61),
                (1.39, 1.61),
                (2.39, 2.61),
                (3.39, 3.56),
            ):
                x.plot([xg, xg], [ylow, yhigh], c="#D5DFE8", lw=0.45, zorder=0)
        x.axhline(2.52, lw=0.55, c="#D0DBE4")
        for j, g in enumerate(groups):
            amounts = np.array(
                [df.loc[(region, g, k), "gain_percent"] for k in ["direct", "touch", "B"]]
            )
            increments = np.diff(np.r_[0, amounts])
            assert increments.min() > 0
            for i, (right, inc, c) in enumerate(
                zip(amounts, increments, ["#3F71AF", PURPLE, TEAL])
            ):
                leftedge = right - inc
                x.barh(j, inc, height=0.65, left=leftedge, color=c, lw=0.45, edgecolor="white")
                x.text(
                    leftedge + inc / 2,
                    j,
                    f"{inc:.1f}",
                    va="center",
                    ha="center",
                    color="white",
                    fontsize=7.05,
                    weight="bold",
                )
            x.text(
                amounts[-1] + 1.1,
                j,
                f"{amounts[-1]:.1f}",
                ha="left",
                va="center",
                color=TEAL,
                fontsize=7.8,
                weight="bold",
            )
    pl.save("question", rows=[["a", "b"], ["c", "d"]])
