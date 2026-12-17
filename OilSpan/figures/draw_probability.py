"""Calibration by band with interval weights and the observed benefit of a single check."""

from figstyle import HUE, INK, MID, PURPLE, TEAL, Plate, Rectangle, csv, grid, halo, np


def draw():
    p = Plate(207)
    data = csv("probability_bins")
    t = csv("probability_chosen").set_index("panel")
    for k, name in enumerate(("centre", "rim")):
        tag = "ab"[k]
        dy = 2 + k * 101
        p.tag(tag, 1.5, dy + 5.2)
        a = p.axis(tag, 74, dy + 17, 229, 78, True)
        a.set(xlim=(0, 10), ylim=(6.34, 0))
        for j in range(10):
            p.text(74 + 22.9 * (j + 0.5), dy + 7, str(10 * j) + "–" + str(10 * j + 10), size=7.02)
        for i, (method, tint) in enumerate([("graph", TEAL), ("res", PURPLE)]):
            y = 3.34 * i
            d = data[(data.panel == name) & (data.method == method)].sort_values("bin")
            assert list(d.bin) == list(range(10)) and np.isclose(d.mass.sum(), 1)
            p.line(
                21,
                dy + 17 + y * 78 / 6.34 + 0.2,
                21,
                dy + 17 + (y + 3) * 78 / 6.34 - 0.2,
                color=tint,
                lw=2.65,
                solid_capstyle="butt",
            )
            p.text(
                13,
                dy + 17 + (y + 1.5) * 78 / 6.34,
                "OilSpan" if i == 0 else "U-Net",
                color=tint,
                size=7.25,
                rotation=90,
                bold=True,
            )
            for row, key in enumerate(("p", "rate", "mass")):
                p.text(
                    71,
                    dy + 17 + (y + row + 0.5) * 78 / 6.34,
                    ["Predicted (%)", "Observed (%)", "Weight (%)"][row],
                    size=7.35,
                    align="right",
                )
                for j, x in enumerate(d[key]):
                    missing = not d.mass.iloc[j] > 0
                    col = (
                        "#F1F2F4"
                        if missing
                        else HUE(float(x))
                        if row != 2
                        else (0.948 - 0.36 * x, 0.94 - 0.41 * x, 0.979 - 0.16 * x)
                    )
                    a.add_patch(Rectangle((j + 0.011, y + row + 0.024), 0.978, 0.952, fc=col, lw=0))
                    label = "–" if missing else f"{100 * x:.2f}" if x < 0.01 else f"{100 * x:.1f}"
                    a.text(
                        j + 0.5,
                        y + row + 0.5,
                        label,
                        ha="center",
                        va="center",
                        color="white" if row != 2 and not missing and x > 0.57 else INK,
                        size=7.05,
                        weight="bold" if row == 1 else "normal",
                    )
    p.tag("c", 314, 7.2)
    p.key(337, 8, MID, "Expected", w=5.3)
    p.key(408, 8, TEAL, "Observed", w=5.3)
    c = p.axis("c", 363, 19, 105, 161)
    c.set(
        xlim=(0, 54),
        ylim=(3.53, -0.53),
        xticks=[0, 10, 20, 30, 40, 50],
        yticks=range(4),
        yticklabels=["Centre", "Outer", "Held out", "Corners"],
    )
    c.set_xlabel(r"Brier reduction ($\times10^{-3}$)", labelpad=2.6, fontsize=7.6)
    c.tick_params(axis="y", length=0, pad=3)
    grid(c, "x")
    for i, panel in enumerate(["centre", "rim", "held", "corners"]):
        for j, (key, col) in enumerate([("exp_pairs", MID), ("effect", TEAL)]):
            number = t.at[panel, key] * 1000
            yy = i + (j - 0.5) * 0.365
            c.barh(yy, number, 0.313, color=col, zorder=3)
            c.text(
                number + 1.05,
                yy,
                f"{number:.2f}",
                color=col,
                va="center",
                ha="left",
                fontsize=7.2,
                weight="bold",
                path_effects=halo(),
                zorder=5,
            )
    p.save("probability", cols=[["a", "b"]], rows=[])
