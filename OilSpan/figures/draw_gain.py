"""Primary matrix errors and their decomposition over ordered forms."""

from figstyle import (
    CHIP,
    FORMS,
    GRID,
    HUE,
    INK,
    MUTED,
    ROOT,
    TEAL,
    Plate,
    Rectangle,
    csv,
    np,
    pd,
)


def draw():
    z = pd.read_csv(ROOT / "benchmark" / "locations.csv").rename(
        columns={"region": "panel", "band_error": "C_band", "resunet": "matched_resenc"}
    )
    z["plug"] = z.rock.map({"P": "Post", "B1": "aB", "K": "aK"})
    c = csv("gain_cells")
    p = Plate(298)
    p.key(227, 7, "#AC4680", "Lower error for U-Net", w=5.4)
    p.key(336, 7, "#008B83", "Lower error for OilSpan", w=5.4)
    p.text(114, 7, "Matrix error ratio (residual U-Net / OilSpan)", size=7.65)
    for x, col, txt in zip([81, 135, 202, 262, 355], CHIP, FORMS):
        p.key(x, 197, col, txt, w=5.1)
    bins = np.arange(-15, 21, dtype=float) / 5
    for j, where in enumerate(("centre", "rim", "held")):
        y = z.loc[z.panel == where]
        k, h = "abc"[j], "def"[j]
        origin = 33 + 154 * j
        width = 124.0
        tag_x = 1.5 if j == 0 else origin - 23
        p.tag(k, tag_x, 16)
        p.tag(h, tag_x, 205)
        a = p.axis(k, origin, 24, width, 72)
        ratio = np.log2(y.matched_resenc / y.C_band)
        hist, edges = np.histogram(ratio, bins=bins)
        assert hist.sum() == len(y) and (ratio == 0).sum() == 0
        assert (ratio > 0).sum() == [353, 1366, 323][j]
        a.set(
            xlim=(-3, 4),
            ylim=(0, 25),
            xticks=[-3, -2, -1, 0, 1, 2, 3, 4],
            xticklabels=["⅛", "¼", "½", "1", "2", "4", "8", "16"],
            yticks=[0, 5, 10, 15, 20, 25],
        )
        a.tick_params(axis="x", labelsize=7.35, pad=1.8)
        for tick in a.get_xticklabels():
            tick.set_fontfamily("DejaVu Sans")
        a.tick_params(axis="y", labelsize=7.15, pad=1.5)
        a.grid(axis="y", color=GRID, lw=0.42)
        a.set_axisbelow(True)
        if j == 0:
            a.set_ylabel("Fields (%)", labelpad=1.5)
        a.bar(
            edges[:-1] + 0.1,
            100 * hist / len(y),
            width=0.19,
            color=np.where(edges[:-1] < 0, "#BC548B", "#009E93"),
            lw=0,
            zorder=2,
        )
        a.axvline(0, ls=(0, (2, 2)), lw=0.76, c=INK, zorder=3)
        a.set_xlabel(["Centre", "Outer", "Held out"][j], fontsize=7.8, labelpad=1.2)

        for i, (label, sub) in enumerate(
            [
                ("P", y[y.rock == "P"]),
                ("B1", y[y.rock == "B1"]),
                ("K", y[y.rock == "K"]),
                ("All", y),
            ]
        ):
            wins = (sub.matched_resenc > sub.C_band).sum()
            count = len(sub)
            ypos = 133 + 13 * i + (2 if i == 3 else 0)
            if i == 3:
                p.line(origin - 15, ypos - 7, origin + width, ypos - 7, lw=0.6)
            p.text(origin - 3, ypos, label, 7.35, align="right", bold=i == 3)
            end = origin + 76
            cut = origin + 76 * (1 - wins / count)
            p.line(
                origin,
                ypos,
                cut,
                ypos,
                color="#CE78A4" if i < 3 else "#AC4680",
                lw=7,
                solid_capstyle="butt",
            )
            p.line(
                cut,
                ypos,
                end,
                ypos,
                color="#4EB1A5" if i < 3 else "#008B83",
                lw=7,
                solid_capstyle="butt",
            )
            p.text(
                origin + width,
                ypos,
                f"{wins:,}/{count:,}",
                7.65,
                align="right",
                color=TEAL,
                bold=i == 3,
            )
        diff = c[c.panel == where].set_index(["form_1", "form_2"]).gain_per_1000
        avg = y.groupby("plug")[["matched_resenc", "C_band"]].mean().mean()
        total = 1000 * (avg.matched_resenc - avg.C_band)
        np.testing.assert_allclose(diff.sum(), total, atol=1.0e-4)
        heat = p.axis(h, origin, 211, width, 83, True)
        heat.set(xlim=(0, 5), ylim=(5, 0))
        for i, r in enumerate(FORMS):
            heat.add_patch(
                Rectangle((i + 0.013, -0.26), 0.974, 0.213, clip_on=False, fc=CHIP[i], lw=0)
            )
            heat.add_patch(
                Rectangle((-0.19, i + 0.02), 0.15, 0.96, clip_on=False, fc=CHIP[i], lw=0)
            )
            for l in range(i, 5):
                val = diff.loc[r, FORMS[l]]
                strength = np.sqrt(abs(val) / 5.0)
                col = HUE(0.055 + 0.92 * strength) if val >= 0 else "#F4C5D8"
                heat.add_patch(Rectangle((l + 0.015, i + 0.022), 0.97, 0.956, lw=0, fc=col))
                heat.text(
                    l + 0.5,
                    i + 0.5,
                    f"{val:.2f}".replace("-", "−"),
                    ha="center",
                    va="center",
                    fontsize=7.05,
                    color="white" if strength >= 0.59 else INK,
                    weight="bold" if strength > 0.62 else "normal",
                )

        heat.text(
            0.99,
            3.70,
            r"$\Sigma\ (\times 10^{-3})$",
            fontsize=7.65,
            color=MUTED,
            ha="center",
            va="center",
        )
        heat.text(
            0.99,
            4.47,
            f"{total:.2f}",
            fontsize=9.9,
            weight="bold",
            color=TEAL,
            ha="center",
            va="center",
        )
    p.save(
        "gain", rows=[["a", "b", "c"], ["d", "e", "f"]], cols=[["a", "d"], ["b", "e"], ["c", "f"]]
    )
