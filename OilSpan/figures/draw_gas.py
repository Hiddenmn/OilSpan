"""Form-independent connection checks in oil and in hydrogen. Native voxel coordinates."""

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb

from figstyle import HUE, INK, OIL, PURPLE, TEAL, Plate, Rectangle, halo

GAS = "#087879"
ROCK = "#a0adbf"
LIQUID = "#f3f7fb"
BODY = "#018582"
OTHER = "#8b9cb4"
TARGET = "#bc3060"
TOP = 17
H = 141
BOTTOM = 193
BH = 116
X2 = 171
from figstyle import ROOT as BASE
from figstyle import hydrogen as PICS

CSV = BASE / "observations/transfer.csv"


def extract():
    groups = []
    for scan in [7, 10]:
        with np.load(PICS / f"case_{scan}.npz", allow_pickle=False) as f:
            d = {k: f[k] for k in f}
        assert d["field"] == 274 and d["z"] == 999
        np.testing.assert_array_equal(d["view"][320:480, 320:480], d["cut"][16])
        assert not d["answer"]
        groups.append(d)
    return groups


def context(pl, groups):
    pl.key(18, 6, ROCK, "Rock")
    pl.key(68, 6, "#dfe9f3", "Brine")
    pl.key(117, 6, GAS, "H$_2$")
    a = pl.axis("a", 10, TOP, H, H, True)
    bg = np.array([to_rgb(t) for t in ["white", ROCK, "#087879", "#dfe9f3"]])
    a.imshow(bg[groups[0]["view"]])
    for x in (159.5, 319.5, 479.5, 639.5):
        a.plot([x, x], [159.5, 639.5], lw=0.55, color=INK, path_effects=halo(w=1.1))
        a.plot([159.5, 639.5], [x, x], lw=0.55, color=INK, path_effects=halo(w=1.1))
    a.add_patch(
        Rectangle(
            (319.5, 319.5),
            160,
            160,
            fill=False,
            lw=1.4,
            ec=TARGET,
            zorder=9,
            path_effects=halo(w=2.5),
        )
    )
    a.plot([1, 201], [782, 782], color=INK, lw=1.85, solid_capstyle="butt", path_effects=halo(w=3))
    a.text(
        101,
        757,
        "1.4 mm",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=INK,
        path_effects=halo(w=2),
    )
    a.set_xlim(-0.5, 799.5)
    a.set_ylim(799.5, -0.5)
    pl.key(190, 6, BODY, "Body 1")
    pl.key(236, 6, TARGET, "Body 2")
    pl.key(282, 6, OTHER, "Other H$_2$")
    pl.line(330, 6, 341, 6, INK, 1.25)
    pl.text(345, 6, "Queried island", 7.65, align="left")
    pl.line(406, 6, 434, 6, INK, 1.8, solid_capstyle="butt")
    pl.text(439, 6, "560 µm", 7.65, align="left")
    x0 = X2 + 11
    W = 56
    total = 287
    b = pl.axis("b", x0, TOP, total, H, True)
    rows = []
    for pos, y in enumerate([0, H - W]):
        z = groups[pos]
        pl.text(X2 + 3, TOP + y + W / 2, ["Drainage", "Imbibition"][pos], 7.8, rotation=90)
        for k in range(5):
            x = k * (total - W) / 4
            sub = b.inset_axes([x / total, 1 - (y + W) / H, W / total, W / H])
            v = z["cc"][8 * k]
            a1, a2 = z["body"][z["pair"]]
            bins = np.select([v == a1, v == a2, v > 0], [2, 3, 1], default=0).astype(int)
            sub.imshow(np.array([to_rgb(t) for t in [LIQUID, OTHER, BODY, TARGET]])[bins])
            if z["focus"][k].any():
                mask = np.pad(z["focus"][k].astype(int), 1)
                sub.contour(
                    np.arange(-1, 161),
                    np.arange(-1, 161),
                    mask,
                    [0.5],
                    colors=["white"],
                    linewidths=1.4,
                )
                sub.contour(
                    np.arange(-1, 161),
                    np.arange(-1, 161),
                    mask,
                    [0.5],
                    colors=[INK],
                    linewidths=0.8,
                )
            sub.set_xlim(-0.5, 159.5)
            sub.set_ylim(159.5, -0.5)
            sub.set_axis_off()
            if pos == 0:
                pl.text(x0 + x + W / 2, TOP + H / 2, str(int(z["z"]) + 8 * k), 7.8)
            rows.append(
                dict(
                    scan=int(z["scan"]),
                    field=int(z["field"]),
                    section=int(z["z"]) + 8 * k,
                    body1=(v == a1).sum(),
                    body2=(v == a2).sum(),
                    other=(bins == 1).sum(),
                    queried=z["focus"][k].sum(),
                    question=int(z["question"]),
                    probability=float(z["probability"]),
                )
            )
    return pd.DataFrame(rows)


def draw():
    groups = extract()
    pl = Plate(327)
    for x, y, name in [(1.5, 7.2, "a"), (X2, 7.2, "b"), (1.5, 185, "c"), (X2, 185, "d")]:
        pl.tag(name, x, y)
    context(pl, groups)
    oil = pd.read_csv(BASE / "observations/other_masks.csv")
    c = pl.axis("c", 10, BOTTOM, H, BH, True)
    d = pl.axis("d", X2 + 11, BOTTOM, 287, BH, True)
    draw_oil(pl, c, oil)
    draw_hydrogen(pl, d, pd.read_csv(CSV), groups)

    pl.save("gas", rows=[["a", "b"], ["c", "d"]], cols=[["a", "c"], ["b", "d"]])


def draw_hydrogen(pl, d, h, groups):
    t = h[h.method == "graph"].copy()
    assert t.shape[0] == 4500 and t.scan.nunique() == 8
    for ex in groups:
        q = t.loc[
            (t.scan == int(ex["scan"])) & (t.field == int(ex["field"])) & (t.policy == "graph")
        ].iloc[0]
        assert q.question == int(ex["question"]) and q.answer == int(ex["answer"])
        np.testing.assert_allclose(q.probability, float(ex["probability"]), rtol=0, atol=1e-6)
    t["gain"] = 1000 * (t.incident - t.full)
    t["block"] = 1 + t.layer // 2
    blocks = t.groupby(["phase", "block", "policy"]).gain.mean().unstack().reset_index()
    avg = t.groupby(["phase", "policy"])[["gain", "incident", "full"]].mean()
    avg["pct"] = 100 * (1 - avg.full / avg.incident)
    pl.key(119, 173, PURPLE, "U-Net query", w=5.6)
    pl.key(214, 173, OIL, "OilSpan query", w=5.6)
    pl.text(362, 173, r"Brier reduction ($\times10^{-3}$)", 7.7)
    d.set(xlim=(0, 287), ylim=(116, 0))
    pl.text(457, 186, "Mean", 7.45)
    xx, step = 21, 13.28
    for i, key in enumerate(["drainage", "imbibition"]):
        dat = blocks.loc[blocks.phase == key].sort_values("block")
        assert list(dat.block) == list(range(1, 19))
        y0 = i * 58.0
        d.text(1, y0 + 23, key.title(), va="center", ha="center", rotation=90, fontsize=7.8)
        for r, (rule, c) in enumerate([("vol", PURPLE), ("graph", OIL)]):
            y = y0 + 24 * r
            d.add_patch(Rectangle((11, y + 0.5), 7, 22.7, fc=c, lw=0))
            for j, number in enumerate(dat[rule]):
                x = xx + j * step
                h = number / 18.0
                assert 0 <= h <= 1
                d.add_patch(Rectangle((x + 0.2, y + 0.45), step - 0.4, 22.85, fc=HUE(h), lw=0))
                d.text(
                    x + step * 0.5,
                    y + 12,
                    f"{number:.1f}",
                    color="white" if h > 0.56 else INK,
                    fontsize=7.15,
                    rotation=90,
                    ha="center",
                    va="center",
                )
            el = avg.loc[key, rule]
            yy = BOTTOM + y + 7
            pl.text(457, yy, f"{el.gain:.2f}", 7.35, color=TEAL if r else c, bold=True)
            pl.text(457, yy + 9.7, f"{el.pct:.1f}%", 7.05, color=INK)
    for j in range(18):
        d.text(xx + step * (j + 0.5), 112, str(j + 1), va="center", ha="center", fontsize=7.25)
    pl.text(328, 319, "Depth block", 7.8)
    return blocks


def draw_oil(pl, a, oil):
    labels = [
        "B1",
        "K",
        "B2",
        "WW",
        "MW",
        "S final",
        "S early",
        "R later",
        "R initial",
        "S margin",
        "R margin",
    ]
    g = oil.groupby("setting", sort=False)
    av = g[["vol_t", "vol_b", "pairs_t", "pairs_b"]].mean().loc[labels]
    tab = pd.DataFrame(
        {
            "number": g.size().loc[labels],
            "vol": 100 * (1 - av.vol_b / av.vol_t),
            "graph": 100 * (1 - av.pairs_b / av.pairs_t),
        }
    )
    a.set_xlim(0, 141)
    a.set_ylim(10.6, -0.6)
    pl.text(94, 185, "Brier reduction (%)", 7.75)
    for i, label in enumerate(labels):
        a.text(29, i, label, va="center", ha="right", fontsize=7.35)
        for j, (method, col, edge) in enumerate(
            [("vol", "#EEE7F5", PURPLE), ("graph", "#DDF3F0", OIL)]
        ):
            val = tab.at[label, method]
            assert 0 <= val <= 50
            x = 33 + 55 * j
            a.add_patch(Rectangle((x, i - 0.39), 32, 0.78, fc=col, lw=0))
            a.add_patch(Rectangle((x, i - 0.39), val / 50 * 32, 0.78, fc=edge, lw=0, alpha=0.74))
            a.text(
                x + 49.9,
                i,
                f"{val:.1f}",
                va="center",
                ha="right",
                fontsize=7.38,
                weight="bold" if j else "normal",
                color=INK,
            )
    return tab.reset_index()
