"""The local crops and paths used for the example island D."""

import matplotlib.transforms as tr
from matplotlib.patches import Polygon

from figstyle import (
    FORMS,
    HUE,
    INK,
    OIL,
    PURPLE,
    TEAL,
    Plate,
    Rectangle,
    activations,
    csv,
    field,
    halo,
    np,
    to_rgb,
)


def draw():
    d = field()
    z = d["pos"][:, 0].astype(int)
    nodes, patch = d["node"], d["link"]
    ij = d["ij"]
    g = d["ids"]
    f = activations()["mass"]
    f = f / f.sum(1, keepdims=True)
    r = activations()["hazard"]
    P = csv("trace_from_D")[["U", "V", "A", "B"]].to_numpy()
    idx = [53, 34, 48, 64, 72]
    abc = list("DUVAB")
    pairs = [(idx[a], idx[b]) for a, b in [(0, 1), (1, 2), (2, 3), (0, 4)]]
    names = ["D–U", "U–V", "V–A", "D–B"]
    edges = [int(np.flatnonzero(np.all(ij == sorted(t), 1))[0]) for t in pairs]
    pl = Plate(253)
    pl.tag("a", 1.5, 7.2)
    pl.tag("b", 238.5, 7.2)
    pl.key(56, 7.4, TEAL, "D–A path", marker="o", w=5.2)
    pl.key(146, 7.4, PURPLE, "D–B path", marker="o", w=5.2)
    ax = pl.axis("a", 3, 27, 226, 116, True)
    ax.set_xlim(0, 226)
    ax.set_ylim(116, 0)
    pmap = {}
    # The same 96 x 96 crop as Fig. 1, with an oblique projection.
    for u in range(5):
        x0 = 1 + 46 * u
        pl.text(4 + 46 * u + 20, 20, "z = " + str(8 * u), size=7.7)
        phi = tr.Affine2D.from_values(39 / 96, -17 / 96, 0, 96 / 96, x0, 18.5)
        poly = phi.transform([[0, 0], [96, 0], [96, 96], [0, 96]])
        ax.add_patch(Polygon(poly, closed=True, fc="#f3f6f8", ec="#b6c4cf", lw=0.55, zorder=1))
        plane = g[u, :96, 24:120]
        rgb = np.zeros(plane.shape + (4,))
        rgb[plane > 0] = [*to_rgb("#9fb3c9"), 1]
        for a, j in enumerate(idx):
            if z[j] == u:
                col = OIL if a < 4 else PURPLE
                rgb[plane == j + 1] = [*to_rgb(col), 1]
                pmap[j] = phi.transform([d["pos"][j, 2] - 23.5, d["pos"][j, 1] + 0.5])
        ax.imshow(rgb, extent=(0, 96, 96, 0), transform=phi + ax.transData, aspect="auto", zorder=2)
    for a, pair in enumerate(pairs):
        ends = np.array([pmap[j] for j in pair])
        delta = ends[1] - ends[0]
        x, y = (ends + np.array([[1.0], [-1.0]]) * delta * 1.85 / np.linalg.norm(delta)).T
        col = TEAL if a < 3 else PURPLE
        ax.plot(x, y, color=col, lw=1.3, path_effects=halo(w=2.6), zorder=4)
    for i, mk in zip(idx, ["o", "D", "p", "^", "s"]):
        ax.plot(*pmap[i], mk, mfc="white", mec=INK, mew=0.62, ms=4.6, zorder=6)
    # Node crops and within-island shares after calibration.
    b = pl.axis("b", 241, 27, 225, 116, True)
    b.set_xlim(0, 225)
    b.set_ylim(116, 0)
    Mx = 37
    wd = 37.6
    for j, s in enumerate(FORMS):
        pl.text(241 + Mx + (j + 0.5) * wd, 20, s, size=7.6)
    for i, j in enumerate(idx):
        v = 23.2 * i + 11.6
        b.text(1, v, abc[i], weight="bold", ha="left", va="center", fontsize=7.95)
        a = nodes[j]
        h = np.full((24, 24, 3), 1.0)
        h[a >= 2] = to_rgb("#c7d3df")
        h[(a & 1) > 0] = to_rgb(TEAL if i != 4 else PURPLE)
        b.imshow(h, extent=(14, 35, v + 10.5, v - 10.5), aspect="auto")
        b.plot(10, v, ["o", "D", "p", "^", "s"][i], mfc="white", mec=INK, mew=0.6, ms=4.55)
        for c, pr in enumerate(f[j]):
            x = Mx + wd * c
            b.add_patch(
                Rectangle((x, v - 11.25), wd - 0.58, 22.5, ec="none", fc=HUE(float(pr) ** 0.64))
            )
            b.text(
                x + wd / 2,
                v,
                f"{100 * pr:.1f}%",
                ha="center",
                va="center",
                fontsize=7.9,
                fontweight="bold" if pr == max(f[j]) else "normal",
                color="white" if pr > 0.41 else INK,
            )
    pl.tag("c", 1.5, 157)
    pl.tag("d", 238.5, 157)
    pl.key(32, 157, TEAL, "Larger")
    pl.key(93, 157, PURPLE, "Smaller")
    pl.key(157, 157, INK, "Overlap")
    a = pl.axis("c", 3, 174, 226, 79, True)
    a.set_xlim(0, 226)
    a.set_ylim(79, 0)
    for k, e in enumerate(edges):
        x = 28.25 + 56.5 * k
        col = TEAL if k < 3 else PURPLE
        a.text(x, 3, names[k], va="center", ha="center", color=col, weight="bold")
        code = patch[e] & 3
        img = np.array([to_rgb(h) for h in ["#f1f5f8", OIL, PURPLE, INK]])[code]
        a.imshow(img, extent=(x - 24.5, x + 24.5, 60, 11), aspect="auto")
        a.text(
            x, 70, f"{np.exp(-r[e].sum()):.5f}", ha="center", va="center", color=col, fontsize=7.9
        )
    a = pl.axis("d", 241, 174, 225, 79, True)
    a.set_xlim(0, 225)
    a.set_ylim(79, 0)
    for j, title in enumerate(["Seed 23", "Seed 67", "Seed 109", "OilSpan"]):
        x = 23 + j * 50.0
        a.text(
            x + 24.9,
            3,
            title,
            ha="center",
            va="center",
            fontsize=7.6,
            weight="bold" if j == 3 else "normal",
        )
        for l in range(4):
            v = 21 + 16 * l
            u = P[j, l]
            if j == 0:
                a.text(0, v, "D–" + abc[l + 1], ha="left", va="center", fontsize=7.8, weight="bold")
            face = (TEAL if l != 3 else PURPLE) if j == 3 else ("#e4f3ef" if l != 3 else "#f1ebf6")
            a.add_patch(Rectangle((x, v - 7.5), 49, 15, ec="none", fc=face))
            a.text(
                x + 24.5,
                v,
                f"{u:.5f}",
                va="center",
                ha="center",
                color="white" if j == 3 else INK,
                weight="bold" if j == 3 else "normal",
                fontsize=7.9,
            )
    pl.save("trace", rows=[["a", "b"], ["c", "d"]], cols=[["a", "c"], ["b", "d"]])
