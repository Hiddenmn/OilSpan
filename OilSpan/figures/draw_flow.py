"""Trace the same 81-island field through the mask and form estimators."""

from decode_order import _gaec
from matplotlib.patches import PathPatch, Polygon
from matplotlib.path import Path
from matplotlib.transforms import Affine2D

from figstyle import (
    CHIP,
    FORMS,
    HUE,
    INK,
    MUTED,
    OIL,
    PURPLE,
    TEAL,
    Circle,
    FancyArrowPatch,
    Plate,
    Rectangle,
    activations,
    np,
    to_rgb,
)


def draw():
    d = activations()
    P, M, U = d["P"], d["mass"], d["U"]
    assert P.shape == (81, 81) and M.shape == (81, 5) and U.shape == (5, 5)
    np.testing.assert_allclose(M.T @ P @ M, U, atol=1e-11)
    ii, jj = np.triu_indices(len(P), 1)
    z = d["pos"][:, 0]
    w = d["area"] * np.where((z == 0) | (z == 4), 0.5, 1.0)
    np.testing.assert_allclose((w / w.sum()) @ P @ (w / w.sum()), d["gamma"], atol=1e-7)
    group = _gaec(np.column_stack((ii, jj)), w / w.sum(), P[ii, jj])
    order = np.lexsort((np.arange(len(z)), group, -np.bincount(group, weights=w)[group]))
    height = 217
    p = Plate(height)
    a = p.axis("a", 0, 0, 470, height, True)
    a.set(xlim=(0, 470), ylim=(height, 0))
    steel = "#384D68"
    ground = "#EFF2F7"

    def value(x, y, text, col=INK, size=8, bold=False, **opts):
        a.text(
            x,
            y,
            text,
            color=col,
            fontsize=size,
            fontweight="bold" if bold else "normal",
            va="center",
            ha="center",
            zorder=30,
            **opts,
        )

    def rect(x, y, w, h, fc, ec="none", lw=0.5, **opts):
        a.add_patch(Rectangle((x, y), w, h, ec=ec, lw=lw, fc=fc, **opts))

    def line(x, y, u, v, c=steel, lw=0.84, **opts):
        a.plot([x, u], [y, v], color=c, lw=lw, **opts)

    def arrow(x, y, u, v, c=steel, ms=6.0):
        a.add_patch(
            FancyArrowPatch(
                (x, y),
                (u, v),
                arrowstyle="-|>",
                shrinkA=0,
                shrinkB=0,
                mutation_scale=ms,
                color=c,
                lw=0.93,
                zorder=6,
            )
        )

    def raster(x, y, w, h, img, **kw):
        a.imshow(img, extent=(x, x + w, y + h, y), aspect="auto", interpolation="nearest", **kw)

    def dot(x, y, r=1.6, colour=steel):
        a.add_patch(Circle((x, y), r, fc=colour, ec="none", zorder=6))

    # The two branches use the same sections. Only the lower branch sees form identities.
    for t in reversed(range(5)):
        plane = np.array([to_rgb(c) for c in [ground] * 3 + CHIP])[d["sampled"][t]]
        affine = Affine2D.from_values(57, 10.5, -20, 39, 22, 4 + t * 33)
        corners = affine.transform([[0, 0], [1, 0], [1, 1], [0, 1]])
        face = a.imshow(
            np.dstack([plane, np.ones(plane.shape[:2])]),
            extent=(0, 1, 1, 0),
            aspect="auto",
            interpolation="nearest",
            transform=affine + a.transData,
            zorder=18 - 2 * t,
        )
        face.set_clip_path(Polygon(corners, transform=a.transData))
        a.add_patch(Polygon(corners, ec="#8ca1b4", fc="none", lw=0.55, zorder=19 - 2 * t))
    value(40, 193.5, r"$5\,\times\,160\,\times\,160$", MUTED, 7.5)
    line(78, 97.5, 85, 97.5)
    line(85, 22.5, 85, 176)
    dot(85, 97.5)
    for y in (22.5, 68.5, 129, 176):
        arrow(85, y, 92, y, ms=4.8)

    # The selected island and the aligned pair crop are two distinct encoder inputs.
    mask = d["node"]
    single = np.full((*mask.shape, 3), to_rgb(ground))
    single[mask >= 2] = to_rgb("#bacbd7")
    single[(mask & 1) > 0] = to_rgb(TEAL)
    pair = np.array([to_rgb(c) for c in [ground, OIL, PURPLE, INK]])[d["link"] & 3]
    for y, image, key in ((22.5, single, "nodef"), (68.5, pair, "linkf")):
        raster(95, y - 18, 36, 36, image)
        arrow(133.5, y, 141, y, ms=4.8)
        for k, channel in enumerate(d[key][:4]):
            scale = max(np.ptp(channel), 1e-12)
            r = (channel - channel.min()) / scale
            raster(
                143.5 + (k % 2) * 18.6,
                y - 18 + 18.6 * (k // 2),
                17.4,
                17.4,
                r,
                cmap=HUE,
                vmin=0.0,
                vmax=1.0,
            )
        line(182, y, 187, y)
    line(187, 22.5, 187, 68.5)
    dot(187, 45.5)
    arrow(187, 45.5, 197, 45.5)
    # Local subgraph from the last three observed planes of the field.
    pos = {
        34: (207, 29),
        37: (207, 67),
        48: (230, 13),
        53: (230, 45.5),
        56: (230, 78),
        64: (253, 9),
        70: (253, 33),
        72: (253, 58),
        74: (253, 82),
    }
    labels = {34: "U", 48: "V", 53: "D", 64: "A", 72: "B"}
    for (i, j), kept, h in sorted(
        zip(d["ij"], d["keep"], d["hazard"]), key=lambda row: bool(row[1])
    ):
        if i not in pos or j not in pos:
            continue
        col = (TEAL if np.exp(-sum(h)) >= 0.5 else PURPLE) if kept else "#a6b6c6"
        bend = 0.34 if pos[i][0] == pos[j][0] else 0
        a.add_patch(
            FancyArrowPatch(
                pos[i],
                pos[j],
                arrowstyle="-",
                connectionstyle=f"arc3,rad={bend}",
                lw=1.84 if kept else 0.58,
                linestyle="-" if kept else (0, (2.5, 2.2)),
                color=col,
                shrinkA=6.4 if i in labels else 3.4,
                shrinkB=6.4 if j in labels else 3.4,
                zorder=2 if kept else 1,
            )
        )
    for j, (x, y) in pos.items():
        h = labels.get(j, "")
        a.add_patch(
            Circle(
                (x, y), 6.7 if h else 3.7, fc=INK if h else "#c9d8e4", ec="white", lw=0.7, zorder=5
            )
        )
        if h:
            value(x, y, h, "white", 7.5, True)
    for x, z0 in zip((207, 230, 253), (16, 24, 32)):
        value(x, 92.3, str(z0), MUTED, 7.5)
    arrow(261, 45.5, 272, 45.5)

    # Matrix rows are ordered once and shared across the two estimators.
    raster(275, 12, 68, 68, P[order][:, order], vmin=0.0, vmax=1.0, cmap=HUE)
    rect(275, 12, 68, 68, "none", "#bacbd8", 0.42)
    value(309, 6.0, r"$P\ (81\times81)$", size=7.8)
    raster(275, 84, 68, 3.8, np.linspace(0, 1, 256)[None, :], cmap=HUE, vmin=0.0, vmax=1.0)
    for x, txt in zip((275, 309, 343), ("0", "0.5", "1")):
        value(x, 92.3, txt, MUTED, 7.2)

    def island(idx, x, y, diam, col=None):
        pix = d["ids"][int(z[idx])] == idx + 1
        rr, cc = pix.nonzero()
        pix = pix[rr.min() : rr.max() + 1, cc.min() : cc.max() + 1]
        m, n = pix.shape
        rgba = np.zeros((m, n, 4))
        rgba[pix] = [*to_rgb(col or CHIP[d["marks"][idx].argmax()]), 1.0]
        k = diam / max(m, n)
        raster(x - n * k / 2, y - m * k / 2, n * k, m * k, rgba, zorder=5)

    # Incoming messages use their fitted norms; no synthetic neighbours or links.
    for side, y in enumerate((129, 176)):
        sel = np.flatnonzero((d["receiver"] % 2) == side)
        sel = sel[np.argsort(-d["alpha"][sel])]
        nodes = d["donor"][sel] // 2
        scores = d["alpha"][sel]
        assert np.all(scores > 0) and np.all(d["receiver"][sel] // 2 == 53)
        for k, (idx, s) in enumerate(zip(nodes, scores)):
            n = len(sel) // 2
            x0 = 103 + (k % n) * (38 / (n - 1))
            y0 = y - 13 if k < n else y + 13
            island(idx, x0, y0, 14.5)
            yo = y0 + (6.9 if k < n else -6.9)
            verts = [(x0, yo), (x0 + 4, y + (k // n * 2 - 1) * 1.7), (143, y), (153, y)]
            a.add_patch(
                PathPatch(
                    Path(verts, [Path.MOVETO] + [Path.CURVE4] * 3),
                    fc="none",
                    ec=TEAL if k == 0 else "#879FB2",
                    lw=0.45 + 1.25 * s / scores[0],
                    zorder=3 if k == 0 else 2,
                )
            )
        arrow(152, y, 158, y, ms=4.8)
        island(53, 170, y, 18.5)
        arrow(182, y, 194, y)
        x0 = 197
        f = d["parts"][106 + side]
        for v, c in zip(f, CHIP):
            rect(x0, y - 10, 66 * v, 20, c)
            x0 += 66 * v
        peak = f.argmax()
        mid = 197 + 66 * (f[:peak].sum() + f[peak] / 2)
        value(mid, y, f"{100 * f[peak]:.1f}%", "white", 8.2, True)
        line(266, y, 271, y)
    line(271, 129, 271, 176)
    dot(271, 152.5)
    arrow(271, 152.5, 281, 152.5)
    for j, chip in enumerate(CHIP):
        intensity = np.log1p(1e4 * M[order, j]) / np.log1p(1e4 * M.max())
        cells = 1 - (1 - np.asarray(to_rgb(chip))) * intensity[:, None, None]
        raster(284 + 10.2 * j, 112, 9.1, 81, cells)
        rect(284 + 10.2 * j, 112, 9.1, 81, "none", "#d0dbe4", 0.4)
        rect(284 + 10.2 * j, 109, 9.1, 2.4, chip)
    value(309, 103.7, r"$M^\ast\ (81\times5)$", size=7.8)
    # The measured-area scalar uses P alone. The volume readout needs both P and M*.
    line(346, 23, 353, 23)
    arrow(353, 23, 369, 23)
    dot(353, 23)
    value(417, 15.7, r"$w^{\mathsf{T}}P\,w$", size=9.1)
    value(417, 29.8, rf"$\widehat\Gamma_{{\rm s}} = {d['gamma']:.4f}$", TEAL, 9.3)
    line(337, 152.5, 353, 152.5)
    line(353, 23, 353, 152.5)
    dot(353, 99, 2.0)
    arrow(353, 99, 361, 99, ms=5.5)
    value(417, 159, r"$\widehat U=(M^\ast)^{\mathsf{T}}P\,M^\ast$", size=9.1)
    value(417, 175, rf"$\widehat\Gamma_{{\rm v}} = {U.sum():.4f}$", TEAL, 9.3)
    value(453.5, 45.5, r"$\times\,10^{-4}$", MUTED, 7.8)
    scale = U * 1e4
    for i in range(5):
        rect(363.5, 55 + 17.6 * i, 3.5, 16.8, CHIP[i])
        rect(368 + 20.1 * i, 50.5, 19.3, 3.5, CHIP[i])
    for j in range(5):
        for i in range(5):
            x, y = 368 + 20.1 * j, 55 + 17.6 * i
            num = scale[i, j]
            h = np.log1p(num) / np.log1p(scale.max())
            rect(x, y, 19.3, 16.8, HUE(h))
            value(
                x + 9.65,
                y + 8.4,
                f"{num:.1f}" if num < 100 else f"{num:.0f}",
                "white" if h >= 0.59 else INK,
                7.5,
                i == j,
            )
    for x, form, c in zip((101, 151, 214, 278, 344), FORMS, CHIP):
        p.key(x, 209, c, form, w=6.3, size=8.2)
    p.save("flow")
