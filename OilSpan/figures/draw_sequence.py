"""Matched positions in the carbonate plug. Surfaces use the complete local oil mask."""

from itertools import product

import cv2
from scipy import ndimage as ndi

import surface
from figstyle import INK, PURPLE, TEAL, Plate, csv, grid, np, volume


def render_mask(mask, tag, sz=780):
    z, y, x = mask.shape
    L, k = ndi.label(mask)
    sizes = np.bincount(L.ravel())[1:]
    biggest = 1 + np.argmax(sizes)
    rot = surface.orientation(-12, 33)
    lim = np.array(list(product([-0.5, z - 0.5], [-0.5, y - 0.5], [-0.5, x - 0.5]))) @ rot
    lo, hi = lim[:, :2].min(0), lim[:, :2].max(0)
    mult = (sz - 4) / (hi[0] - lo[0])
    h = int(np.ceil((hi[1] - lo[1]) * mult + 4))
    ss = 2
    img = np.broadcast_to(np.ones(3, "f"), (h * ss, sz * ss, 3)).copy()
    depth = np.full(img.shape[:2], -1e9)
    for body, col in [(L == biggest, "#038f8b"), ((L > 0) & (L != biggest), "#a4afc8")]:
        if not body.any():
            continue
        v, faces, shades = surface.surface(body, rot, col)
        surface._draw(((v - np.r_[lo, 0]) * mult + 2) * ss - 0.5, faces, shades, depth, img)
    raster = cv2.resize(np.clip(img, 0.0, 1.0), (sz, h), interpolation=cv2.INTER_AREA)
    return raster, k, sizes.max() / sizes.sum(), lim[:, :2] * mult + 2 - lo * mult, mult


def draw():
    rows = csv("sequence_location")
    ORDER = rows.stage.tolist()
    store = []
    for rec in rows.itertuples():
        mask = volume(rec.stage, rec.z, rec.y + 192, rec.x + 192) >= 3
        img, k, share, points, scale = render_mask(mask, rec.stage)
        assert k == rec.components and mask.sum() == rec.voxels
        np.testing.assert_allclose(share, rec.largest, atol=1.0e-9)
        store.append(img)
    z = {"imgs": np.stack(store), "scale": scale}
    t = csv("sequence_panels").rename(columns={"value": "estimate"})
    source = csv("sequence_depth")
    stage = ["Oil", "Water", "0.06%", "0.12%"]
    p = Plate(286)
    p.tag("a", 1.5, 7.2)
    p.key(118, 7, TEAL, "Largest body")
    p.key(214, 7, "#a4afc8", "Other oil")
    pix = 110 / 780 * float(z["scale"]) * 500 / 13.25
    p.line(304, 7, 304 + pix, 7, color=INK, lw=1.5)
    p.text(315 + pix, 7, "500 µm", align="left", size=7.7)
    a = p.axis("a", 0, 15, 470, 83, True)
    a.set(xlim=(0, 470), ylim=(83, 0))
    w, h = 110, 110 * z["imgs"].shape[1] / 780
    for i, im in enumerate(z["imgs"]):
        x = 3 + 117.7 * i
        a.imshow(im, extent=(x, x + w, h, 0), interpolation="none", aspect="auto")
        p.text(x + 35, 100, stage[i], size=7.95)
        p.text(x + 79, 100, f"{rows.largest.iloc[i] * 100:.1f}%", 8.1, bold=True, color=TEAL)
    p.tag("b", 1.5, 128)
    p.tag("c", 238.5, 128)
    p.key(83, 114, INK, "Reference", marker="o", w=4.5)
    p.key(165, 114, TEAL, "OilSpan", marker="s", w=4.7)
    p.key(231, 114, PURPLE, "Measured forms", marker="^", w=5)
    p.line(327, 114, 341, 114, color="#acbdcb", lw=0.8)
    p.key(334, 114, "#acbdcb", "", marker="o", w=3.0)
    p.text(345, 114, "Depth mean", align="left", size=7.65)
    for letter, left, m, label, ticks, lim in [
        ("b", 0, "connected", "Connected oil pairs (%)", [20, 30, 40, 50, 60], (16, 64)),
        ("c", 237.5, "mixratio", "Unlike forms (%)", [20, 30, 40, 50], (15, 55)),
    ]:
        ax = p.axis(letter, left + 35, 129, 195, 93)
        ax.set_xlim(-0.43, 3.43)
        ax.set_ylim(*lim)
        ax.set_xticks(range(4), stage)
        ax.tick_params(axis="x", length=0, pad=3)
        ax.set_ylabel(label, labelpad=2, fontsize=7.75)
        ax.set_yticks(ticks)
        grid(ax)
        ax.axvspan(0.99, 2.01, color="#E2F4F0", zorder=0, lw=0)
        aligned = source.pivot(index="z", columns="group", values="connected")[ORDER]
        assert aligned.shape == (6, 4)
        if m == "mixratio":
            aligned = source.pivot(index="z", columns="group", values="mixed")[ORDER] / aligned
        assert np.isfinite(aligned).all().all()
        for _, series in aligned.iterrows():
            ax.plot(
                range(4),
                100 * series.to_numpy(),
                color="#B6C4D1",
                lw=0.56,
                marker="o",
                ms=2.9,
                mew=0,
                zorder=2,
            )
        for r, (method, c, mk, style) in enumerate(
            [("stack", INK, "o", "-"), ("graph", TEAL, "s", "--"), ("measured", PURPLE, "^", ":")]
        ):
            tab = t[(t.method == method) & (t.measure == m)].set_index("stage").loc[ORDER]
            y = 100 * tab.estimate.to_numpy()
            ax.plot(
                np.arange(4) + (r - 1) * 0.045,
                y,
                marker=mk,
                color=c,
                ms=4.8 if r == 0 else 4.2,
                ls=style,
                lw=1.08,
                mfc="white" if r == 0 else c,
                mec=c,
                mew=0.95 if r == 0 else 0.55,
                zorder=4,
            )
            p.key(left + 22, 247 + r * 14, c, "", mk, w=4.4)
            for j, val in enumerate(y):
                p.text(
                    left + 35 + 195 * (j + 0.43) / 3.86,
                    247 + r * 14,
                    f"{val:.2f}",
                    color=c,
                    bold=r == 1,
                    size=7.95,
                )
        p.line(left + 6, 237, left + 230, 237)
        p.line(left + 6, 283, left + 230, 283)

    p.save("sequence", rows=[["b", "c"]])
