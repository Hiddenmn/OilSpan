"""The two reference bodies, the measured sections and the cross-form frequencies."""

from scipy import ndimage as ndi

from figstyle import (
    CHIP,
    FORMS,
    HUE,
    INK,
    OIL,
    PURPLE,
    TEAL,
    Plate,
    clean,
    csv,
    field,
    halo,
    np,
    plt,
    to_rgb,
)
from surface import render


def draw():
    d = field()
    x = d["cube"]
    nodes = csv("sections_nodes")
    abc = ["D", "A", "B"]
    assert nodes.name.to_list() == abc
    idx = nodes.node.to_numpy(int)
    P = nodes[["p_D", "p_A", "p_B"]].to_numpy()
    t = nodes.component.to_numpy(int)
    L, n = ndi.label(x >= 3)
    zyx = d["pos"][idx] * [8, 1, 1]
    lab = d["ids"]
    for i, (z, y, u), comp in zip(idx, zyx, t, strict=True):
        assert np.all(L[int(z)][lab[int(z) // 8] == i + 1] == comp)
    cmap = np.array([to_rgb(c) for c in ["#fafbfc", "#e6e9ea", "#fcfcfc"] + CHIP])
    pl = Plate(290)
    pl.tag("a", 1.5, 7.2)
    for j, (col, tag) in enumerate(zip(CHIP, FORMS)):
        pl.key([108, 154, 211, 270, 331][j], 7.7, col, tag)
    left = 3
    wt = 90.8
    gap = 2.5
    x0 = 24
    wd = 96
    for k, im in enumerate(x[::8]):
        mid = left + k * (wt + gap)
        ax = pl.axis("plane" + str(k), mid, 30, wt, wt, True)
        pl.text(mid + wt / 2, 21.6, "z = " + str(k * 8), size=8)
        ax.imshow(
            cmap[im[:wd, x0 : x0 + wd]],
            extent=(x0 - 0.5, x0 + wd - 0.5, wd - 0.5, -0.5),
            interpolation="nearest",
            aspect="auto",
        )
        for tag, i, (z, y, u) in zip(abc, idx, zyx):
            if z != k * 8:
                continue
            assert np.all(im[lab[k] == i + 1] == 3 + d["form"][i].argmax())
            ax.plot(
                u,
                y,
                ["o", "^", "s"][abc.index(tag)],
                ms=4.35,
                mfc="white",
                mec=INK,
                mew=0.65,
                zorder=5,
            )
        if k == 0:
            ax.plot(
                [x0 + 6, x0 + 6 + 250 / 13.25],
                [wd - 6] * 2,
                color="white",
                lw=3.9,
                solid_capstyle="butt",
            )
            ax.plot(
                [x0 + 6, x0 + 6 + 250 / 13.25],
                [wd - 6] * 2,
                color=INK,
                lw=2.05,
                solid_capstyle="butt",
            )
            ax.text(x0 + 6, wd - 10, "250 µm", ha="left", fontsize=6.9, path_effects=halo(w=2.1))
    for i, (mark, xx) in enumerate(zip(["o", "^", "s"], [78, 103, 199])):
        pl.key(xx, 134, INK, abc[i], marker=mark, w=4.5)
    pl.tag("b", 1.5, 134)
    pl.tag("c", 238.5, 134)
    pl.key(26, 134, TEAL, "Body 1", marker="o")
    pl.key(148, 134, PURPLE, "Body 2", marker="o")
    # Both entire finite-window bodies shown. Position markers project actual sampled centroids.
    img, proj, scale = render([(L == t[0], OIL), (L == t[2], PURPLE)], -40, 32, 0, width=1840, ss=2)
    h, w = img.shape[:2]
    cw = min(216, 129 * w / h)
    ch = cw * h / w
    ax = pl.axis("b", 9 + (216 - cw) / 2, 144 + (129 - ch) / 2, cw, ch, True)
    ax.imshow(img, extent=(0, w, h, 0), interpolation="antialiased", aspect="auto")
    for q in range(len(abc)):
        u, v = proj(zyx[q])
        ax.plot(u, v, ["o", "^", "s"][q], ms=4.35, mfc="white", mec=INK, mew=0.65, zorder=5)
    pl.text(64, 284.5, f"P(D–A)   {P[0, 1]:.3f}", bold=True, color=TEAL)
    pl.text(162, 284.5, f"P(D–B)   {P[0, 2]:.3f}", bold=True, color=PURPLE)
    m = csv("sections_frequency").set_index("mark").loc[FORMS]
    p = 100 * m[FORMS].to_numpy() / m.N.to_numpy()[:, None]
    ax = pl.axis("c", 289, 149, 176, 124)
    ax.imshow(p, cmap=HUE, vmin=0, vmax=80, aspect="auto", rasterized=True)
    ax.set_xticks(range(5), FORMS)
    ax.set_yticks(range(5), FORMS)
    clean(ax)
    for i in range(5):
        for j in range(5):
            ax.text(
                j,
                i,
                f"{p[i, j]:.1f}%",
                ha="center",
                va="center",
                fontsize=8.1,
                weight="bold" if (i, j) == (2, 4) else "normal",
                color="white" if p[i, j] > 48 else INK,
            )
    for k in np.arange(0.5, 4, 1):
        ax.axvline(k, color="w", lw=1.3)
        ax.axhline(k, color="w", lw=1.3)
    ax.add_patch(plt.Rectangle((3.54, 1.54), 0.92, 0.92, ec="#AA205B", fc="none", lw=0.8))
    pl.save("sections", rows=[["plane" + str(k) for k in range(5)]], cols=[])
