"""Reference and estimated masses for the median-error example."""

from figstyle import CHIP, FORMS, HUE, INK, Plate, Rectangle, clean, csv, grid, np, pd


def draw():
    a = csv("composition_counts")
    v = a.plane.to_numpy()
    z = v[a.observed]
    freq = a[FORMS].to_numpy()
    cells = csv("composition_cells")
    assert cells.field.unique().item() == 258
    xy = pd.MultiIndex.from_product([range(3), FORMS, FORMS], names=["source", "row", "column"])
    arr = cells.set_index(xy.names).loc[xy, "connected"].to_numpy().reshape(3, 5, 5)
    from matplotlib.ticker import StrMethodFormatter

    p = Plate(269)
    p.tag("a", 1.5, 7.2)
    for x, r in zip([63, 120, 192, 266, 341], range(5)):
        p.key(x, 7, CHIP[r], FORMS[r])
    p.key(419, 7, INK, "Input", "v", 4.5)
    ax = p.axis("a", 43, 21, 420, 64)
    b = 0
    xx = np.arange(len(v))
    for r in [4, 3, 2, 1, 0]:
        ax.bar(xx, freq[:, r], bottom=b, color=CHIP[r], width=0.88)
        b = b + freq[:, r]
    for x0 in z:
        ax.axvspan(x0 - 0.48, x0 + 0.48, color="#E5ECF5", lw=0, zorder=0)
    ax.scatter(z, b[z] + 260, c=INK, s=12, marker="v", lw=0, clip_on=False)
    top = int(np.ceil(max(b.max(), b[z].max() + 480) / 1000)) * 1000
    ax.set(
        ylim=(0, top),
        xlim=(-0.7, len(v) - 0.3),
        ylabel="Oil (pixels)",
        xticks=xx[::2],
        yticks=np.arange(0, top + 1, 1000),
    )
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    grid(ax)
    ax.set_xlabel("Section")
    for k, (x, tag) in enumerate(zip([43, 192, 341], "bcd")):
        p.tag(tag, 1.5 if k == 0 else x - 13, 112)
        ax = p.axis(tag, x, 118, 122, 122)
        dat = arr[k] * 1.0e4
        val = np.log1p(dat) / np.log(650)
        ax.imshow(val, vmin=0, vmax=1, cmap=HUE, extent=(-0.5, 4.5, 4.5, -0.5))
        for i in range(5):
            for j in range(5):
                u = dat[i, j]
                txt = f"{u:.1f}" if u >= 0.05 else ("<0.1" if u > 0 else "0")
                ax.text(
                    j,
                    i,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=7.25,
                    color="white" if val[i, j] > 0.55 else INK,
                )
            ax.add_patch(
                Rectangle((i - 0.50, -0.67), 1, 0.12, clip_on=False, facecolor=CHIP[i], ec="none")
            )
            ax.add_patch(
                Rectangle((-0.67, i - 0.5), 0.12, 1, clip_on=False, facecolor=CHIP[i], ec="none")
            )
        for j in range(4):
            ax.axhline(j + 0.5, color="white", lw=0.82)
            ax.axvline(j + 0.5, color="white", lw=0.82)
        ax.set_xticks([])
        ax.set_yticks(np.arange(5), FORMS if k == 0 else [])
        ax.tick_params(axis="y", pad=6, labelsize=7.85)
        clean(ax)
        for ix, iy in [(3, 4), (4, 3)]:
            ax.add_patch(
                Rectangle(
                    (ix - 0.46, iy - 0.46), 0.92, 0.92, ec="#B51965", lw=0.92, fc="none", zorder=5
                )
            )
        p.text(x + 61, 249, ["Volume", "Known links", "OilSpan"][k], size=7.95, color=INK)
        e = np.abs(arr[k] - arr[0]).sum()
        p.text(
            x + 61, 262, rf"$\Sigma$ {arr[k].sum():.3f}" + (f"     $L_1$ {e:.4f}" if k else ""), 8.2
        )
    p.save("composition", rows=[["b", "c", "d"]], cols=[])
