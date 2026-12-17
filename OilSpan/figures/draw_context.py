"""The same pair scored with and without the surrounding volume."""

from scipy.ndimage import label

from figstyle import INK, PURPLE, TEAL, Plate, csv, grid, halo, np, to_rgb, volume
from graph import label_slices
from surface import render


def draw():
    r = csv("context_example").iloc[0]
    v = volume("WI", 757, 192, 512, 320)
    assert r["group"] == "WI" and r.field == 70 and r.i == 2 and r.j == 6
    full = label(v >= 3)[0]
    crop = label(v[:, 160:, :160] >= 3)[0]
    body = full == int(r.component)
    slabs = label_slices(v[::8, 160:, :160])[0]
    one, two = np.zeros_like(body), np.zeros_like(body)
    one[:, 160:, :160] = crop == int(r.piece1)
    two[:, 160:, :160] = crop == int(r.piece2)
    extra = body & ~(one | two)
    assert not extra[:, 160:, :160].any()
    assert one.sum() == 1574 and two.sum() == 3964 and extra.sum() == 13690
    assert np.all(one[::8, 160:, :160][slabs == 3]) and np.all(two[::8, 160:, :160][slabs == 7])
    teal, violet, steel = TEAL, PURPLE, "#6384aa"
    plate = Plate(244)
    plate.tag("a", 1.5, 7.2)
    for j, (name, c) in enumerate(
        zip(["Droplet (X)", "Cluster (Y)", "Beyond the cut"], [teal, violet, steel])
    ):
        plate.key([93, 181, 266][j], 6, c, name)
    plate.line(366, 6, 381, 6, color=INK, lw=0.85, ls=(0, (3, 2)))
    plate.text(387, 6, "Field edge", align="left", size=7.65)
    # All five sections from the same depth interval. Show the split in native pixels.
    for j, z in enumerate(range(0, 33, 8)):
        xpos = 3 + 93.5 * j
        box = (z, slice(98, 190), slice(71, 163))
        cc = np.zeros((92, 92, 3))
        cc[:] = to_rgb("#f0f3f7")
        cc[v[box] >= 3] = to_rgb("#cbd2d7")
        cc[extra[box]] = to_rgb(steel)
        cc[one[box]] = to_rgb(teal)
        cc[two[box]] = to_rgb(violet)
        ax = plate.axis("z" + str(z), xpos, 15, 89, 89, True)
        ax.imshow(cc, extent=(-0.5, 91.5, 91.5, -0.5), aspect="auto")
        ax.axhline(61.5, color="white", lw=1.65)
        ax.axhline(61.5, color=INK, lw=0.8, ls=(0, (2.7, 1.55)))
        ax.text(3, 7.7, "z = " + str(z), size=7.65, color=INK, path_effects=halo(w=1.8))
        if j == 0:
            ax.plot([5, 5 + 250 / 13.25], [85, 85], lw=2.15, color=INK, solid_capstyle="butt")
            ax.text(5, 80, "250 µm", size=7.35)
    plate.tag("b", 1.5, 116)
    plate.tag("c", 238.5, 116)
    img, proj, scale = render(
        [(one, teal), (two, violet), (extra, steel)], az=1, elev=47, roll=0, width=1720, ss=2
    )
    hh, ww = img.shape[:2]
    width = min(145, 124 * ww / hh)
    height = width * hh / ww
    x0 = 3 + (145 - width) / 2
    ax = plate.axis("body", x0, 116 + (124 - height) / 2, width, height, True)
    ax.imshow(img, extent=(0, ww, hh, 0), aspect="auto", interpolation="antialiased")
    for j, (s, val, c) in enumerate([("Cropped", r.pi, PURPLE), ("Wider", r.pw, TEAL)]):
        y = 143 + 50 * j
        plate.text(183, y, s, size=8.45)
        plate.text(183, y + 15.5, f"{val:.3f}", size=13.1, bold=True, color=c)
    plate.line(155, 176, 211, 176)
    plate.key(301, 116, PURPLE, "Cropped", "s", 5.4)
    plate.key(370, 116, TEAL, "Wider", "s", 5.4)
    s = plate.axis("contexts", 274, 129, 172, 87)
    d = csv("context_rocks").set_index("plug").loc[["Post", "aB", "aK"]]
    s.set(
        xlim=(-0.02, 1.18),
        ylim=(2.52, -0.52),
        yticks=[0, 1, 2],
        yticklabels=["P", "B1", "K"],
        xticks=np.linspace(0, 1, 5),
        xlabel="Predicted connection probability",
    )
    s.tick_params(axis="y", length=0, pad=4)
    s.set_xticklabels(["0", ".25", ".50", ".75", "1"])
    s.spines["left"].set_visible(False)
    grid(s, "x")
    for j, u in enumerate(d.itertuples()):
        for k, (x, c) in enumerate([(u.small_pos_turn, PURPLE), (u.wide_pos_turn, TEAL)]):
            yy = j + (k - 0.5) * 0.41
            s.barh(yy, 1, height=0.325, color="#EDF2F6", zorder=1)
            s.barh(yy, x, height=0.325, color=c, zorder=3)
            s.text(
                1.035, yy, f"{x:.3f}", color=c, fontsize=7.65, weight="bold", va="center", ha="left"
            )
    row = [f"z{v}" for v in range(0, 33, 8)]
    plate.save("context", rows=[row], labels=row)
