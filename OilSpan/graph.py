"""All predictor features are functions of observed 2D section arrays only."""

import numpy as np
import cv2
from numba import njit

cv2.setNumThreads(1)
NODE = [
    "log_area",
    "log_radius",
    "log_radius_pitch",
    "log_radius_field",
    "log_perimeter",
    "roundness",
    "occupancy",
    "elongation",
    "inradius",
    "mean_thickness",
    "width_pitch",
    "log_pore",
    "oil_pore",
    "rock_contact",
    "water_contact",
    "edge_contact",
    "near_rock",
    "near_water",
    "near_oil",
    "far_rock",
    "far_water",
    "far_oil",
    "plane_oil",
    "plane_pore",
    "step",
    "end",
    "truncation",
]
EDGE = [
    "same",
    "log_separation",
    "log_separation_norm",
    "min_norm",
    "log_min",
    "min_vs_width",
    "separation_radii",
    "abs_log_area",
    "overlap",
    "dice",
    "alignment",
    "relative_axis",
    "dir0",
    "dir1",
    "proj_rock",
    "proj_water",
    "proj_oil",
    "proj_depth",
]
BINS = ["frac0", "frac25", "frac50", "frac100", "frac200", "prox", "nearest"]
EDGE = EDGE + ["max_" + b for b in BINS] + ["min_" + b for b in BINS]
TRI = ["other_same", "cos", "rel_z", "dist", "radius", "hit", "near"]


def label_slices(sections):
    images = []
    rows = []
    pos = []
    n = 0
    for s, im in enumerate(sections):
        m, g, b, c = cv2.connectedComponentsWithStats((im >= 3).astype("u1"), connectivity=4)
        g[g > 0] += n
        images.append(g)
        if m > 1:
            rows.append(b[1:])
            pos.append(np.c_[np.full(m - 1, s), c[1:, 1], c[1:, 0]])
        n += m - 1
    if not rows:
        return np.stack(images), np.empty((0, 5), int), np.empty((0, 3))
    return np.stack(images), np.concatenate(rows), np.concatenate(pos)


@njit(cache=True)
def _accum(s, k, g, d, y0, x0, z, n, a, ref, signed, slab):
    # Fraction of each component near the given island, projected phase and signed distance.
    for y in range(d.shape[0]):
        for x in range(d.shape[1]):
            jj = y + y0
            ii = x + x0
            h = d[y, x]
            if h > 3 * slab:
                continue
            for nearby_plane in range(max(0, z - 1), min(g.shape[0], z + 2)):
                j = g[nearby_plane, jj, ii] - 1
                if j < 0 or j == k:
                    continue
                if h < a[k, j, 6]:
                    a[k, j, 6] = h
                a[k, j, 5] += np.exp(-h / slab)
                if h <= 2 * slab:
                    a[k, j, 4] += 1
                if h <= slab:
                    a[k, j, 3] += 1
                if h * 2 <= slab:
                    a[k, j, 2] += 1
                if h * 4 <= slab:
                    a[k, j, 1] += 1
                if h == 0:
                    a[k, j, 0] += 1
            if h == 0:
                for nearby_plane in range(max(0, z - 1), min(g.shape[0], z + 2)):
                    b = min(3, s[nearby_plane, jj, ii])
                    if b > 0:
                        ref[k, nearby_plane - z + 1, b - 1] += 1
                    ref[k, nearby_plane - z + 1, 3] += np.tanh(signed[nearby_plane, jj, ii] / slab)


def distance(m):
    return cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def boxmean(m, r):
    return cv2.boxFilter(m.astype("f"), -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_CONSTANT)


def extract(sections, pitch):
    """Unweighted topology. Holes in the oil map and background are never filled."""
    s = np.ascontiguousarray(sections, dtype="u1")
    m, h, w = s.shape
    g, boxes, pos = label_slices(s)
    n = len(pos)
    z = pos[:, 0].astype(np.int64)
    count = np.bincount(z, minlength=m)
    a = boxes[:, 4].astype(float)
    radius = np.sqrt(a / np.pi)
    nodes = np.zeros((n, len(NODE)), np.float32)
    forms = np.zeros((n, 5), np.float32)
    axis = np.zeros((n, 2))
    strength = np.zeros(n)
    rep = np.zeros(n, np.int64)
    aux = np.zeros((n, n, len(BINS)), "f")
    aux[:, :, 6] = np.inf
    ref = np.zeros((n, 3, 4), "f")
    s3 = np.minimum(s, 3)
    po = s >= 2
    signed = np.stack([distance(x >= 3) - distance(x < 3) for x in s])
    pad = 3 * pitch
    off = 0
    for r, amt in enumerate(count):
        if not amt:
            continue
        P = distance(po[r])
        U = s3[r]
        fg = U == 3
        f_oil = fg.mean()
        f_pore = po[r].mean()
        ctx = []
        for scale in (max(2, pitch // 2), 2 * pitch):
            for phase in (1, 2, 3):
                ctx.append(boxmean(U == phase, scale))
        # Boundary contact counts use only the four faces in the measured plane.
        nbrs = np.pad(U, 1, mode="constant")
        for k in range(off, off + amt):
            x, y, bw, bh, ar = map(int, boxes[k])
            crop = g[r, y : y + bh, x : x + bw] == k + 1
            yy, xx = np.where(crop)
            yy += y
            xx += x
            rep[k] = yy[0] * w + xx[0]
            forms[k] = np.bincount(s[r, yy, xx] - 3, minlength=5) / ar
            d1 = distance(np.pad(crop, 1))
            ins = d1[1:-1, 1:-1][crop]
            pc = P[yy, xx]
            nbr = np.bincount(
                np.r_[
                    nbrs[yy, xx + 1], nbrs[yy + 2, xx + 1], nbrs[yy + 1, xx], nbrs[yy + 1, xx + 2]
                ],
                minlength=4,
            )
            peri = nbr[:3].sum()
            # This feature measures truncation by the array faces alone. In particular,
            # zeros inside a segmented field need no separate exterior indicator.
            boundary = (
                np.count_nonzero(yy == 0)
                + np.count_nonzero(yy == h - 1)
                + np.count_nonzero(xx == 0)
                + np.count_nonzero(xx == w - 1)
            )
            cx, cy = xx - pos[k, 2], yy - pos[k, 1]
            mxx, myy, mxy = cx @ cx / ar, cy @ cy / ar, cx @ cy / ar
            theta = 0.5 * np.arctan2(2 * mxy, mxx - myy)
            axis[k] = np.cos(theta), np.sin(theta)
            ecc = strength[k] = np.hypot(mxx - myy, 2 * mxy) / (mxx + myy + 1 / 6)
            pooled = [c[yy, xx].mean() for c in ctx]
            nodes[k] = [
                np.log1p(ar),
                np.log1p(radius[k]),
                np.log(radius[k] / pitch),
                np.log(radius[k] / w),
                np.log(peri),
                4 * np.pi * ar / peri**2,
                ar / (bw * bh),
                ecc,
                ins.max() / max(radius[k], 1),
                ins.mean() / max(radius[k], 1),
                np.log1p(ins.max() / pitch),
                np.log1p(pc.mean()),
                ins.mean() / max(pc.mean(), 1.0),
                nbr[1] / peri,
                nbr[2] / peri,
                boundary / peri,
                *pooled,
                f_oil,
                f_pore,
                np.log(pitch),
                int(r == 0 or r == m - 1),
                int(x == 0 or y == 0 or x + bw == w or y + bh == h),
            ]
            yy0 = max(0, y - pad)
            xx0 = max(0, x - pad)
            d = distance(g[r, yy0 : y + bh + pad, xx0 : x + bw + pad] != k + 1)
            _accum(s3, k, g, d, yy0, xx0, r, n, aux, ref, signed, pitch)
        off += amt
    i, j = np.nonzero(np.triu(np.isfinite(aux[:, :, 6]), 1))
    if n:
        aux[:, :, :6] /= a[None, :, None]
        ref /= a[:, None, None]
    dmin = aux[i, j, 6].copy()
    assert np.allclose(dmin, aux[j, i, 6], atol=2e-5)
    aux[:, :, 6] = np.exp(-aux[:, :, 6] / pitch)
    dz = z[j] - z[i]
    r1 = ref[i, dz + 1]
    r2 = ref[j, 1 - dz]
    dx = pos[i, 2] - pos[j, 2]
    dy = pos[i, 1] - pos[j, 1]
    sep = np.hypot(dx, dy)
    uv = np.c_[dx, dy] / np.maximum(sep[:, None], 1e-6)

    def al(k):
        return strength[k] * (2 * np.sum(uv * axis[k], axis=1) ** 2 - 1)

    ali, alj = al(i), al(j)
    si, sj = radius[i], radius[j]
    mass = aux[i, j, 0] * a[j]
    ed = np.column_stack(
        [
            dz == 0,
            np.log1p(sep),
            np.log1p(sep / pitch),
            dmin / pitch,
            np.log1p(dmin),
            np.log1p(dmin / np.minimum(si, sj)),
            np.log1p(sep / (si + sj)),
            abs(np.log(a[i] / a[j])),
            np.log1p(mass),
            2 * mass / (a[i] + a[j]),
            strength[i] * strength[j] * (2 * (axis[i] * axis[j]).sum(1) ** 2 - 1),
            ali * alj,
            np.minimum(ali, alj),
            np.maximum(ali, alj),
            0.5 * (r1 + r2),
            np.maximum(aux[i, j], aux[j, i]),
            np.minimum(aux[i, j], aux[j, i]),
        ]
    ).astype("f")
    assert ed.shape == (len(i), len(EDGE))
    if not np.isfinite(nodes).all() or not np.isfinite(ed).all():
        raise ValueError("nonfinite graph")
    # Components and their representatives are ordered by plane and component label.
    return dict(
        a=a.astype("f"),
        x=nodes,
        form=forms,
        pos=pos.astype("f"),
        rep=rep.astype("i"),
        ij=np.stack((i, j), 1).astype("i"),
        e=ed,
        nz=m,
        pitch=pitch,
        width=w,
    )
