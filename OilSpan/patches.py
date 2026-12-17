"""Canonical local views of observed oil for nodes and proposed mergers."""

from pathlib import Path
import numpy as np
from numba import njit
from graph import label_slices, distance

W = 24


@njit(cache=True)
def _add(k, d, x0, y0, g, z, cut, sel):
    for y in range(d.shape[0]):
        for x in range(d.shape[1]):
            h = d[y, x]
            for nearby_plane in range(max(0, z - 1), min(len(g), z + 2)):
                j = g[nearby_plane, y + y0, x + x0] - 1
                if j >= 0 and h <= cut[k, j]:
                    sel[k, j, 0] += y + y0
                    sel[k, j, 1] += x + x0
                    sel[k, j, 2] += 1.0


@njit(cache=True)
def _images(g, boxes, pos, ij, pitch, sel, phase=None, split=False):
    n = len(boxes)
    node = np.zeros((n, W, W), np.uint8)
    edge = np.zeros((len(ij), W, W), np.uint8)
    extra = np.zeros((0 if phase is None else len(ij), W, W), np.uint8)
    m, h, w = g.shape
    for i in range(n):
        x, y, b, box_height, a = boxes[i]
        u = max(b, box_height) / 20.0
        z = int(pos[i, 0])
        for i1 in range(W):
            yy = int(np.floor(y + box_height / 2 + (i1 + 0.5 - W / 2) * u))
            for i2 in range(W):
                xx = int(np.floor(x + b / 2 + (i2 + 0.5 - W / 2) * u))
                if 0 <= xx < w and 0 <= yy < h:
                    node[i, i1, i2] = int(g[z, yy, xx] == i + 1) + 2 * int(g[z, yy, xx] > 0)
                    if phase is not None:
                        val = int(phase[z, yy, xx])
                        node[i, i1, i2] += 4 * int(val == 2) + 8 * max(0, val - 2)
    for k in range(len(ij)):
        i, j = ij[k]
        # Left terminal is the larger island. The sign of the transverse axis is augmented.
        if boxes[i, 4] < boxes[j, 4]:
            i, j = j, i
        zz = int(pos[i, 0])
        zt = int(pos[j, 0])
        x = 0.5 * (sel[i, j, 1] / sel[i, j, 2] + sel[j, i, 1] / sel[j, i, 2])
        y = 0.5 * (sel[i, j, 0] / sel[i, j, 2] + sel[j, i, 0] / sel[j, i, 2])
        ux = pos[j, 2] - pos[i, 2]
        uy = pos[j, 1] - pos[i, 1]
        r = np.hypot(ux, uy)
        if r < 0.05:
            ux = 1.0
            uy = 0.0
        else:
            ux /= r
            uy /= r
        dz = 1 if zt >= zz else -1
        pr = zz - dz
        nx = zt + dz
        dx = 4 * pitch / W
        for i1 in range(W):
            v = (i1 + 0.5 - W / 2) * dx
            for i2 in range(W):
                u = (i2 + 0.5 - W / 2) * dx
                yy = int(np.floor(y + u * uy + v * ux + 0.5))
                xx = int(np.floor(x + u * ux - v * uy + 0.5))
                if 0 <= xx < w and 0 <= yy < h:
                    a = g[zz, yy, xx]
                    b = g[zt, yy, xx]
                    aa = pr >= 0 and pr < m and g[pr, yy, xx] > 0
                    bb = nx >= 0 and nx < m and g[nx, yy, xx] > 0
                    if zz == zt and not split:
                        aa, bb = aa or bb, aa and bb
                    edge[k, i1, i2] = (
                        int(a == i + 1)
                        + 2 * int(b == j + 1)
                        + 4 * int(a > 0)
                        + 8 * int(b > 0)
                        + 16 * int(aa)
                        + 32 * int(bb)
                    )
                    if phase is not None:
                        left = int(phase[zz, yy, xx])
                        right = int(phase[zt, yy, xx])
                        edge[k, i1, i2] += 64 * int(left == 2) + 128 * int(right == 2)
                        extra[k, i1, i2] = max(0, left - 2) + 8 * max(0, right - 2)
    return node, edge, extra


def getpatch(d, obs=None, texture=False, split=False):
    if obs is None:
        raise ValueError("Missing observations")
    g, boxes, pos = label_slices(obs)
    np.testing.assert_allclose(d["pos"], pos, rtol=1.0e-6)
    n = len(pos)
    s = d["pitch"]
    pad = 4 * s
    cut = np.full((n, n), -1.0, "f")
    i, j = d["ij"].T
    cut[i, j] = cut[j, i] = (d["e"][:, 3] + 0.25) * s + 0.001
    sel = np.zeros((n, n, 3))
    for k in range(n):
        z = int(pos[k, 0])
        x, y, b, h, a = boxes[k]
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        dd = distance(g[z, y0 : y + h + pad, x0 : x + b + pad] != k + 1)
        _add(k, dd, x0, y0, g, z, cut, sel)
    assert np.all(sel[i, j, 2] > 0) and np.all(sel[j, i, 2] > 0)
    if texture:
        return _images(g, boxes, pos, d["ij"], s, sel, np.ascontiguousarray(obs))
    return _images(g, boxes, pos, d["ij"], s, sel, None, split)[:2]


folder = Path("tmp/patch")
texture_dir = Path("tmp/texture")
