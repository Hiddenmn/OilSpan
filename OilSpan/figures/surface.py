"""Orthographic rendering of labelled voxels. Padded binary isosurfaces at 0.5.
No mesh smoothing or resampling. Smooth normals affect lighting only.
"""

import numpy as np
from matplotlib.colors import to_rgb
from numba import njit
from scipy import ndimage as ndi
from skimage.measure import marching_cubes


@njit(cache=False)
def _draw(verts, triangles, shades, depth, img):
    for f in triangles:
        a, b, c = f[0], f[1], f[2]
        ax, ay, az = verts[a]
        bx, by, bz = verts[b]
        cx, cy, cz = verts[c]
        i0 = max(int(np.floor(min(ax, bx, cx))), 0)
        i1 = min(int(np.ceil(max(ax, bx, cx))) + 1, img.shape[1])
        j0 = max(int(np.floor(min(ay, by, cy))), 0)
        j1 = min(int(np.ceil(max(ay, by, cy))) + 1, img.shape[0])
        det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(det) < 1e-9:
            continue
        for j in range(j0, j1):
            for i in range(i0, i1):
                u = ((by - cy) * (i - cx) + (cx - bx) * (j - cy)) / det
                if u < -1e-6:
                    continue
                v = ((cy - ay) * (i - cx) + (ax - cx) * (j - cy)) / det
                w = 1.0 - u - v
                if v < -1e-6 or w < -1e-6:
                    continue
                z = az * u + bz * v + cz * w
                if z <= depth[j, i]:
                    continue
                depth[j, i] = z
                for k in range(3):
                    img[j, i, k] = shades[a, k] * u + shades[b, k] * v + shades[c, k] * w


def unit(x):
    return x / np.maximum(1.0e-9, np.linalg.norm(x, axis=-1, keepdims=True))


def orientation(az=20, elev=44, roll=0):
    a, e, r = np.deg2rad([az, elev, roll])
    # In array coordinates (z,y,x), view along +z and from +y. Pixel y increases down.
    right = np.array([0.0, -np.sin(a), np.cos(a)])
    down = np.array([-np.cos(e), np.sin(e) * np.cos(a), np.sin(e) * np.sin(a)])
    toward = np.array([np.sin(e), np.cos(e) * np.cos(a), np.cos(e) * np.sin(a)])
    return np.stack(
        (right * np.cos(r) + down * np.sin(r), down * np.cos(r) - right * np.sin(r), toward), 1
    )


def surface(m, rot, col):
    idx = np.array(np.where(m))
    start = idx.min(1)
    stop = idx.max(1) + 1
    g = np.pad(m[tuple(slice(i, j) for i, j in zip(start, stop))], 4).astype("f")
    v, f, n, _ = marching_cubes(g, level=0.5, allow_degenerate=False)

    # Normals of a mollified occupancy field. Vertex positions remain those of the mask.
    def at(h):
        return ndi.map_coordinates(h, v.T, order=1)

    smooth = ndi.gaussian_filter(g, 0.85)
    sn = unit(-np.stack([at(k) for k in np.gradient(smooth)], 1))
    normal = unit(0.14 * n + 0.86 * sn) @ rot
    crowd = at(ndi.gaussian_filter(g, 2.1))
    ambient = np.clip(1.03 - 1.03 * (crowd - 0.4), 0.60, 1.05)
    light = unit(np.array([-0.58, -0.80, 0.84]))
    sun = np.clip(normal @ light, 0.0, 1.0)
    side = np.clip(normal @ unit(np.array([0.9, 0.1, 0.4])), 0.0, 1.0)
    diffuse = ambient * (0.53 + 0.55 * sun + 0.15 * side)
    spec = 0.16 * np.maximum(0.0, normal @ unit(light + np.array([0.0, 0.0, 1.0]))) ** 17
    base = np.asarray(to_rgb(col))
    shade = base * diffuse[:, None] + (spec + 0.075 * sun**3)[:, None]
    return (v - 4 + start) @ rot, f, shade


def render(objs, az=20, elev=44, roll=0, width=1150, bg="white", border=0.02, ss=2):
    import cv2

    rot = orientation(az, elev, roll)
    meshes = [surface(m, rot, c) for m, c in objs]
    pp = np.vstack([m[0] for m in meshes])[:, :2]
    lo = pp.min(0)
    hi = pp.max(0)
    dz = (hi[0] - lo[0]) * border
    lo -= dz
    hi += dz
    mult = width / (hi[0] - lo[0])
    height = int(np.ceil(mult * (hi[1] - lo[1])))
    c = np.r_[lo, 0]
    img = np.broadcast_to(np.asarray(to_rgb(bg), np.float32), (height * ss, width * ss, 3)).copy()
    depth = np.full(img.shape[:2], -1.0e9, np.float64)
    for v, f, shade in meshes:
        _draw((v - c) * (mult * ss) - 0.5, f, shade, depth, img)
    aa = cv2.resize(np.clip(img, 0, 1), (width, height), interpolation=cv2.INTER_AREA)

    def project(coords):
        return (np.asarray(coords) @ rot - c)[..., :2] * mult

    return np.rint(255 * aa).astype("u1"), project, mult
