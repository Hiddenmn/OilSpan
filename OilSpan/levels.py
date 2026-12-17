"""Connectivity over all 255 thresholds of an 8-bit occupancy field, with
measured planes imposed exactly. Works on the full 6-neighbour volume.
"""

import numpy as np
from numba import njit
from graph import distance
from scipy.special import expit


@njit(cache=True, nogil=True)
def _root(par, i):
    while par[i] > 0:
        j = par[i] - 1
        if par[j] > 0:
            par[i] = par[j]
        i = j
    return i


@njit(cache=True, nogil=True)
def _join(par, i, j):
    if par[j] == 0:
        return
    a = _root(par, i)
    b = _root(par, j)
    if a == b:
        return
    if par[a] > par[b]:
        a, b = b, a
    par[a] += par[b]
    par[b] = a + 1


@njit(cache=True, nogil=True)
def _levels(x, pointers):
    depth, h, w = x.shape
    plane = h * w
    a = x.ravel()
    t = np.zeros(257, np.int32)
    for i in range(len(a)):
        if a[i] > 0:
            t[int(a[i]) + 1] += 1
    for i in range(1, 257):
        t[i] += t[i - 1]
    buf = t.copy()
    order = np.empty(t[256], np.int32)
    for i in range(len(a)):
        v = a[i]
        if v:
            order[buf[v]] = i
            buf[v] += 1
    par = np.zeros(len(a), np.int32)
    n = len(pointers)
    out = np.empty((256, n), np.int32)
    out[0, :] = 0
    for v in range(255, 0, -1):
        for j in range(t[v], t[v + 1]):
            i = order[j]
            par[i] = -1
            if i >= plane:
                _join(par, i, i - plane)
            if i + plane < len(a):
                _join(par, i, i + plane)
            z = i % plane
            if z >= w:
                _join(par, i, i - w)
            if z + w < plane:
                _join(par, i, i + w)
            if z % w > 0:
                _join(par, i, i - 1)
            if z % w + 1 < w:
                _join(par, i, i + 1)
        for i in range(n):
            out[v, i] = _root(par, pointers[i])
    return out


@njit(cache=True, nogil=True)
def _critical(lev):
    n = lev.shape[1]
    v = np.empty(n * (n - 1) // 2, np.uint8)
    c = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            lo = 0
            hi = 256
            while hi - lo > 1:
                mid = (hi + lo) // 2
                if lev[mid, i] == lev[mid, j]:
                    lo = mid
                else:
                    hi = mid
            v[c] = lo
            c += 1
    return v


def sdf_prob(t, s):
    # A monotone transform of the signed interpolation margin, scaled by spacing.
    h, w = t.shape[1:]
    f = np.stack([np.clip(distance(x) - distance(~x), -w, w) for x in t])
    out = np.empty(((len(t) - 1) * s + 1, h, w), np.uint8)
    out[::s] = 255 * t
    for k in range(1, s):
        u = k / s
        a = ((1.0 - u) * f[:-1] + u * f[1:]) / (s * 4 * u * (1 - u))
        out[k::s] = np.rint(255 * expit(12.0 * a)).astype(np.uint8)
    return out


def level(d, x=None):
    if x is None:
        raise ValueError("Missing level map")
    idx = d["rep"] + d["pos"][:, 0].astype(np.int32) * d["width"] ** 2 * d["pitch"]
    assert (x.ravel()[idx] == 255).all()
    return _critical(_levels(x, idx))
