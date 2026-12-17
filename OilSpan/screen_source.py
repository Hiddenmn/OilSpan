"""Source-dependent upper bound for the gain from a binary membership label."""

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix


@njit(cache=True, nogil=True)
def _row_sq(ptr, key, x, w, limit):
    # Process VV' only through V'WV. Skip a very large source alphabet.
    if len(key) == 0:
        return np.zeros(len(w))
    n = 1 + key.max()
    if n > limit:
        return np.full(len(w), np.inf)
    gram = np.zeros((n, n))
    for k in range(len(w)):
        for a in range(ptr[k], ptr[k + 1]):
            if x[a] == 0.0:
                continue
            z = w[k] * x[a]
            for b in range(ptr[k], a + 1):
                gram[key[a], key[b]] += z * x[b]
    val = np.zeros(len(w))
    for k in range(len(w)):
        s = 0.0
        for a in range(ptr[k], ptr[k + 1]):
            if x[a] == 0.0:
                continue
            c = key[a]
            s += x[a] * x[a] * gram[c, c]
            for b in range(ptr[k], a):
                e = key[b]
                s += 2.0 * x[a] * x[b] * (gram[c, e] + gram[e, c])
        val[k] = s
    return val


@njit(cache=True, nogil=True)
def _martingale(ptr, src, v, h):
    # Prefixes of a common, deterministic reveal order across all paths.
    z = np.zeros_like(v)
    order = np.empty(int(np.max(np.diff(ptr))), dtype=np.int64)
    for k in range(len(h)):
        if not np.isfinite(h[k]):
            continue
        i, j = ptr[k], ptr[k + 1]
        end = 0.0
        # Increasing key order is equivalent to visiting sources in reverse
        # reveal order. Sort only the active sources.
        if j - i < 2:
            if j > i:
                z[i] = np.exp(-h[k]) * (-np.expm1(-h[k]))
        else:
            for a in range(i, j):
                t = a - i
                while t > 0 and src[order[t - 1]] > src[a]:
                    order[t] = order[t - 1]
                    t -= 1
                order[t] = a
            for a in range(j - i):
                b = order[a]
                y = v[b]
                z[b] = np.exp(-h[k] - end) * (-np.expm1(-y))
                end += y
    return z


def lift(req, p, mode="intensity"):
    ptr, key, x, h = req
    if mode == "intensity":
        z = np.divide(
            p * (-np.expm1(-h)), h, out=np.zeros_like(h), where=np.isfinite(h) & (h > 0.0)
        )
        v = x * np.repeat(z, np.diff(ptr))
    elif mode in ("reverse", "forward"):
        v = _martingale(ptr, key if mode == "reverse" else -key, x, h)
    else:
        raise KeyError(mode)
    return np.sqrt(v)


def screen(a, mode="intensity", limit=1800):
    """Bounds from a nonnegative factorisation of the within-network covariance envelope."""
    qs = a.P - a.p
    k = len(qs)
    b = qs * a.cw
    gram = b @ qs.T
    y = np.sqrt(np.maximum(0.0, np.einsum("in,ij,jn->n", qs, gram, qs)))
    mats = qs.T @ (qs @ a.C)
    for req, p in zip(a.req, a.P):
        x = lift(req, p, mode)
        ptr, keys = req[:2]
        if len(x):
            # Contiguous IDs for the O(f^2) workspace, with no change of ordering.
            ids = -np.ones(1 + keys.max(), np.int32)
            ids[keys] = 1
            ids = np.cumsum(ids >= 0, dtype=np.int32) - 1
            key = ids[keys]
            y += np.sqrt(_row_sq(ptr, key, x, a.cw, limit))
            V = csr_matrix((x, key, ptr), shape=(a.n, int(ids[-1]) + 1))
            mats += V @ (V.T @ a.C)
    # If within terms can only increase an entry from the known between term,
    # the minimum and maximum endpoints control its absolute value.
    lo = qs.T @ (qs @ a.C)
    M = np.maximum(lo**2, mats**2).sum(1)
    S = np.maximum((lo @ a.total) ** 2, (mats @ a.total) ** 2)
    return dict(pairs=(y / k) ** 2 / a.div, forms=M / k**2 / a.div, sum=S / k**2 / a.div)
