"""All-pairs marginals by a reversible tree traversal. No quadratic-by-path matrix."""

import numpy as np
from numba import njit
import forest as fr


@njit(cache=True, nogil=True)
def _score(edges, mask, load, z):
    n = len(z)
    result = np.full(n * (n - 1) // 2, np.inf)
    if n < 2:
        return result
    # Undirected compressed adjacency for the selected edges only.
    deg = np.zeros(n + 1, np.int32)
    for k in range(len(mask)):
        if mask[k]:
            deg[edges[k, 0] + 1] += 1
            deg[edges[k, 1] + 1] += 1
    for i in range(n):
        deg[i + 1] += deg[i]
    shift = deg.copy()
    move = np.empty(deg[n], np.int32)
    for k in range(len(mask)):
        if mask[k]:
            for x in range(2):
                i = edges[k, x]
                move[shift[i]] = k
                shift[i] += 1
    # Private sources are never reused along a simple path.
    f = 2 * z.max() + 2
    high = np.zeros(f + n, np.float64)
    v = np.empty(n, np.int32)
    walk = np.empty(n, np.int32)
    edge = np.empty(n, np.int32)
    undo = np.empty((n, 4), np.float64)
    acc = np.empty(n, np.float64)
    for root in range(n - 1):
        ptr = 0
        v[0] = root
        edge[0] = -1
        walk[0] = deg[root]
        acc[0] = 0.0
        offset = root * (2 * n - root - 1) // 2 - root - 1
        while ptr >= 0:
            i = v[ptr]
            if walk[ptr] >= deg[i + 1]:
                # Backtrack. Restore the four reusable maxima as they were on entry.
                if ptr:
                    k = edge[ptr]
                    a, b = edges[k, 0], edges[k, 1]
                    high[0] = undo[ptr, 0]
                    high[1 + z[a] + z[b]] = undo[ptr, 1]
                    high[f + a] = undo[ptr, 2]
                    high[f + b] = undo[ptr, 3]
                ptr -= 1
                continue
            k = move[walk[ptr]]
            walk[ptr] += 1
            if k == edge[ptr]:
                continue
            a, b = edges[k, 0], edges[k, 1]
            j = a + b - i
            sigma = acc[ptr] + load[k, 0]
            ptr += 1
            for dim in range(4):
                src = (
                    0
                    if dim == 0
                    else (1 + z[a] + z[b] if dim == 1 else (f + a if dim == 2 else f + b))
                )
                old = high[src]
                undo[ptr, dim] = old
                x = load[k, dim + 1]
                if x > old:
                    sigma += x - old
                    high[src] = x
            if j > root:
                result[offset + j] = sigma
            v[ptr] = j
            edge[ptr] = k
            walk[ptr] = deg[j]
            acc[ptr] = sigma
    return result


def calculate(edges, r, plane, keep=None):
    """Return triu_indices order. Reuse keep when conditioning on a threshold event."""
    z = np.ascontiguousarray(plane, np.int32)
    e = np.ascontiguousarray(edges, np.int32)
    if keep is None:
        order = np.argsort(np.asarray(r, dtype="f").sum(1), kind="stable").astype(np.int32)
        keep = fr._tree(len(z), e, order)[-1]
    h = _score(e, keep, np.ascontiguousarray(r, "d"), z)
    return np.exp(-h), keep


def product_row(d, r, i, j, keep):
    """All joint events given a single fixed pair, in the original forest."""
    e = d["ij"]
    z = d["pos"][:, 0].astype("i")
    n = len(z)
    _, cc, off, _ = fr.routing(e, r, z, np.array([[i, j]], np.int32))
    if off[0]:
        return np.zeros(n * (n - 1) // 2)
    bound = int(z.max()) * 2 + 2
    # On observing the pair as connected, thresholds on its path have been
    # exceeded. The memoryless exponential law shifts every affected load.
    a, b = e.T
    key = np.column_stack(
        (
            n + bound + np.arange(len(e)),
            np.zeros(len(e), np.int32),
            1 + z[a] + z[b],
            bound + a,
            bound + b,
        )
    )
    offset = np.zeros(len(e) + n + bound)
    offset[key.ravel()[cc]] = r.ravel()[cc]
    residual = np.maximum(0.0, r - offset[key])
    return np.exp(-offset.sum()) * calculate(e, residual, z, keep)[0]


@njit(cache=True, nogil=True)
def _compact(rr, cc, off, keep, edges, nz, z, r):
    # Only forest links have private hazards in a path. Keep their original
    # relative order so that the revealing sequence in screening is unchanged.
    base = 2 * nz
    ek = np.cumsum(keep) - 1
    key = np.empty(len(cc), np.int32)
    x = np.empty(len(cc), np.float64)
    h = np.zeros(len(off), np.float64)
    ptr = np.zeros(len(off) + 1, np.int64)
    for k in range(len(cc)):
        ix = cc[k] // 5
        u = cc[k] % 5
        a, b = edges[ix, 0], edges[ix, 1]
        if u == 0:
            key[k] = base + len(z) + ek[ix]
        elif u == 1:
            key[k] = 0
        elif u == 2:
            key[k] = 1 + z[a] + z[b]
        elif u == 3:
            key[k] = base + a
        else:
            key[k] = base + b
        x[k] = r[ix, u]
        h[rr[k]] += x[k]
        ptr[rr[k] + 1] += 1
    for i in range(len(off)):
        if off[i]:
            h[i] = np.inf
        ptr[i + 1] += ptr[i]
    return ptr, key, x, h


def compact(d, q, r):
    z = d["pos"][:, 0].astype(np.int32)
    e = d["ij"]
    return _compact(*fr.routing(e, r, z, q), e, d["nz"], z, r)
