"""All area-weighted pair gains for a mixture of different forests.

For each root, the conditional change at an edge is a symmetrised outer
product. Two tree passes apply its left and right factors to arbitrary
columns. Cross-fit inner products use these passes and two path sums.
Time O(T^2 n^3), memory O(T n^2), for T forests on n islands.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def _orient(adj, root):
    n = len(adj)
    order = np.empty(n, np.int64)
    parent = np.full(n, -1, np.int64)
    r = np.ones(n)
    k = 1
    order[0] = root
    pos = 0
    while pos < k:
        u = order[pos]
        pos += 1
        for v in range(n):
            if v != parent[u] and adj[u, v] >= 0:
                parent[v] = u
                r[v] = adj[u, v]
                order[k] = v
                k += 1
    return order[:k], parent, r


@njit(cache=True)
def _cut(Y, o, pa, r):
    """Columns of Y are functions on vertices; row v is the cut ending at v."""
    n, m = Y.shape
    R = np.zeros((n, m))
    L = np.zeros((n, m))
    for k in range(len(o) - 1, -1, -1):
        v = o[k]
        u = pa[v]
        for j in range(m):
            R[v, j] += Y[v, j]
            if k > 0:
                R[u, j] += r[v] * R[v, j]
    # The total reaching u is L[u]+R[u] under its forced path.
    for k in range(1, len(o)):
        v = o[k]
        u = pa[v]
        for j in range(m):
            L[v, j] = L[u, j] + R[u, j] - r[v] * R[v, j]
    return L, R


@njit(cache=True)
def _pathprefix(B, o, pa):
    for k in range(1, len(o)):
        v = o[k]
        u = pa[v]
        for j in range(B.shape[1]):
            B[v, j] += B[u, j]


@njit(cache=True)
def _once(P, dev, Y, adj, w, Z, gram):
    T, n, _ = P.shape
    ident = np.eye(n)
    acc = np.zeros((n, n))
    for b in range(n - 1):
        trees = [_orient(adj[t], b) for t in range(T)]
        bases = [_cut(ident, *trees[t]) for t in range(T)]
        for t in range(T):
            ot, pt, rt = trees[t]
            lt, ht = bases[t]
            for s in range(T):
                # Inner product of a path change in t with the centred matrix in s.
                # Y[s] already includes w on both sides and is divided by Z.
                _, y = _cut(Y[s], ot, pt, rt)
                mixed = np.zeros(n)
                for k in range(1, len(ot)):
                    i = ot[k]
                    v = 0.0
                    for j in range(n):
                        v += lt[i, j] * y[i, j]
                    mixed[i] = mixed[pt[i]] + (1.0 - rt[i]) * v
                for u in range(b + 1, n):
                    acc[b, u] += dev[s, b, u] * (
                        dev[t, b, u] * gram[t, s] + 2.0 * P[t, b, u] * mixed[u]
                    )
                if s > t:
                    continue
                os, ps, rs = trees[s]
                # LL[i,j] = sum_x w[x] L_ti(x) L_sj(x); similarly for LH,HL,HH.
                LL, LH = _cut((lt * w).T, os, ps, rs)
                HL, HH = _cut((ht * w).T, os, ps, rs)
                cross = np.zeros((n, n))
                for j in os[1:]:
                    for i in ot[1:]:
                        cross[j, i] = (
                            (1.0 - rs[j])
                            * (1.0 - rt[i])
                            * (LL[j, i] * HH[j, i] + LH[j, i] * HL[j, i])
                            / Z
                        )
                _pathprefix(cross, os, ps)
                _pathprefix(cross.T, ot, pt)
                mult = 1.0 if s == t else 2.0
                for u in range(b + 1, n):
                    acc[b, u] += mult * P[t, b, u] * P[s, b, u] * cross[u, u]
    return acc / (T * T)


def gains(sweep):
    """Return all pair gains in the order of sweep.q. Zero for skipped questions."""
    P = sweep.matrices
    w = sweep.w
    i, j = sweep.q.T
    Z = w[i] @ w[j]
    T, n, _ = P.shape
    adj = np.full((T, n, n), -1.0)
    for t, (ij, r) in enumerate(sweep.trees):
        u, v = ij.T
        adj[t, u, v] = r
        adj[t, v, u] = r
    dev = sweep.probs - sweep.p
    gram = (dev * sweep.weight) @ dev.T
    Delta = P - P.mean(0)
    Y = Delta * np.outer(w, w)[None, :, :] / Z
    every = _once(P, Delta, Y, adj, w, Z, gram)
    return np.maximum(0.0, every[i, j]) / sweep.div
