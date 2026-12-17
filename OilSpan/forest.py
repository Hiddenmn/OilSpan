"""Structured random partitions on a support forest. Numba handles discrete paths.
For a query group the returned linear operator selects the largest load per risk
factor, once per factor over the entire minimal subtree spanning the queries.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def _find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@njit(cache=True)
def _tree(n, ij, order):
    root = np.arange(n, dtype=np.int32)
    deg = np.zeros(n + 1, np.int32)
    keep = np.zeros(len(ij), np.bool_)
    for k in order:
        i, j = ij[k]
        a = _find(root, i)
        b = _find(root, j)
        if a != b:
            root[a] = b
            keep[k] = True
            deg[i + 1] += 1
            deg[j + 1] += 1
    for i in range(n):
        root[i] = _find(root, i)
        deg[i + 1] += deg[i]
    adj = np.empty(deg[n], np.int32)
    t = deg.copy()
    for k in range(len(ij)):
        if keep[k]:
            i, j = ij[k]
            adj[t[i]] = k
            t[i] += 1
            adj[t[j]] = k
            t[j] += 1
    level = np.full(n, -1, np.int32)
    up = np.full(n, -1, np.int32)
    edge = np.full(n, -1, np.int32)
    queue = np.empty(n, np.int32)
    for i in range(n):
        if level[i] != -1:
            continue
        q = 0
        stop = 1
        queue[0] = i
        level[i] = 0
        while q < stop:
            u = queue[q]
            q += 1
            for a in range(deg[u], deg[u + 1]):
                k = adj[a]
                v = ij[k, 0] + ij[k, 1] - u
                if level[v] != -1:
                    continue
                queue[stop] = v
                stop += 1
                level[v] = level[u] + 1
                up[v] = u
                edge[v] = k
    return root, level, up, edge, keep


@njit(cache=True)
def _op(ij, order, risk, plane, pairs, dual=False):
    # Risk columns are private, common, slice band, first node, second node.
    nn = len(plane)
    root, level, up, edge, keep = _tree(nn, ij, order)
    M = len(pairs)
    censored = np.zeros(M, np.bool_)
    nx = len(ij)
    reserve = M * 13 + 16
    row = np.empty(reserve, np.int32)
    col = np.empty(reserve, np.int32)
    kk = 0
    maxband = 0
    for v in plane:
        if 2 * v + 1 > maxband:
            maxband = 2 * v + 1
    dim = nx + 1 + maxband + nn
    best = np.full(dim, -1, np.int32)
    keys = np.empty(dim, np.int32)
    flat = risk.ravel()
    for k in range(M):
        t = pairs[k, 0]
        for c in range(1, pairs.shape[1]):
            if dual and c == 2:
                continue
            start = pairs[k, 2] if dual and c == 3 else t
            if root[start] != root[pairs[k, c]]:
                censored[k] = True
                break
        if censored[k]:
            continue
        cnt = 0
        for c in range(1, pairs.shape[1]):
            if dual and c == 2:
                continue
            u = pairs[k, 2] if dual and c == 3 else t
            v = pairs[k, c]
            while u != v:
                if level[u] < level[v]:
                    u, v = v, u
                e = edge[u]
                u = up[u]
                i, j = ij[e, 0], ij[e, 1]
                for r in range(5):
                    if r == 0:
                        key = e
                    elif r == 1:
                        key = nx
                    elif r == 2:
                        key = nx + 1 + plane[i] + plane[j]
                    elif r == 3:
                        key = nx + 1 + maxband + i
                    else:
                        key = nx + 1 + maxband + j
                    ix = e * 5 + r
                    if flat[ix] == 0.0:
                        continue
                    prev = best[key]
                    if prev < 0:
                        best[key] = ix
                        keys[cnt] = key
                        cnt += 1
                    elif flat[ix] > flat[prev]:
                        best[key] = ix
        if kk + cnt > reserve:
            reserve = reserve * 2 + cnt
            rr = np.empty(reserve, np.int32)
            cc = np.empty(reserve, np.int32)
            rr[:kk] = row[:kk]
            cc[:kk] = col[:kk]
            row = rr
            col = cc
        for j in range(cnt):
            ix = keys[j]
            row[kk] = k
            col[kk] = best[ix]
            kk += 1
            best[ix] = -1
    return row[:kk], col[:kk], censored, keep


def routing(ij, risk, plane, pairs, dual=False):
    if dual:
        assert pairs.shape[1] == 4
    risk = np.ascontiguousarray(risk, dtype=np.float32)
    ij = np.ascontiguousarray(ij, dtype=np.int32)
    plane = np.ascontiguousarray(plane, dtype=np.int32)
    pairs = np.ascontiguousarray(pairs, dtype=np.int32)
    assert len(risk) == len(ij) and risk.shape[1] == 5
    order = np.argsort(risk.sum(1), kind="stable").astype(np.int32)
    return _op(ij, order, risk, plane, pairs, dual)


def predict(ij, risk, plane, pairs, dual=False):
    rr, cc, dis, keep = routing(ij, risk, plane, pairs, dual=dual)
    h = np.bincount(rr, weights=risk.ravel()[cc], minlength=len(pairs))
    return np.where(dis, 0.0, np.exp(-h)), keep


def queries(n):
    return np.column_stack(np.triu_indices(n, 1)).astype("i")


def components(n, ij, mask):
    ij = ij[mask].copy()
    return _tree(n, ij, np.arange(len(ij), dtype=np.int32))[0]


def load_one(prob, source=1):
    v = np.zeros((len(prob), 5), "f")
    v[:, source] = -np.log(np.clip(prob, 1e-20, 1.0))
    return v


def area_weight(d):
    z = d["pos"][:, 0].astype(int)
    a = d["a"].astype(float) * np.where((z == 0) | (z == d["nz"] - 1), 0.5, 1.0)
    return a / max(1.0e-30, a.sum())


def pair_weights(d, q):
    wt = area_weight(d)
    u = wt[q[:, 0]] * wt[q[:, 1]]
    return u / max(u.sum(), 1.0e-30)


def truth(d, q):
    return (d["truth"][q[:, 0]] == d["truth"][q[:, 1]]).astype("f")
