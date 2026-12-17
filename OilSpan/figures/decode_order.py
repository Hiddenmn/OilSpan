"""Greedy additive edge contraction only orders the heat map in Figure 2."""

import numpy as np
from numba import njit


@njit(cache=True)
def _gaec(q, w, p):
    n = len(w)
    g = np.zeros((n, n), np.float64)
    for k in range(len(q)):
        i = q[k, 0]
        j = q[k, 1]
        g[j, i] = g[i, j] = w[i] * w[j] * (2 * p[k] - 1.0)
    lab = np.arange(n, dtype=np.int32)
    active = np.ones(n, np.bool_)
    mx = np.zeros(n)
    jm = np.zeros(n, np.int32)
    for i in range(n):
        for j in range(n):
            if g[i, j] > mx[i]:
                mx[i] = g[i, j]
                jm[i] = j
    while n > 0:
        i = mx.argmax()
        if mx[i] <= 0.0:
            break
        j = jm[i]
        active[j] = False
        mx[i] = 0.0
        mx[j] = 0.0
        for k in range(n):
            if lab[k] == j:
                lab[k] = i
            if k == i or not active[k]:
                continue
            g[k, i] += g[k, j]
            g[i, k] = g[k, i]
            if g[k, i] > mx[i]:
                mx[i] = g[k, i]
                jm[i] = k
            if jm[k] == i or jm[k] == j:
                mx[k] = 0.0
                for t in range(n):
                    if active[t] and k != t and g[k, t] > mx[k]:
                        jm[k] = t
                        mx[k] = g[k, t]
            elif g[k, i] > mx[k]:
                mx[k] = g[k, i]
                jm[k] = i
    return lab
