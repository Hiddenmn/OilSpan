"""Exact all-question calculations for forests with independent edge cuts.

Each fit may have its own spanning forest. All form and sum gains are exact
in quadratic time. A single forest also gives all pair gains in quadratic time.
For a mixture, a quadratic-time bound screens pair queries. Every surviving
candidate is scored exactly. See test_forest_sweep.py for two independent checks.
"""

from __future__ import annotations

import numpy as np
from numba import njit
import forest as fr
import all_pairs


@njit(cache=True, nogil=True)
def _sweep(edges, survive, masses, area, prob, event_loads):
    """Accumulate covariance contributions and conditional squared changes.

    The last axis of event_loads is the upper triangle, including the diagonal.
    Off-diagonal entries are stored once and counted twice in final norms.
    """
    n, k = masses.shape
    d = k * (k + 1) // 2
    # Compressed adjacency, storing edge numbers instead of child vertices.
    start = np.zeros(n + 1, np.int64)
    for i, j in edges:
        start[i + 1] += 1
        start[j + 1] += 1
    for i in range(n):
        start[i + 1] += start[i]
    cursor = start.copy()
    adj = np.empty(2 * len(edges), np.int32)
    for e, (i, j) in enumerate(edges):
        adj[cursor[i]] = e
        adj[cursor[j]] = e
        cursor[i] += 1
        cursor[j] += 1
    order = np.empty(n, np.int32)
    prev = np.empty(n, np.int32)
    sub = np.empty((n, k))
    second = np.empty(n)
    lost = np.empty(n)
    gain = np.empty(n)
    changes = np.empty((n, d))
    answer = np.zeros(len(prob))
    for root in range(n - 1):
        order[0] = root
        prev[root] = -1
        a = 0
        stop = 1
        while a < stop:
            i = order[a]
            sub[i] = masses[i]
            second[i] = area[i]
            for pos in range(start[i], start[i + 1]):
                e = adj[pos]
                if e == prev[i]:
                    continue
                j = edges[e, 0] + edges[e, 1] - i
                order[stop] = j
                prev[j] = e
                stop += 1
            a += 1
        # Expected form mass and area weighted by squared survival in each subtree.
        for pos in range(stop - 1, 0, -1):
            j = order[pos]
            e = prev[j]
            i = edges[e, 0] + edges[e, 1] - j
            r = survive[e]
            for u in range(k):
                sub[i, u] += r * sub[j, u]
            second[i] += r * r * second[j]
        changes[root, :] = 0.0
        gain[root] = 0.0
        lost[root] = 0.0
        base = root * (2 * n - root - 1) // 2 - root - 1
        for pos in range(1, stop):
            j = order[pos]
            e = prev[j]
            i = edges[e, 0] + edges[e, 1] - j
            r = survive[e]
            t = 1.0 - r
            # Force the root-to-parent path open and separate the child side.
            # The changed entries are cross products of masses on the two sides.
            q = 0
            for u in range(k):
                left = sub[i, u] - r * sub[j, u]
                for v in range(u, k):
                    right = sub[i, v] - r * sub[j, v]
                    changes[j, q] = changes[i, q] + t * (left * sub[j, v] + right * sub[j, u])
                    q += 1
            for u in range(k):
                sub[j, u] = sub[i, u] + t * sub[j, u]
            # For squared pair error, carry F and F-G. This avoids cancellation
            # between separate squared norms of nearly identical predictions.
            right2 = second[j]
            left2 = max(0.0, second[i] - r * r * right2)
            gain[j] = gain[i] + t * (t * left2 + 2.0 * r * lost[i]) * right2
            lost[j] = t * left2 + r * lost[i]
            second[j] = left2 + right2
            if j > root:
                h = base + j
                answer[h] = gain[j]
                for u in range(d):
                    event_loads[h, u] += prob[h] * changes[j, u]
    return answer


@njit(cache=True, nogil=True)
def _row(i, j, mat, mean, query):
    """One exact mixture covariance row from the tree four-point identity."""
    T, n, _ = mat.shape
    row = np.zeros(len(mean))
    for b in range(len(mean)):
        k, other_end = query[b]
        v = 0.0
        for t in range(T):
            z = mat[t, i, j] * mat[t, k, other_end]
            x = mat[t, i, k] * mat[t, j, other_end]
            y = mat[t, i, other_end] * mat[t, j, k]
            v += np.sqrt(z * max(z, x, y)) - mat[t, i, j] * mean[b]
        row[b] = v / T
    return row


class Sweep:
    def __init__(self, d, risks, mass=None):
        n = len(d["a"])
        if n < 2:
            raise ValueError("Two islands are required")
        self.q = fr.queries(n)
        w = fr.area_weight(d).astype(float)
        w /= w.sum()
        self.w = w
        self.trees = []
        self.weight = fr.pair_weights(d, self.q)
        if mass is None:
            mass = w[:, None]
        M = np.ascontiguousarray(mass, dtype=np.float64)
        if (
            M.ndim != 2
            or len(M) != n
            or not np.isfinite(M).all()
            or M.min() < 0
            or not np.isclose(M.sum(), 1.0)
        ):
            raise ValueError("Use nonnegative form masses with a total of one.")
        T = len(risks)
        if T == 0:
            raise ValueError("At least one fitted forest is required")
        e = np.ascontiguousarray(d["ij"], np.int32)
        offsets = d["pos"][:, 0]
        i, j = self.q.T
        self.probs = np.empty((T, len(i)))
        self.matrices = np.zeros((T, n, n))
        u, v = np.triu_indices(M.shape[1])
        vect = np.empty((T, len(u)))
        self.cross = np.zeros((len(i), len(u)))
        upper = np.zeros(len(i))
        Z = np.dot(w[i], w[j])
        for t, risks_t in enumerate(risks):
            risk = np.asarray(risks_t)
            if (
                risk.shape != (len(e), 5)
                or not np.isfinite(risk).all()
                or risk.min(initial=0.0) < 0.0
            ):
                raise ValueError("Invalid edge loads")
            if np.any(risk[:, 1:]):
                raise ValueError("The sweep requires independent edge cuts.")
            p, keep = all_pairs.calculate(e, risk, offsets)
            self.probs[t] = p
            R = self.matrices[t]
            np.fill_diagonal(R, 1.0)
            R[i, j] = p
            R[j, i] = p
            vect[t] = (M.T @ R @ M)[u, v]
            self.trees.append((e[keep], np.exp(-risk[keep, 0].astype(float))))
            change = _sweep(*self.trees[-1], M, w, p, self.cross)
            upper += p * np.sqrt(change / Z)
        self.p = self.probs.mean(0)
        self.D = self.p * (1.0 - self.p)
        self.valid = self.D > 1.0e-12
        self.div = np.where(self.valid, self.D, np.inf)
        self.prior = vect.mean(0)
        # Law of total covariance. Forest topologies may disagree.
        self.cross = (self.cross + self.probs.T @ (vect - self.prior)) / T
        count = 1.0 + (u != v)
        self.gains = {
            "sum": (self.cross @ count) ** 2 / self.div,
            "forms": (self.cross**2 @ count) / self.div,
        }
        dev = self.probs - self.p
        gram = (dev * self.weight) @ dev.T
        mixture = np.sqrt(np.maximum(0.0, np.sum((gram @ dev) * dev, axis=0)))
        self.bound = ((upper + mixture) / T) ** 2 / self.div
        # The variance of a binary target also bounds its explainable variance.
        self.bound = np.minimum(self.bound, float(self.D @ self.weight))
        self.upper_indices = (u, v)
        self.pair_visits = 0
        self.T = T

    def row(self, j):
        i, k = self.q[j]
        return _row(i, k, self.matrices, self.p, self.q)

    def slope(self, j):
        if j < 0 or not self.valid[j]:
            return np.zeros(len(self.p))
        derivative = self.row(j) / self.D[j]
        derivative[j] = 1.0
        return derivative

    def pair_gain(self, j):
        row = self.row(j)
        return float((row * row) @ self.weight / self.div[j])

    def best(self, kind):
        if kind not in ("sum", "forms", "pairs"):
            raise ValueError(kind)
        eligible = np.flatnonzero(self.valid)
        if not len(eligible):
            return -1, 0.0
        if kind != "pairs" or self.T == 1:
            scores = self.bound if kind == "pairs" else self.gains[kind]
            j = int(eligible[np.argmax(scores[eligible])])
            return j, float(scores[j])
        order = eligible[np.argsort(-self.bound[eligible], kind="stable")]
        best = -1
        gain = -np.inf
        self.pair_visits = 0
        for j in order:
            if self.bound[j] + 1.0e-13 < gain:
                break
            g = self.pair_gain(j)
            self.pair_visits += 1
            if g > self.bound[j] + 1.0e-10:
                raise ArithmeticError("The screen excluded a feasible value")
            if g > gain or (g == gain and j < best):
                best, gain = int(j), g
        return best, gain
