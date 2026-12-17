"""Exact choice of one membership observation for a vector of connected volumes.

Predictions depend only on co-membership probabilities, paths and observed/estimated
oil amounts. No reference labels. The screen uses an upper bound, not a top-k list.
"""

import numpy as np
from numba import njit
import os
import forest as fr
from moments import requirements


def coefficients(q, m):
    """Half vectorisation with isometric off-diagonal scaling."""
    q = np.asarray(q)
    m = np.asarray(m, dtype=float)
    if (m < 0.0).any() or not np.all(np.isfinite(m)):
        raise ValueError("Invalid island counts")
    u, v = np.triu_indices(m.shape[1])
    scale = np.where(u == v, 1.0, np.sqrt(2.0))
    d = m.T @ m
    i, j = q.T
    C = (m[i[:, None], u] * m[j[:, None], v] + m[j[:, None], u] * m[i[:, None], v]) * scale
    return d[u, v] * scale, C, (u, v, scale)


def expand(y, index):
    i, j, scale = index
    n = i.max() + 1
    out = np.empty((*y.shape[:-1], n, n), float)
    out[..., i, j] = out[..., j, i] = y / scale
    return out


def bound_scan(p, C, t=None):
    """Sum_b C_b * (min(t,p_b)-t*p_b), using sorted prefix and suffix sums."""
    order = np.argsort(p)
    v = p[order]
    x = C[order]
    left = v[:, None] * x
    right = (1.0 - v)[:, None] * x
    t = p if t is None else t
    k = np.searchsorted(v, t, side="right")
    prefix = np.concatenate((np.zeros((1, C.shape[1])), np.cumsum(left, 0)))
    suffix = np.concatenate((np.cumsum(right[::-1], 0)[::-1], np.zeros((1, C.shape[1]))))
    return (1.0 - t)[:, None] * prefix[k] + t[:, None] * suffix[k]


def fold_bound(p, C, cw):
    """Each absolute covariance is bounded using the two minority probabilities.
    Also return a bound on the drop in weighted squared error over *all* links.
    """
    q = np.minimum(p, 1.0 - p)
    order = np.argsort(q)
    x = q[order]
    weights = cw[order]
    L = (weights * x * x).cumsum()
    R = np.r_[np.cumsum((weights * (1.0 - x) ** 2)[::-1])[::-1][1:], 0.0]
    pair = np.empty_like(p)
    pair[order] = (1.0 - x) ** 2 * L + x**2 * R
    return bound_scan(q, C), pair


@njit(cache=True, nogil=True)
def cross(rows, ptr, src, v, h, p):
    """Covariance rows within one network with shared exponential cut sources."""
    g = np.zeros((len(rows), len(p)))
    if len(v) == 0:
        return g
    lookup = np.zeros(1 + src.max())
    active = np.flatnonzero((h > 0.0) & (p > 0.0))
    for k, a in enumerate(rows):
        if p[a] == 0.0 or p[a] == 1.0:
            continue
        for t in range(ptr[a], ptr[a + 1]):
            lookup[src[t]] = v[t]
        for b in active:
            ov = 0.0
            for t in range(ptr[b], ptr[b + 1]):
                ov += min(lookup[src[t]], v[t])
            if ov:
                g[k, b] = np.exp(ov - h[a] - h[b]) * (-np.expm1(-ov))
        for t in range(ptr[a], ptr[a + 1]):
            lookup[src[t]] = 0.0
    return g


@njit(cache=True, nogil=True)
def _entropy(x):
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return -x * np.log(x) - (1.0 - x) * np.log1p(-x)


@njit(cache=True, nogil=True)
def information_gain(rows, ids, p, cw):
    # Exact weighted sum of marginal predictive entropy changes.
    h = np.empty(len(p))
    for j in range(len(p)):
        h[j] = _entropy(p[j])
    out = np.zeros(len(rows), np.float64)
    for k, a in enumerate(ids):
        t = p[a]
        if t * (1 - t) <= 1.0e-12:
            continue
        for b, u in enumerate(rows[k]):
            if u == 0.0:
                continue
            out[k] += cw[b] * (
                h[b] - t * _entropy(p[b] + u / t) - (1.0 - t) * _entropy(p[b] - u / (1.0 - t))
            )
    return np.maximum(out, 0.0)


def info_bound(p, D, w):
    # MI <= chi-square divergence = squared binary correlation. H(Y_a)
    # also limits each contribution. The folded envelope factors under a sort.
    from scipy.special import entr

    x = np.minimum(p, 1.0 - p)
    order = np.argsort(x)
    u = x[order]
    a = w[order]
    odds = u / (1.0 - u)
    r = (a * odds).cumsum()
    weighted_tail = np.divide(a, odds, out=np.zeros_like(a), where=odds > 0.0)
    weighted_tail = np.r_[np.cumsum(weighted_tail[::-1])[::-1][1:], 0.0]
    s = np.empty_like(p)
    s[order] = np.divide(r, odds, out=np.zeros_like(a), where=odds > 0.0) + odds * weighted_tail
    h = entr(p) + entr(1.0 - p)
    return np.where(D > 1.0e-12, np.minimum(s, np.minimum(h, w @ h)), 0.0)


class Search:
    """Queries for the symmetric matrix, its sum, and the vector of pair labels."""

    def __init__(self, d, risks, mass=None, question_weight=None, gpu=None, fixed=False):
        if len(d["a"]) < 2:
            raise ValueError("Need at least two measured islands.")
        self.q = fr.queries(len(d["a"]))
        if mass is None:
            mass = fr.area_weight(d)[:, None]
        if not np.isclose(mass.sum(), 1.0) or len(mass) != len(d["a"]):
            raise ValueError("Normalised amount required.")
        a, C, ij = coefficients(self.q, mass)
        self.C = C
        self.ij = ij
        self.a = a
        self.total = ij[2]
        self.n = len(C)
        self.c = C @ self.total
        self.cw = (
            fr.pair_weights(d, self.q) if question_weight is None else np.asarray(question_weight)
        )
        if self.cw.min() < 0.0 or not np.isclose(self.cw.sum(), 1.0):
            raise ValueError("Invalid pair weights")
        self.fixed = fixed
        if fixed:
            from all_pairs import calculate

            self.d = d
            self.risks = risks
            prob, keep = zip(*(calculate(d["ij"], r, d["pos"][:, 0]) for r in risks))
            self.keep = keep
            self.P = np.stack(prob)
        else:
            self.req = [requirements(d, self.q, r) for r in risks]
            self.P = np.stack([np.exp(-r[-1]) for r in self.req])
        p = self.p = self.P.mean(0)
        self.D = p * (1 - p)
        self.valid = self.D > 1.0e-12
        self.div = np.where(self.valid, self.D, np.inf)
        self.mu = a + (p @ C)
        self.information = False
        self.gpu = os.environ.get("OILSPAN_ACCELERATOR") == "cuda" if gpu is None else gpu
        self.prepared = None
        self.device_calls = 0

    def bounds(self, mode="all"):
        C = self.C
        p = self.p
        b, w = fold_bound(p, C, self.cw)
        B = np.sum(b * b, 1)
        V = (b @ self.total) ** 2
        if mode in ("all", "sources", "intensity"):
            # The measured query itself has known covariance p(1-p).
            # Drop the impossible countermonotone self-term from the lower bound.
            lo = C * np.minimum(p, 1.0 - p)[:, None] - bound_scan(p, C, 1.0 - p)
            hi = bound_scan(p, C)
            # A mixture contributes an exactly known between-network covariance.
            # Conditional on the network, survival indicators are associated.
            mean = np.zeros_like(hi)
            high = np.zeros_like(hi)
            low = np.zeros_like(hi)
            for u in self.P:
                mean += (u - p)[:, None] * ((u - p) @ C)[None, :]
                high += bound_scan(u, C)
                low += C * (u * (1.0 - u))[:, None]
            candidate_lower = np.maximum(lo, (mean + low) / len(self.P))
            h = np.minimum(hi, (mean + high) / len(self.P))
            if np.any(candidate_lower > h + 1.0e-11):
                raise ArithmeticError("Bounds crossed")
            B = np.minimum(B, np.sum(np.maximum(candidate_lower * candidate_lower, h * h), 1))
            V = np.minimum(
                V, np.maximum((candidate_lower @ self.total) ** 2, (h @ self.total) ** 2)
            )
        elif mode != "fold":
            raise KeyError(mode)
        x = np.stack((B, V, w), 1) / self.div[:, None]
        result = {k: v for k, v in zip(["forms", "sum", "pairs"], x.T)}
        if mode in ("sources", "intensity"):
            from screen_source import screen

            other = screen(self, "forward" if mode == "sources" else "intensity")
            for key, bound in other.items():
                result[key] = np.minimum(result[key], bound)
        if self.information:
            result["epig"] = info_bound(p, self.D, self.cw)
        return result

    def rows(self, ids):
        idx = np.ascontiguousarray(ids, np.int32)
        if self.fixed:
            from all_pairs import product_row

            rows = np.stack(
                [
                    np.mean(
                        [
                            product_row(self.d, r, *self.q[j], k)
                            for r, k in zip(self.risks, self.keep)
                        ],
                        axis=0,
                    )
                    - self.p[j] * self.p
                    for j in idx
                ]
            )
            rows[np.arange(len(idx)), idx] = self.D[idx]
            return rows
        v = np.zeros((len(idx), self.n))
        if self.gpu and self.n * len(idx) >= 52000:
            from pivot_cuda import prepare, run

            if self.prepared is None:
                self.prepared = prepare(self.req, self.P)
            if self.prepared:
                v = run(self.prepared, idx, self.n)
                self.device_calls += 1
        gpu_used = bool(self.prepared) and self.gpu and self.n * len(idx) >= 52000
        for k, u in enumerate(self.P):
            if not gpu_used:
                v += cross(idx, *self.req[k], u)
            v += (u[idx] - self.p[idx])[:, None] * (u - self.p)[None, :]
        v /= len(self.P)
        v[np.arange(len(idx)), idx] = self.D[idx]
        return v

    def gain(self, idx, rows):
        g = rows @ self.C
        d = self.div[idx]
        result = dict(
            forms=(g * g).sum(1) / d,
            sum=(g @ self.total) ** 2 / d,
            pairs=((rows * rows) @ self.cw) / d,
        )
        if self.information:
            result["epig"] = information_gain(rows, idx, self.p, self.cw)
        return result

    def forecast(self, idx):
        """Exact response; also give direct and incident-only updates for ablation."""
        if idx < 0 or not self.valid[idx]:
            return np.zeros((3, len(self.mu))), np.zeros_like(self.p)
        row = self.rows([idx])[0]
        slope = row / self.D[idx]
        incident = (self.q == self.q[idx, 0]).any(1) | (self.q == self.q[idx, 1]).any(1)
        answer = np.stack([self.C[idx], slope[incident] @ self.C[incident], slope @ self.C])
        return answer, slope

    def scan(self, names=("forms", "sum", "pairs"), block=12, mode="all", check=False):
        """Best-first search. Tie-break by ordinal among upper triangular pairs."""
        if self.fixed:
            raise ValueError("Construct a full search to rank candidates")
        self.information = "epig" in names
        bounds = self.bounds(mode)
        result = {}
        done = np.zeros(self.n, bool)
        scores = {k: np.full(self.n, -np.inf) for k in names}
        for name in names:
            eligible = np.flatnonzero(self.valid)
            if not len(eligible):
                result[name] = (-1, 0.0, 0)
                continue
            order = eligible[np.argsort(-bounds[name][eligible], kind="stable")]
            best = np.max(scores[name])
            cursor = 0
            while cursor < len(order):
                k = order[cursor : cursor + block]
                k = k[~done[k]]
                if len(k):
                    if not check and bounds[name][k[0]] + 1.0e-13 < best:
                        break
                    if not check:
                        k = k[bounds[name][k] + 1.0e-13 >= best]
                    vals = self.gain(k, self.rows(k))
                    for tag in names:
                        scores[tag][k] = vals[tag]
                        if np.any(vals[tag] > bounds[tag][k] + 1.0e-10):
                            raise ArithmeticError("Invalid envelope")
                    done[k] = True
                    best = max(best, np.max(vals[name]))
                cursor += block
            j = np.argmax(scores[name])
            count = np.count_nonzero(self.valid & (bounds[name] + 1.0e-13 >= scores[name][j]))
            result[name] = (int(j), float(scores[name][j]), count)
        self.visited = done.sum()
        self.scores = scores
        return result
