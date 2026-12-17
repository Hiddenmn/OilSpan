"""Check the indistinguishable sections, chain example and fixed-form error bounds.

Usage: python test_theory.py. No masks or trained weights needed.
"""

from fractions import Fraction as Fr
from itertools import combinations, product
from math import prod

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from bounds import slots, solve, transitivity


def same_sections():
    """Two separated columns. The recorded compact and elongated patches have equal area."""
    from scipy.ndimage import label

    visible = np.arange(0, 33, 8)
    order = [k + 8 * g for k in range(1, 8) for g in range(4)]
    initial = None
    for count in range(29):
        volume = np.zeros((33, 5, 25), np.uint8)
        for z in range(33):
            c, r = (19, 5) if z in order[:count] else (5, 19)
            volume[z, 1:4, c - 1 : c + 2] = 5
            volume[z, 2, r - 4 : r + 5] = 6
        ids, n = label(volume > 0)
        assert n == 2
        for code in (5, 6):
            assert ((volume == code).sum((1, 2)) == 9).all()
        assert (np.bincount(ids.ravel())[1:] == 297).all()
        h = np.array(
            [[np.count_nonzero((volume == v) & (ids == k)) for v in (5, 6)] for k in (1, 2)]
        )
        numer = h.T @ h
        scale = h.sum() ** 2
        cross = Fr(2 * int(numer[0, 1]), int(scale))
        d = Fr(count, 33)
        assert 2 * numer.sum() == scale and cross == d * (1 - d)
        record = (volume[visible], ids[visible], numer)
        if initial is None:
            initial = record
        else:
            np.testing.assert_array_equal(record[0], initial[0])
            np.testing.assert_array_equal(record[1], initial[1])
        gap = Fr(int(np.abs(numer - initial[2]).sum()), int(scale))
        assert gap == 2 * d * (1 - d)
        if count == 16:
            assert gap == Fr(544, 1089)
            print("Five common sections and equal connected fractions. L1 gap", gap)


def form_query(events, cov, pairs, d):
    """Compare exact variance reduction from conditional matrices with Eq. (form gain)."""
    # The four islands are pure droplets, clusters, clusters and droplets.
    m = [Fr(a, 34) for a in (9, 8, 8, 9)]
    label = [2, 4, 4, 2]
    assert sum(m) == 1
    projections = []
    for i, j in pairs:
        b = [Fr(0)] * 25
        b[5 * label[i] + label[j]] += m[i] * m[j]
        b[5 * label[j] + label[i]] += m[j] * m[i]
        projections.append(b)
    moments = []
    for mass, flags in events:
        # Compute the full matrix from body totals, independently of K and B_b.
        bodies = {}
        for i in range(4):
            root = min([i] + [a for (a, b), v in zip(pairs, flags, strict=True) if b == i and v])
            counts = bodies.setdefault(root, [Fr(0)] * 5)
            counts[label[i]] += m[i]
        u = [sum(h[r] * h[s] for h in bodies.values()) for r in range(5) for s in range(5)]
        moments.append((mass, flags, u))
    mean = tuple(sum(p * u[f] for p, _, u in moments) for f in range(25))
    gains = []
    for k in range(6):
        by_answers = Fr(0)
        for answer in (0, 1):
            part = [(p, u) for p, flags, u in moments if flags[k] == answer]
            w = sum(p for p, _ in part)
            by_answers += w * sum(
                (sum(p * u[f] for p, u in part) / w - mean[f]) ** 2 for f in range(25)
            )
        by_formula = (
            sum(sum(cov[k][j] * projections[j][f] for j in range(6)) ** 2 for f in range(25)) / d[k]
        )
        assert by_answers == by_formula
        gains.append(by_answers)
    return mean, gains


def chain(t):
    """Exact enumeration, independently of the path and gain algorithms."""
    v = Fr(16, t * t)
    events = []
    pairs = list(combinations(range(4), 2))
    for row in [[5 - t, v, 5 - t], [5 + t, v, 5 + t], [5, 12 - 2 * v, 5]]:
        r = [Fr(x) / 36 for x in row]
        assert all(0 < x < 1 for x in r)
        for cut in product([0, 1], repeat=3):
            mass = prod(1 - x if lost else x for lost, x in zip(cut, r, strict=True)) / 3
            links = [int(not any(cut[i:j])) for i, j in pairs]
            events.append((mass, links))
    p = [sum(m * e[k] for m, e in events) for k in range(6)]
    assert sum(m for m, _ in events) == 1
    assert p == [Fr(5, 36), Fr(5, 324), Fr(83, 34992), Fr(1, 9), Fr(5, 324), Fr(5, 36)]
    joint = [[sum(m * e[k] * e[j] for m, e in events) for j in range(6)] for k in range(6)]
    assert joint[0][5] == (25 + Fr(2 * t * t, 3)) / 36**2
    cov = [[a - p[k] * p[j] for j, a in enumerate(row)] for k, row in enumerate(joint)]
    w = [21, 25, 25, 21]
    weight = [w[i] * w[j] for i, j in pairs]
    d = [x * (1 - x) for x in p]
    measurement = [(sum(c) / 8) ** 2 / z for c, z in zip(cov, d, strict=True)]
    pair = [
        sum(a**2 * b for a, b in zip(c, weight, strict=True)) / sum(weight) / z
        for c, z in zip(cov, d, strict=True)
    ]
    mean, form = form_query(events, cov, pairs, d)
    assert [round(1e6 * float(form[k]), 3) for k in (1, 2, 3, 4)] == [
        644.714,
        320.862,
        1270.913,
        644.714,
    ]
    if t == 2:
        assert round(1e6 * float(form[0]), 3) == 1186.010
    if t == 4:
        assert round(1e6 * float(form[0]), 3) == 1296.740
    assert form[0] == form[5]
    for gains in (measurement, pair, form):
        best = [pairs[k] for k, a in enumerate(gains) if a == max(gains)]
        if t == 2:
            assert best == [(1, 2)]
        if t == 4:
            assert best == [(0, 1), (2, 3)]
    print(f"t = {t}: gains by pair (connected fraction, pair score, form matrix)")
    print(
        {
            ij: (round(float(a), 8), round(float(b), 8), round(float(c), 10))
            for ij, a, b, c in zip(pairs, measurement, pair, form, strict=True)
        }
    )
    return joint, mean


def partitions(n):
    """Each partition represented once by a restricted growth string."""
    if n == 1:
        yield (0,)
    else:
        for a in partitions(n - 1):
            for x in range(max(a) + 2):
                yield a + (x,)


def optimise(initial, design, intercept, budget, weights, projection, via_law):
    # Minimise the sum of absolute residuals using epigraph variables.
    # Variables parameterise either every pair or every possible partition.
    n = len(initial)
    rows = design.shape[0]

    def score(x):
        return np.r_[np.zeros(n), np.ones(rows)] @ x

    def jac(x):
        return np.r_[np.zeros(n), np.ones(rows)]

    z0 = projection @ initial
    factor = 1.0 / np.sqrt(budget)

    def cost(x):
        return weights @ ((projection @ x - z0) ** 2)

    def derivative(x):
        grad = 2 * projection.T @ (weights * (projection @ x[:n] - z0))
        return np.vstack(
            (
                np.c_[-design, np.eye(rows)],
                np.c_[design, np.eye(rows)],
                np.r_[-factor * grad, np.zeros(rows)],
            )
        )

    def inequalities(x):
        residual = design @ x[:n] + intercept
        return np.r_[x[n:] - residual, x[n:] + residual, factor * (budget - cost(x[:n]))]

    constraints = [{"type": "ineq", "fun": inequalities, "jac": derivative}]
    if via_law:
        constraints.append(
            {
                "type": "eq",
                "fun": lambda x: x[:n].sum() - 1.0,
                "jac": lambda x: np.r_[np.ones(n), np.zeros(rows)],
            }
        )
    midpoint = np.full(n, 1.0 / n) if via_law else np.full(n, 0.5)
    alpha = min(0.5, 0.4 / np.sqrt(max(1.0e-15, cost(midpoint) / budget)))
    start = initial * (1.0 - alpha) + midpoint * alpha
    x0 = np.r_[start, 0.02 + np.abs(design @ start + intercept)]
    result = minimize(
        score,
        x0,
        jac=jac,
        bounds=[(0.0, 1.0)] * len(x0),
        constraints=constraints,
        method="SLSQP",
        options={"ftol": 5.0e-10, "maxiter": 500},
    )
    if not result.success:
        raise RuntimeError(
            (result.message, result.fun, inequalities(result.x).min(), budget, result.nit)
        )
    assert inequalities(result.x).min() > -1.0e-7
    return result.fun


def test_bound():
    # A hidden form mixture need not equal an island's section composition.
    rng = np.random.default_rng(3652)
    n = 4
    i, j = np.triu_indices(n, 1)
    strings = np.asarray(list(partitions(n)))
    laws = (strings[:, i] == strings[:, j]).astype(float).T
    assert laws.shape == (6, 15)
    gaps = []
    for _ in range(18):
        a = rng.integers(1, 20, size=n)
        labels = rng.integers(3, 6, size=n)
        plane = np.array([0, 1, 3, 4])
        pitch = int(rng.integers(2, 12))
        w = a * np.array([0.5, 1.0, 1.0, 0.5])
        w /= w.sum()
        index = rng.integers(len(strings))
        body = strings[index]
        y = laws[:, index]
        cost = w[i] * w[j]
        cost /= cost.sum()
        truth = rng.gamma(0.4, 1, size=(int(rng.integers(1, 4)), 3))
        truth /= truth.sum()
        target = np.zeros((5, 5))
        target[:3, :3] = truth.T @ truth
        for mode in ("section", "model"):
            base, cap, rate, recover = slots(plane, a, labels, body, pitch, target, mode)
            assert len(cap) > 0
            z = (
                w.copy()
                if mode == "section"
                else a * np.array([(pitch + 1) / 2, pitch, pitch, (pitch + 1) / 2])
            )
            z /= z.sum()
            rows = z[:, None] * np.eye(3)[labels - 3]
            offset = (rows.T @ rows - target[:3, :3]).ravel()
            design = np.stack(
                [
                    (np.outer(rows[u], rows[v]) + np.outer(rows[v], rows[u])).ravel()
                    for u, v in zip(i, j, strict=True)
                ],
                axis=1,
            )
            budget = (cap**2 / rate).sum() * rng.uniform(0.1, 0.85)
            lower, lam = solve(base, cap, rate, budget)
            opt = optimise(y, design, offset, budget, cost, np.eye(len(cost)), False)
            np.testing.assert_allclose(opt, lower, atol=2.0e-7, rtol=0)
            q, c, b = recover(lam)
            np.testing.assert_allclose(cost, c)
            np.testing.assert_allclose(b, budget)
            gain, count = transitivity(q, c)
            bound = lower + gain / (2 * lam)
            law = optimise(
                np.eye(laws.shape[1])[index], design @ laws, offset, budget, cost, laws, True
            )
            assert lower <= bound and bound <= law + 2.0e-7, (lower, bound, law)
            gaps.append((abs(opt - lower), count))
    assert sum(a[1] for a in gaps) > 0
    print(
        "Checked",
        len(gaps),
        "examples against independent convex programs.",
        "Maximum discrepancy",
        max(a[0] for a in gaps),
    )


if __name__ == "__main__":
    same_sections()
    (lo, first), (hi, second) = chain(2), chain(4)
    assert first == second
    difference = {(i, j) for i in range(6) for j in range(6) if lo[i][j] != hi[i][j]}
    assert difference == {(0, 5), (5, 0)}
    with threadpool_limits(1):
        test_bound()
