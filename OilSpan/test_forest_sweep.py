"""Verify quadratic path sweeps by complete enumeration and direct covariance."""

import itertools
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits
import forest as fr
import forest_gram
from forest_sweep import Sweep


def enumerate_forest(d, r):
    n = len(d["a"])
    edges = d["ij"]
    q = fr.queries(n)
    # Independent Kruskal, with ties resolved by the initial edge order.
    comp = [{i} for i in range(n)]
    keep = []
    for k in sorted(range(len(edges)), key=lambda k: r[k, 0]):
        i, j = edges[k]
        if j in comp[i]:
            continue
        c = comp[i] | comp[j]
        for v in c:
            comp[v] = c
        keep.append(k)
    ij = edges[keep]
    prob = np.exp(-r[keep, 0].astype(float))
    total = 0.0
    moment = np.zeros((len(q), len(q)))
    for bits in itertools.product([False, True], repeat=len(ij)):
        active = np.array(bits, bool)
        p = np.prod(np.where(active, prob, 1 - prob))
        a, b = ij[active].T
        mat = csr_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
        _, y = connected_components(mat, directed=False)
        flag = (y[q[:, 0]] == y[q[:, 1]]).astype(float)
        moment += p * np.outer(flag, flag)
        total += p
    np.testing.assert_allclose(total, 1.0, atol=1.0e-12)
    return moment


def verify(d, r, M, brute=True):
    s = Sweep(d, r, M)
    if brute:
        moment = np.mean([enumerate_forest(d, t) for t in r], axis=0)
        p = np.diag(moment)
        K = moment - np.outer(p, p)
    else:
        import pivot

        ref = pivot.Search(d, r, M, gpu=False)
        p = ref.p
        K = ref.rows(np.arange(len(p)))
    np.testing.assert_allclose(p, s.p, atol=5.0e-13, rtol=1.0e-12)
    rows = np.array([s.row(j) for j in range(len(p))])
    np.testing.assert_allclose(K, rows, atol=5.0e-13, rtol=1.0e-12)
    i, j = fr.queries(len(d["a"])).T
    a = M[i, :, None] * M[j, None, :]
    A = a + a.transpose(0, 2, 1)
    Cov = np.tensordot(K, A, axes=([1], [0]))
    u, v = s.upper_indices
    np.testing.assert_allclose(Cov[:, u, v], s.cross, atol=5.0e-13, rtol=1.0e-12)
    V = np.where(p * (1 - p) > 1e-12, p * (1 - p), np.inf)
    expected = {
        "pairs": ((K * K) @ s.weight) / V,
        "forms": np.sum(Cov**2, axis=(1, 2)) / V,
        "sum": np.sum(Cov, axis=(1, 2)) ** 2 / V,
    }
    np.testing.assert_allclose(forest_gram.gains(s), expected["pairs"], atol=1.0e-11)
    for name, values in expected.items():
        if name == "pairs":
            assert (s.bound + 1.0e-11 >= values).all(), (s.bound, values)
            if len(r) == 1:
                np.testing.assert_allclose(s.bound, values, atol=1e-11)
        else:
            np.testing.assert_allclose(values, s.gains[name], atol=1.0e-11)
        idx, g = s.best(name)
        if idx == -1:
            assert not np.any(s.valid)
        else:
            np.testing.assert_allclose(g, values[idx], atol=1e-11)
        np.testing.assert_allclose(g, values.max(), atol=1.0e-11)
    if brute:
        validate_disjoint_update(moment, p, K, V, A, i, j)


def validate_disjoint_update(moment, p, K, variance, A, i, j):
    """Excess model risk of updating only pairs incident on the question."""
    for q in np.flatnonzero(np.isfinite(variance)):
        mask = (i != i[q]) & (i != j[q]) & (j != i[q]) & (j != j[q])
        if not mask.any():
            continue
        design = A[mask].reshape(mask.sum(), -1)
        # The enumerated two-pair table supplies both conditional means.
        positive = moment[q, mask] / p[q]
        negative = (p[mask] - moment[q, mask]) / (1 - p[q])
        projected = p[mask] @ design
        e1 = positive @ design - projected
        e0 = negative @ design - projected
        expected = p[q] * np.dot(e1, e1) + (1 - p[q]) * np.dot(e0, e0)
        cross = K[q, mask] @ design
        np.testing.assert_allclose(
            expected, np.dot(cross, cross) / variance[q], atol=2e-13, rtol=1e-10
        )


def random_trials():
    rng = np.random.default_rng(971)
    for rep in range(175):
        n = int(rng.integers(2, 10)) if rep < 160 else int(rng.integers(12, 35))
        edges = fr.queries(n)
        if rep % 6 == 0:
            edges = edges[edges[:, 1] == edges[:, 0] + 1]
        elif rep % 6 == 1:
            edges = edges[edges[:, 0] == 0]
        elif rep % 6 == 2:
            edges = edges[(edges[:, 0] % 3) == (edges[:, 1] % 3)]
        elif rep % 6 == 3:
            edges = edges[rng.random(len(edges)) < 0.35]
        elif rep % 6 == 4:
            edges = edges[:0]
        nfit = (1, 2, 3, 1, 3)[rep % 5]
        d = dict(a=rng.integers(1, 2500, n), ij=edges, pos=rng.integers(0, 5, (n, 3)), nz=5)
        r = np.zeros((nfit, len(edges), 5))
        r[:, :, 0] = rng.uniform(0.01, 1.8, (nfit, len(edges)))
        if rep % 7 == 0:
            r[:, :, 0] = rng.choice([0.0, 0.06, 0.9, 8.0, 18.0], (nfit, len(edges)))
        if rep % 17 == 0:
            r[:, :, 0] = 0.0
        M = rng.random((n, [1, 5, 3][rep % 3]))
        M /= M.sum()
        verify(d, r, M, rep < 160)
    print(
        "PASS. 160 enumerated forests and mixtures including disjoint matrix updates, plus 15 direct covariance checks."
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        random_trials()
