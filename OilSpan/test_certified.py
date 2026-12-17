"""Bounding partitions, exact projection identities and absence of access outside a paid prefix."""

import numpy as np
from scipy import ndimage as ndi
from itertools import product
from certified import partial, certificates, contract, path, follow
from forest import queries, area_weight
from graph import label_slices


def eq(r, q):
    return (r[q[:, 0]] == r[q[:, 1]]).astype(float)


def make(v, s):
    seg, boxes, pos = label_slices(v[::s])
    n = len(pos)
    rep = np.full(n, seg.size)
    nz, yy, xx = np.where(seg > 0)
    np.minimum.at(rep, seg[nz, yy, xx] - 1, yy * v.shape[2] + xx)
    d = dict(pos=pos, rep=rep, a=boxes[:, 4], nz=len(seg), pitch=s)
    return d, seg, ndi.label(v >= 3)[0].reshape(len(v), -1)[s * pos[:, 0].astype(int), rep]


def laws():
    # Exhaustive tiny partitions of representatives under a nonuniform distribution of island areas.
    d = dict(
        nz=4,
        a=np.array([2.0, 4.0, 7.0, 3.0, 5.0, 1.0]),
        pos=np.array([[x] for x in [0, 1, 2, 2, 2, 3]]),
    )
    q = queries(6)
    low = np.array([0, 0, 2, 2, 4, 5])
    high = np.array([0, 0, 0, 0, 0, 5])
    proj = contract(d, q, low, high)
    w = area_weight(d)
    sets = [np.flatnonzero(low == j) for j in np.unique(low)]
    for x in product(range(2), repeat=6):
        p = eq(np.array(x), q)
        u = proj(p)
        m = np.zeros_like(p)
        for indices in product(*sets):
            labels = np.empty(6, int)
            a = 1.0
            for y, t in zip(sets, indices):
                labels[y] = 2 * high[t] + x[t]
                a *= w[t] / w[y].sum()
            m += a * eq(labels, q)
        np.testing.assert_allclose(u, m, atol=1.0e-14)
    print("All 64 two-colour inputs yield coherent mixtures after projection.")


def run():
    laws()
    rng = np.random.default_rng(7683)
    counts = np.zeros(3, int)
    n = 0
    for side in (None, 3, 7):
        for s in (2, 3, 4):
            for _ in range(22):
                v = (3 * (rng.random((4 * s + 1, 15, 17)) < rng.uniform(0.17, 0.55))).astype("u1")
                if rng.random() < 0.5:
                    v = v.transpose(0, 2, 1)
                d, seg, r = make(v, s)
                q = queries(len(r))
                if not len(q):
                    continue
                j = rng.integers(len(q))
                y = eq(r, q)
                p = rng.random(len(q))
                slope = np.zeros_like(p)
                slope[j] = 1.0
                budgets = [0.4, 1, 2, 4, 20]
                for info, vals in follow(v, seg, d, p, j, slope, budgets, side=side):
                    cap = int(info["budget"] * v.shape[1] * v.shape[2])
                    tickets, ans = path(v, s, seg, q[j], cap, side)
                    a, cost, nt, ns = partial(v, s, tickets, cap, side)
                    assert (
                        cost <= cap
                        and cost == info["paid"]
                        and nt == info["tiles"]
                        and ns == info["planes"]
                    )
                    assert cost == np.count_nonzero(a != -1) - seg.size
                    b = v.copy()
                    b[a < 0] = 3 - v[a < 0]
                    ticket2, y2 = path(b, s, seg, q[j], cap, side)
                    assert ans == y2
                    np.testing.assert_array_equal(tickets, ticket2)
                    low, high = certificates(a, s, d)
                    assert np.all(eq(low, q) <= y) and np.all(y <= eq(high, q))
                    yp = info["answer"]
                    counts[yp] += 1
                    assert yp < 0 or yp == y[j]
                    if ans >= 0:
                        assert yp == ans
                    pr = contract(d, q, low, high)
                    for before, after in [("prior", "project"), ("condition", "both")]:
                        x = vals[before]
                        u = vals[after]
                        np.testing.assert_allclose(u, pr(x), atol=1.0e-12)
                        np.testing.assert_allclose(u, pr(u), atol=1.0e-12)
                        np.testing.assert_allclose(
                            pr.wt @ ((x - y) ** 2 - (u - y) ** 2 - (x - u) ** 2), 0.0, atol=1.0e-12
                        )
                    n += 1
                assert yp == y[j]
    assert min(counts) > 0
    print(
        n,
        "cap checks",
        counts,
        "negative/positive/unresolved. Unknown pixels inverted, same cost and decisions.",
    )


if __name__ == "__main__":
    run()
