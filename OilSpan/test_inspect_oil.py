"""Exercise tile requests with reference available only on the test side of the API."""

import numpy as np
from test_certified import make
from certified import path, follow
from inspect_oil import blank, update
from forest import queries, area_weight


def check(v, s, ids):
    d, seg, labels = make(v, s)
    q = queries(len(labels))
    i, j = ids
    index = np.nonzero((q[:, 0] == i) & (q[:, 1] == j))[0][0]
    # Equally likely all-separate and all-together partitions for testing.
    n = len(labels)
    eyes = np.eye(n)
    pred = dict(
        island_map=seg - 1,
        pitch=s,
        pair=(eyes + 1.0) * 0.5,
        question=ids,
        pair_given_answer=np.stack([eyes, np.ones_like(eyes)]),
        weights=area_weight(d),
        island_form_shares=np.ones((n, 5)) / (5 * n),
    )
    a = blank(pred)
    tiles, y = path(v, s, seg, ids, v.size)
    t = 0
    assert y == int(labels[i] == labels[j])
    while True:
        out = update(pred, a, len(v))
        assert out["known_area"] == np.count_nonzero(a >= 0) - v[::s].size
        assert np.isclose(out["connected_forms"].sum(), out["volume_connectivity"])
        if out["answer"] != -1:
            assert out["answer"] == y
            break
        z, y1, y2, x1, x2 = out["next_tile"]
        t += 1
        assert tiles[z, y1 // (2 * s), x1 // (2 * s)] == t
        sl = (z, slice(y1, y2), slice(x1, x2))
        assert a[sl].max() == -1
        a[sl] = v[sl] >= 3
    ix = tuple(q.T)
    for info, variant in follow(
        v, seg, d, pred["pair"][ix], index, np.ones(len(q)), [0.5, 1.0, 2.0]
    ):
        # Replay the original frozen trace prefix, including any extra tiles before the queues stopped.
        from certified import partial

        mask, cost, _, _ = partial(v, s, tiles, int(info["budget"] * v[0].size))
        cur = update(pred, mask, info["budget"])
        assert cost == info["paid"] and cur["answer"] == info["answer"]
        np.testing.assert_allclose(variant["both"], cur["pair"][ix])
        assert not len(cur["next_tile"])
    out = update(pred, (v >= 3).astype("i1"), len(v))
    np.testing.assert_array_equal(out["pair"], labels[:, None] == labels[None, :])
    return y, t


def run():
    g = np.random.default_rng(98)
    trials = []
    for k in range(42):
        s = k % 3 + 1
        v = 3 * (g.random((s * 3 + 1, 11, 11)) < g.uniform(0.08, 0.67)).astype("u1")
        d, seg, labels = make(v, s)
        q = queries(len(labels))
        if len(q):
            trials.append(check(v, s, q[g.integers(len(q))]))
    assert {i for i, t in trials} == {0, 1}
    print(
        len(trials),
        "binary trials, both answers,",
        sum(t for _, t in trials),
        "causal requests. All full and capped updates match.",
    )


if __name__ == "__main__":
    run()
