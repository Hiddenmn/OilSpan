"""Exercise the release predictor in isolation, then optionally compare to the research pipeline."""

from pathlib import Path
import argparse
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from predict_oil import OilSpan, measured


def valid(out, check):
    p = out["pair"]
    n = len(out["area"])
    assert p.shape == (n, n) and np.isfinite(p).all()
    assert p.min() >= -1e-6 and p.max() <= 1 + 1e-6
    np.testing.assert_allclose(p, p.T, atol=2.0e-6)
    np.testing.assert_array_equal(np.diag(p), np.ones(n))
    assert np.linalg.eigvalsh(p).min() > -2.0e-5
    assert set(np.unique(out["island_map"])) - {-1} == set(range(n))
    if check:
        u = out["connected_forms"]
        assert u.shape == (5, 5) and u.min() >= -1.0e-8 and u.sum() <= 1 + 1e-6
        np.testing.assert_allclose(u, u.T, atol=1.0e-8)
        m = out["island_form_shares"]
        assert abs(m.sum() - 1) < 1.0e-7
        np.testing.assert_allclose(m.T @ p @ m, u, atol=1e-7)
    else:
        assert "connected_forms" not in out
    if "pair_given_answer" in out:
        a, b = out["question"]
        updated = out["pair_given_answer"]
        np.testing.assert_allclose(updated[:, a, b], [0, 1], atol=1e-6)
        np.testing.assert_allclose(p[a, b], out["link_probability"], atol=3e-6)
        if check:
            np.testing.assert_allclose(m.T @ updated @ m, out["matrix_given_answer"], atol=1e-6)
        assert out["expected_gain"] >= 0.0


def synthetic(weights, device):
    net = OilSpan(weights, device, True)
    x = np.zeros((5, 64, 64), "u1")
    for bad, s, m in [
        (x, 8, True),
        (x.astype(float) + 0.2, 8, False),
        (x + 8, 8, True),
        (x[0], 8, True),
        (x + 3, 0, True),
        (x + 3, 8, False),
    ]:
        try:
            if bad is x:
                net.predict([bad], s)
            else:
                measured(bad, s, m)
        except ValueError:
            continue
        raise AssertionError("Invalid input accepted")
    x[0, 9:23, 20:25] = 3
    only = net.predict([x], 8, ask="forms")[0]
    valid(only, True)
    assert only["section_connectivity"] == 1.0 and max(only["question"]) < 0
    x[-1, 31:35, 25:27] = 7
    disjoint = net.predict([x], 8, ask="pairs")[0]
    valid(disjoint, True)
    assert disjoint["pair"][0, 1] == 0.0 and disjoint["question"][0] < 0
    x[1, 16:26, 16:23] = 4
    x[2, 20:32, 20:24] = 5
    x[3, 27:34, 23:27] = 6
    x[:, 36:44, 39:43] = 6
    masks = x >= 3
    replace = np.where(masks, 7, 0).astype("u1")
    for kind in ("pairs", "forms", "sum"):
        u = net.predict([x, replace], 8, "scan", kind)
        for out in u:
            valid(out, True)
        assert "pair_given_answer" in u[0]
        np.testing.assert_allclose(u[0]["pair"], u[1]["pair"], atol=2e-6)
    w = net.predict([x], 8)[0]
    assert w["matching"] == "none" and all(w["multipliers"] == 1)
    np.testing.assert_allclose(
        w["connected_forms"], net.predict([x], 8, "none")[0]["connected_forms"]
    )
    g = net.predict([x, replace], 8)
    assert all(r["matching"] == "scan" for r in g)
    v = OilSpan(weights, device, False).predict([masks], 8, ask="pairs")[0]
    valid(v, False)
    np.testing.assert_allclose(v["pair"], u[0]["pair"], atol=2e-6)
    print("PASS synthetic tests, including missing contacts and binary inputs.", flush=True)
    return net


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    op = ap.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(1):
        synthetic(Path("weights"), op.device)
        print("Binary masks, labels, probabilities and all three questions passed.")
