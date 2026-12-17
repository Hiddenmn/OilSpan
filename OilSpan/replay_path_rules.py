"""Ablate the path rule with fixed fitted joins and fixed form counts.

All-pairs route and threshold scores require only the measured planes.
The test against all simple paths runs without the archive.
"""

import argparse
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from threadpoolctl import threadpool_limits

import all_pairs
from predict_oil import OilSpan
from training_data import digest
from verify_benchmark import DIGEST, indexed_labels, read_volume, reference_targets

ROOT = Path(__file__).resolve().parent
IDS = ["part", "field"]


def common(n, edges, cost):
    # Lower the probability threshold. Each merge sets the bottleneck value
    # for exactly those pairs whose vertices first meet at that level.
    labels = np.arange(n)
    val = np.eye(n)
    for k in np.argsort(cost, kind="stable"):
        a, b = labels[edges[k]]
        if a == b:
            continue
        left = np.flatnonzero(labels == a)
        right = np.flatnonzero(labels == b)
        val[np.ix_(left, right)] = val[np.ix_(right, left)] = np.exp(-cost[k])
        labels[right] = a
    return val


def paths(edges, load, z):
    n = len(z)
    cost = load[:, 0].astype(float)
    assert (cost >= 0).all() and not load[:, 1:].any()
    assert (edges[:, 0] != edges[:, 1]).all()
    p, keep = all_pairs.calculate(edges, load, z)
    forest = np.eye(n)
    i, j = np.triu_indices(n, 1)
    forest[i, j] = forest[j, i] = p
    # Costs are nonnegative log losses. Preserve any explicit zero-cost edge.
    a, b = edges.T
    assert len(np.unique(np.minimum(a, b) * n + np.maximum(a, b))) == len(a)
    graph = csr_matrix((cost, (a, b)), shape=(n, n))
    route = np.exp(-dijkstra(graph, directed=False))
    weak = common(n, edges[keep], cost[keep])
    # The common-threshold result agrees with the one on the full candidate graph.
    np.testing.assert_allclose(weak, common(n, edges, cost), atol=1e-12, rtol=0)
    assert (forest <= route + 1e-12).all() and (route <= weak + 1e-12).all()
    return np.stack([forest, route, weak])


def check_routes():
    rng = np.random.default_rng(9157)
    trials = 0
    for n in range(2, 9):
        e = np.asarray(np.triu_indices(n, 1)).T.astype(np.int32)
        for density in [0.0, 0.25, 0.55, 0.85, 1.0]:
            edges = e[rng.random(len(e)) < density]
            load = np.zeros((len(edges), 5), "f")
            load[:, 0] = rng.integers(0, 9, len(edges)) * 0.25
            z = np.arange(n, dtype=np.int32) % 3
            forest, route, weak = paths(edges, load, z)
            _, keep = all_pairs.calculate(edges, load, z)
            ref = np.zeros((3, n, n))
            adj = [[] for _ in range(n)]
            for (a, b), r, t in zip(edges, np.exp(-load[:, 0].astype(float)), keep, strict=True):
                adj[a].append((b, r, t))
                adj[b].append((a, r, t))
            # Enumerate simple paths explicitly, including ties and unit probabilities.
            for start in range(n):
                stack = [([start], 1.0, 1.0, True)]
                while stack:
                    path, prod, w, on_tree = stack.pop()
                    last = path[-1]
                    ref[:, start, last] = np.maximum(ref[:, start, last], [prod * on_tree, prod, w])
                    for x, r, t in adj[last]:
                        if x not in path:
                            stack.append((path + [x], prod * r, min(w, r), on_tree and t))
            np.testing.assert_allclose([forest, route, weak], ref, atol=1e-12, rtol=0)
            trials += 1
    print("Graphs checked by enumerating simple paths:", trials)


def predicted(r):
    edges = np.asarray(r["candidate"], np.int32).reshape(-1, 2)
    z = r["centres"][:, 0]
    probs = np.mean([paths(edges, h, z) for h in r["load"]], axis=0)
    np.testing.assert_allclose(probs[0], r["pair"], atol=1e-7, rtol=0)
    m = r["island_form_shares"]
    u = m.T @ probs @ m
    assert (u[:-1] <= u[1:] + 1e-12).all()
    return probs, u


def score(row, prediction, matrices, cube):
    prob, u = matrices
    target, body = reference_targets(cube, prediction, row.pitch)
    a, b = np.triu_indices(len(body), 1)
    w = prediction["weights"]
    result = {"part": row.part, "field": row.field}
    for q, x, label in zip(prob, u, ["forest", "route", "threshold"], strict=True):
        result["B_" + label] = np.average(
            (q[a, b] - (body[a] == body[b])) ** 2, weights=w[a] * w[b]
        )
        result["C_" + label] = np.abs(x - target).sum()
        result["total_" + label] = x.sum()
    np.testing.assert_allclose(result["B_forest"], row.B, atol=2e-6, rtol=1e-5)
    np.testing.assert_allclose(result["C_forest"], row.band_error, atol=2e-6, rtol=1e-5)
    return result


@torch.inference_mode()
def run(o):
    if o.output.exists():
        raise FileExistsError(o.output)
    if digest(o.archive) != DIGEST:
        raise ValueError("Use the OilSpan v1.0.0 archive")
    o.output.parent.mkdir(parents=True, exist_ok=True)
    loc = pd.read_csv(ROOT / "benchmark/locations.csv")
    engines = {}
    saved = []
    with zipfile.ZipFile(o.archive) as z:
        idx = indexed_labels(z)
        for name, scan in loc.groupby("stack", sort=False):
            volume, offset = read_volume(z, idx[name])
            for (region, first), group in scan.groupby(["region", "section0"], sort=False):
                fold = (
                    {"P": "HP", "B1": "HB", "K": "HK"}[group.rock.iloc[0]]
                    if region == "held"
                    else ""
                )
                if fold not in engines:
                    engines[fold] = OilSpan(ROOT / "weights" / fold, o.device, True)
                step = int(group.pitch.unique().item())
                assert group.depth.eq(first - offset).all()

                def view(r, source=volume, step=step):
                    v = source[
                        r.depth : r.depth + 4 * step + 1,
                        r.row0 : r.row0 + r.width,
                        r.col0 : r.col0 + r.width,
                    ]
                    assert v.shape == (4 * step + 1, r.width, r.width)
                    return v

                rows = list(group.itertuples())
                samples = [view(r)[::step].copy() for r in rows]
                for r, pred in zip(
                    rows, engines[fold].predict(samples, step, match="scan"), strict=True
                ):
                    estimates = predicted(pred)
                    saved.append(score(r, pred, estimates, view(r)))
                if o.first_group:
                    break
            print(name, len(saved), "evaluations", flush=True)
            del view, volume
            if o.first_group:
                break
    data = pd.DataFrame(saved).set_index(IDS)
    assert data.index.is_unique
    if not o.first_group:
        assert len(data) == len(loc) == 3370
        data = data.loc[loc.set_index(IDS).index]
    data.to_csv(o.output)
    ref = ROOT / "observations" / "path_rules.csv"
    if ref.is_file():
        t = pd.read_csv(ref).set_index(IDS).loc[data.index, data.columns]
        print("Maximum discrepancy", (data - t).abs().max().max())
        np.testing.assert_allclose(data, t, rtol=1e-5, atol=2e-6)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path, nargs="?")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--output", type=Path)
    p.add_argument("--first-group", action="store_true")
    p.add_argument("--test", action="store_true", help="Check small graphs without data")
    o = p.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(1):
        if o.test:
            check_routes()
        elif o.archive is not None and o.output is not None:
            run(o)
        else:
            p.error("Supply the data and --output, or run --test")
