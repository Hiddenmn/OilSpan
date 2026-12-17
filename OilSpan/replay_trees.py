"""Boosted trees for the fifteen unique entries, with either training context."""

import argparse
import json
from pathlib import Path
import zipfile
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits
from graph import extract
from training_data import read_parts, SOURCES, digest
from verify_benchmark import read_volume, indexed_labels, DIGEST
from replay_volume import reference

BASE = Path(__file__).resolve().parent

J, K = np.triu_indices(5)
weight = np.where(J == K, 1.0, 2.0)


def features(d):
    n = len(d["a"])
    a = d["a"].astype(float)
    s = d["pitch"]
    z = d["pos"][:, 0].astype(int)
    nz = d["nz"]
    g = np.arange((nz - 1) * s + 1)[:, None]
    nearest = np.bincount(abs(g - s * np.arange(nz)[None, :]).argmin(1), minlength=nz)
    v = a * nearest[z]
    wt = v / v.sum()
    h = d["form"] * wt[:, None]
    # Nearest section extends each island to a column.
    # Adjacent columns share a face exactly where the measured masks overlap.
    links = d["ij"][d["e"][:, 9] > 0]
    graph = coo_matrix((np.ones(len(links)), links.T), shape=(n, n))
    b, label = connected_components(graph, directed=False)
    masses = np.zeros((b, 5))
    np.add.at(masses, label, h)
    initial = masses.T @ masses
    separate = h.T @ h
    totals = h.sum(0)
    planes = np.zeros((nz, 5))
    np.add.at(planes, z, h)
    sizes = masses.sum(1)
    x = [
        np.log1p(n),
        np.log1p(b),
        np.log1p(s),
        np.log1p(d["width"]),
        nz,
        np.mean(a),
        a.max(),
        np.log1p(v.sum()),
        np.log1p(a.sum()),
        a.sum() / (nz * d["width"] ** 2),
        sizes.max(),
        wt.max(),
        wt @ wt,
        sizes @ sizes,
        len(links) / n,
        len(d["ij"]) / n,
    ]
    contact = d["ij"]
    bins = []
    for lim in [0.0, 0.25, 0.5, 1.0]:
        ii = contact[d["e"][:, 3] <= lim]
        hit = h[ii[:, 0]].T @ h[ii[:, 1]]
        bins.append((hit + hit.T)[J, K])
    shapes = d["x"][:, [1, 2, 5, 6, 7, 8, 9, 10, 15, 18, 21, 22, 26]]
    pooled = h.T @ shapes
    return np.concatenate(
        [
            x,
            initial[J, K],
            separate[J, K],
            totals,
            totals[J] * totals[K],
            masses.max(0),
            h.max(0),
            planes.std(0),
            planes.min(0),
            planes.max(0),
            np.abs(np.diff(planes, axis=0)).mean(0),
            (planes.T @ planes)[J, K],
            pooled.ravel(),
            (d["form"] > 0).mean(0),
            *bins,
        ]
    ), initial[J, K]


def recover(u):
    t = u.clip(min=0)
    return t / np.maximum(1.0, t @ weight)[:, None]


def context_features(d, freq):
    c = d["c"]
    p = c / c.sum(1, keepdims=True)
    u = d["density"]
    origin = freq.astype(float)
    den = origin.sum(1)
    scale = origin / np.maximum(1.0, den)[:, None]
    q = scale @ c
    q /= np.maximum(1e-30, q.sum(1, keepdims=True))
    # Weighted central second moments match numpy.std including constant columns.
    centre = scale @ p
    sd = np.sqrt(np.einsum("ijn,ij->in", (p[None] - centre[:, None]) ** 2, scale))
    m = scale @ u
    t = np.sqrt(np.einsum("ij,ij->i", (u[None, :] - m[:, None]) ** 2, scale))
    return np.c_[q, sd, m, t]


def collect(part, work, lateral):
    obs = read_parts(part, work / "prepared")
    x, b = map(np.stack, zip(*(features(d) for d in obs)))
    y = np.array([d["marked"][J, K] for d in obs])
    counts = []
    stage = []
    density = []
    for d in obs:
        z = d["pos"][:, 0]
        a = d["a"].astype(float) * np.where((z == 0) | (z == d["nz"] - 1), 0.5, 1.0)
        counts.append((a @ d["form"]) * float(d["pitch"] - 1))
        density.append(a.sum() / ((d["nz"] - 1) * d["width"] ** 2))
        # Only native planes in common are pooled for lateral prediction.
        k = d["key"]
        stage.append(repr((k[0], int(k[1]), int(d["nz"]), int(d["pitch"]))) if lateral else k[0])
    out = np.zeros((len(x), 22))
    valid = np.array([len(d["a"]) >= 2 for d in obs])
    c = np.array(counts)
    density = np.array(density)
    f = c / c.sum(1, keepdims=True)
    stage = np.array(stage)
    for g in np.unique(stage):
        i = stage == g
        t = i & valid
        if not t.any():
            continue
        p = c[t].sum(0) / c[t].sum()
        sd = f[t].std(0)
        # Form frequencies and observed cross-field variation. All computed before any label comparison.
        out[i, :5] = p
        out[i, 5:10] = sd
        out[i, 10:15] = f[i] - p
        out[i, 15:20] = np.log((f[i] + 1.0e-3) / (p + 1.0e-3))
        out[i, 20:] = [density[t].mean(), density[t].std()]
    assert np.isfinite(out).all()
    return valid, np.c_[x, out], b, y


def fit(fold, work, lateral):
    tr, valid = [s.split(",") for s in SOURCES[fold]]
    root = work / "trees_fitted" / fold / ("lateral" if lateral else "trees")
    if root.exists():
        raise FileExistsError(root)
    train = [collect(p, work, lateral)[1:] for p in tr]
    val = [collect(p, work, lateral) for p in valid]
    x, b, y = map(np.concatenate, zip(*train))
    losses = []
    root.mkdir(exist_ok=True, parents=True)
    for scale in ["direct", "residual"]:
        for cost in ["mae", "mse"]:
            rows = []
            for k, (a, m) in enumerate(zip(y.T, b.T)):
                t = a if scale == "direct" else a - m
                conf = dict(
                    objective=cost,
                    num_leaves=23,
                    min_data_in_leaf=17,
                    learning_rate=0.055,
                    feature_fraction=0.8,
                    verbosity=-1,
                    num_threads=3,
                    deterministic=True,
                    force_col_wise=True,
                    seed=23,
                )
                model = lgb.train(conf, lgb.Dataset(x, label=t), num_boost_round=240)
                rows.append(model)
            for steps in [40, 100, 160, 240]:
                scores = []
                for keep, xx, bb, yy in val:
                    pred = recover(
                        np.stack(
                            [m.predict(xx, num_iteration=steps, num_threads=3) for m in rows], 1
                        )
                        + (bb if scale == "residual" else 0.0)
                    )
                    scores.append((abs(pred - yy) @ weight)[keep].mean())
                mean = float(np.mean(scores))
                if not losses or min(losses)[0] > mean:
                    for k, m in enumerate(rows):
                        (root / f"{k}.txt").write_text(
                            m.model_to_string(num_iteration=steps), encoding="utf8"
                        )
                losses.append((mean, scale, cost, steps))
            print(fold, scale, cost, "best", min(losses), flush=True)
    meta = dict(train=tr, validation=valid, history=losses, setting=min(losses))
    (root / "settings.json").write_text(json.dumps(meta, indent=2))


def load(folder):
    meta = json.loads((folder / "settings.json").read_text())
    return [
        lgb.Booster(model_str=(folder / f"{i}.txt").read_text(encoding="utf8")) for i in range(15)
    ], meta["setting"][1]


def infer(observed, depths, methods):
    x, b = map(np.stack, zip(*(features(d) for d in observed)))
    counts = []
    den = []
    for d in observed:
        z = d["pos"][:, 0]
        a = d["a"].astype(float) * np.where((z == 0) | (z == d["nz"] - 1), 0.5, 1.0)
        counts.append((a @ d["form"]) * float(d["pitch"] - 1))
        den.append(a.sum() / ((d["nz"] - 1) * d["width"] ** 2))
    c = np.stack(counts)
    u = np.asarray(den)
    p = c / c.sum(1, keepdims=True)
    groups = pd.unique(depths)
    freq = groups[:, None] == np.asarray(depths)[None, :]
    contexts = context_features(dict(c=c, density=u), freq.astype(float))
    j, k = np.where(freq)
    q = contexts[j, :5]
    xt = np.c_[
        x[k], contexts[j, :10], p[k] - q, np.log((p[k] + 1.0e-3) / (q + 1.0e-3)), contexts[j, 10:]
    ]
    output = {}
    for tag, (models, mode) in methods.items():
        if tag == "trees":
            inputs = xt
        else:
            # The refitted baseline computes per-depth moments directly.
            parts = np.zeros((len(p), 22))
            for mask in freq:
                count = c[mask].sum(0) / c[mask].sum()
                parts[mask, :5] = count
                parts[mask, 5:10] = p[mask].std(0)
                parts[mask, 10:15] = p[mask] - count
                parts[mask, 15:20] = np.log((p[mask] + 1.0e-3) / (count + 1.0e-3))
                parts[mask, 20:] = [u[mask].mean(), u[mask].std()]
            inputs = np.c_[x[k], parts[k]]
        val = np.column_stack([m.predict(inputs, num_threads=2) for m in models])
        if mode == "residual":
            val += b[k]
        output[tag] = recover(val)[np.argsort(k)]
    return output


def evaluate(o):
    if o.output.exists():
        raise FileExistsError(o.output)
    if digest(o.archive) != DIGEST:
        raise ValueError("Use the native OilSpan label archive")
    grid = pd.read_csv(BASE / "benchmark" / "locations.csv")
    truth = pd.read_csv(BASE / "benchmark" / "extra_controls.csv")
    table = grid.merge(truth[["part", "field", "lateral"]], on=["part", "field"], validate="1:1")
    if len(table) != 3370:
        raise ValueError("Field list changed")
    if o.first_group:
        table = table.query("region=='centre' and stack=='WI' and depth==625")
    results = []
    loaded = {}
    with zipfile.ZipFile(o.archive) as zf:
        labels = indexed_labels(zf)
        for stack, df in table.groupby("stack", sort=False):
            vol, start = read_volume(zf, labels[stack])
            for region, q in df.groupby("region", sort=False):
                group = (
                    {"P": "HP", "K": "HK", "B1": "HB"}[q.rock.unique().item()]
                    if region == "held"
                    else "P"
                )
                if group not in loaded:
                    loaded[group] = {
                        name: load(o.weights / group / name) for name in ("trees", "lateral")
                    }
                views = []
                for r in q.itertuples():
                    z = r.section0 - start
                    views.append(
                        vol[
                            z : z + 4 * r.pitch + 1,
                            r.row0 : r.row0 + r.width,
                            r.col0 : r.col0 + r.width,
                        ]
                    )
                ds = [extract(a[::s].copy(), int(s)) for a, s in zip(views, q.pitch, strict=True)]
                np.testing.assert_array_equal(q.islands, [len(d["a"]) for d in ds])
                pred = infer(ds, q.depth.to_numpy(), loaded[group])
                refs = np.stack([reference(v)[J, K] for v in views])
                for tag, values in pred.items():
                    error = abs(values - refs) @ weight
                    rows = q[["part", "field", "rock", "region"]].copy()
                    rows["method"] = tag
                    rows["error"] = error
                    rows["saved"] = q[tag]
                    results.append(rows)
                del views
            del vol
            print("Trees", stack, len(df), flush=True)
    result = pd.concat(results)
    if len(result) != 2 * len(table):
        raise AssertionError("Missing scores")
    result["deviation"] = result.error - result.saved
    result.to_csv(o.output, index=False)
    print(
        result.groupby(["method", "region", "rock"])[["error", "saved"]]
        .mean()
        .groupby(level=[0, 1])
        .mean()
    )
    print("Maximum absolute error discrepancy", result.deviation.abs().groupby(result.method).max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    p = actions.add_parser("fit")
    p.add_argument("--fold", choices=list(SOURCES), default="P")
    p.add_argument("--work", type=Path, default=Path("work"))
    p.add_argument("--lateral", action="store_true")
    p = actions.add_parser("evaluate")
    p.add_argument("archive", type=Path)
    p.add_argument("--weights", type=Path, default=BASE.parent / "ComparisonWeights")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--first-group", action="store_true")
    opt = parser.parse_args()
    with threadpool_limits(2):
        if opt.action == "fit":
            fit(opt.fold, opt.work, opt.lateral)
        else:
            evaluate(opt)
