"""Replay the oil-phase-only experiments on native or pre-cropped masks.

Give an input directory with one NumPy volume per source stack. Use --format
native for the dataset's phase codes, binary for 0/1, cropped for local masks.
Measurements use only the five planes. Three-dimensional labels are outcomes.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import label
from threadpoolctl import threadpool_limits
import torch
from replay_transfer import load_unets, segment, ROOT
from predict_oil import OilSpan
from forest_sweep import Sweep
from levels import level, sdf_prob

GRAPH = ["prior", "err", "section_err", "pairs_d", "pairs_t", "pairs_b"]
ANSWERS = GRAPH + ["vol_B", "vol_d", "vol_t", "vol_b"]
METRICS = ANSWERS + ["clvol_B", "sdf_B", "gat", "gps"]


def inputs(o, group, grid):
    key = group.removeprefix("ring_")
    aux = grid.loc[key]
    if o.format == "cropped":
        stem = group
        off = (0, 0, 0)
        code = o.cropped_code
    else:
        stem = key
        off = (0, 0, 0) if group.startswith("ring_") else (int(aux.z0), int(aux.y0), int(aux.x0))
        code = int(aux.codes) if o.format == "native" else 1
    a = np.load(o.directory / (stem + ".npy"), mmap_mode="r", allow_pickle=False)
    if a.ndim != 3:
        raise ValueError(f"Expected a three-dimensional array for {stem}.")

    def read(r):
        z, y, x = np.add(off, (int(r.z), int(r.y), int(r.x)))
        w = int(r.w)
        block = a[z : z + 4 * int(r.s) + 1, y : y + w, x : x + w]
        if block.shape != (4 * int(r.s) + 1, w, w):
            raise ValueError(f"Check the origin and axis order of {stem}.")
        if o.format == "binary" and not np.isin(block, (0, 1)).all():
            raise ValueError(f"Invalid binary mask for {stem}")
        return block == code

    return read


@torch.inference_mode()
def score(cube, r, predictor, nets, cal, graphs, o):
    s = int(r.s)
    obs = cube[::s].copy()
    d, pred, _ = predictor.field(obs, s)
    n = len(d["a"])
    if n != r.n or n < 2:
        raise ValueError(
            f"{r.group}: found {n} measured islands, expected {r.n}. Check phase code or coordinates."
        )
    sweep = Sweep(d, pred["load"])
    i, j = sweep.q.T
    probs = {"graph": sweep.p}
    if not o.graph_only:
        if not o.answers_only:
            probs["sdf"] = cal["sdf"][level(d, sdf_prob(obs, s))]
        for k in nets:
            probs[k] = cal[k][level(d, segment(nets[k], obs, s, o.device))]
    chosen = {"pairs": int(sweep.best("pairs")[0])}
    if not o.graph_only:
        variance = probs["vol"] * (1 - probs["vol"])
        chosen["vol"] = int(np.argmax(sweep.weight * variance)) if variance.max() > 1e-12 else -1
    updates = {}
    for q in set(chosen.values()):
        if q < 0:
            continue
        slope = sweep.slope(q)
        slope[q] = 1.0
        updates[q] = np.clip(sweep.p + (np.arange(2)[:, None] - sweep.p[q]) * slope, 0, 1)

    cc, m = label(cube)
    fractions = np.bincount(cc.ravel(), minlength=m + 1)[1:] / cube.sum()
    truth_total = fractions @ fractions
    ids = pred["island_map"]
    mask = ids >= 0
    found = cc[::s][mask]
    body = np.zeros(n, dtype=int)
    body[ids[mask]] = found
    np.testing.assert_array_equal(body[ids[mask]], found)
    assert min(body) > 0
    true = (body[i] == body[j]).astype(float)
    diag = pred["weights"] @ pred["weights"]

    def section(p):
        return diag + (1 - diag) * (sweep.weight @ p)

    def loss(p):
        return sweep.weight @ np.square(p - true)

    base = section(sweep.p)
    result = dict(
        prior=loss(sweep.p),
        err=abs(base - truth_total),
        section_err=abs(base - section(true)),
    )
    for rule, q in chosen.items():
        if q < 0:
            direct = incident = ans = sweep.p
        else:
            ans = updates[q][int(true[q])]
            direct = sweep.p.copy()
            direct[q] = true[q]
            touched = (i == i[q]) | (j == i[q]) | (i == j[q]) | (j == j[q])
            incident = np.where(touched, ans, sweep.p)
        result[rule + "_q"] = q
        result[rule + "_answer"] = int(true[q]) if q >= 0 else -1
        result[rule + "_d"] = loss(direct)
        result[rule + "_t"] = loss(incident)
        result[rule + "_b"] = loss(ans)
    if o.answers_only:
        result["vol_B"] = loss(probs["vol"])
    elif not o.graph_only:
        from replay_graphs import gc, results

        for k in ("vol", "clvol", "sdf"):
            result[k + "_B"] = loss(probs[k])
        # The response is passed separately to the loss. results() removes it before inference.
        d["truth"] = body
        encoded = gc.encode([d], False, False)
        for k, (weights, norm) in graphs.items():
            inp = gc.apply([x.copy() for x in encoded], norm)
            result[k] = float(results(inp, weights, False, o)[0, 0])
    return result


def run(o):
    if o.output.exists():
        raise FileExistsError(o.output)
    o.output.parent.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(o.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    o.seeds = (23, 67, 109)
    o.weights = ROOT.parent / "ComparisonWeights/graphs"
    order = pd.read_csv(ROOT / "observations/other_masks.csv")
    grid = pd.read_csv(ROOT / "benchmark/grids.csv", dtype={"codes": str}).set_index("stack")
    if o.groups:
        extra = set(o.groups) - set(order.group)
        if extra:
            raise ValueError(f"Unknown groups: {sorted(extra)}")
        order = order[order.group.isin(o.groups)]
    if o.smoke:
        order = order.groupby("group", sort=False).head(1)
    net = OilSpan(ROOT / "weights", device=o.device, marked=False)
    maps = json.loads((ROOT / "benchmark/binary_calibration.json").read_text())
    cal = {k: np.asarray(v) for k, v in maps.items()}
    nets = {}
    graphs = {}
    if o.answers_only:
        nets = {"vol": load_unets("vol", o.device)}
    elif not o.graph_only:
        from replay_graphs import ensemble

        nets = {k: load_unets(k, o.device) for k in ("vol", "clvol")}
        graphs = {k: ensemble(o, k, "P", "binary") for k in ("gat", "gps")}
    cols = GRAPH if o.graph_only else (ANSWERS if o.answers_only else METRICS)
    keys = ["setting", "group", "z", "y", "x", "s", "w", "n"]
    for group, data in order.groupby("group", sort=False):
        read = inputs(o, group, grid)
        rows = []
        for r in data.itertuples():
            vals = score(read(r), r, net, nets, cal, graphs, o)
            rows.append({**{k: getattr(r, k) for k in keys}, **vals})
        t = pd.DataFrame(rows)
        t.to_csv(o.output, mode="a", index=False, header=not o.output.exists())
        delta = np.abs(t[cols].to_numpy() - data[cols].to_numpy()).max(0)
        print(
            group,
            len(rows),
            ", ".join(f"{k} {v:.3g}" for k, v in zip(cols, delta, strict=True)),
            flush=True,
        )
    t = pd.read_csv(o.output)
    assert not t.duplicated(keys).any() and len(t) == len(order)
    t = t.set_index(keys).sort_index()
    ref = order.set_index(keys).sort_index()
    assert ref.index.equals(t.index)
    for rule in ("pairs",) if o.graph_only else ("pairs", "vol"):
        same = t[rule + "_q"] == ref[rule + "_q"]
        np.testing.assert_array_equal(
            t.loc[same, rule + "_answer"], ref.loc[same, rule + "_answer"]
        )
        print(rule, "different query selections", int((~same).sum()))
    print("Absolute differences by score")
    print((t[cols] - ref[cols]).abs().agg(["max", "mean"]).T)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--format", choices=["native", "binary", "cropped"], default="native")
    p.add_argument("--cropped-code", type=int, default=1)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--groups", nargs="+")
    p.add_argument("--smoke", action="store_true")
    choice = p.add_mutually_exclusive_group()
    choice.add_argument("--graph-only", action="store_true")
    choice.add_argument(
        "--answers-only",
        action="store_true",
        help="Only OilSpan responses and the two question choices.",
    )
    o = p.parse_args()
    with threadpool_limits(o.threads):
        run(o)
