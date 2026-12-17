"""Recompute field scores with three, five and nine equally spaced sections.

Changes to form codes respect connected regions in the measured section.
The reference always uses the original, unaltered field.
"""

from concurrent.futures import ThreadPoolExecutor
import argparse
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
import torch
from threadpoolctl import threadpool_limits
from predict_oil import OilSpan
from graph import label_slices
from training_data import digest
from verify_benchmark import read_volume, indexed_labels, DIGEST

ROOT = Path(__file__).resolve().parent
KEY = ["part", "field", "m", "step", "rate", "draw"]


def target(vol):
    lab, n = ndi.label(vol >= 3)
    idx = lab > 0
    if not n:
        raise ValueError("empty reference")
    h = np.bincount(
        lab[idx].astype(np.int64) * 5 + (vol[idx].astype(int) - 3), minlength=(1 + n) * 5
    )
    c = h.reshape(n + 1, 5)[1:]
    assert c.sum() == idx.sum()
    u = c.T @ c / c.sum() ** 2
    return lab, u


def nearest(a, s):
    nz = (len(a) - 1) * s + 1
    idx = (np.arange(nz) + (s - 1) // 2) // s
    return target(a[idx])[1]


def altered(a, rate, seed, j, part):
    rng = np.random.default_rng([seed, j, {"te8": 1, "an16": 2}[part]])
    b = a.copy()
    for z, plane in enumerate(a):
        for c in range(3, 8):
            lab, n = ndi.label(plane == c)
            if not n:
                continue
            flips = rng.random(n) < rate / 100.0
            values = 3 + (c - 3 + rng.integers(1, 5, n)) % 5
            v = np.r_[c, np.where(flips, values, c)].astype(np.uint8)
            ix = lab > 0
            b[z][ix] = v[lab[ix]]
    np.testing.assert_array_equal(a >= 3, b >= 3)
    return b, float((a != b).sum() / max(1, (a >= 3).sum()))


def brier(p, y, w):
    ii, jj = np.triu_indices(len(w), 1)
    m = w[ii] * w[jj]
    if not len(m):
        return np.nan
    return np.average(np.square(p[ii, jj] - (y[ii] == y[jj])), weights=m)


def labels_on_planes(idmap, ref):
    # First pixel of every island, with a check of the entire component.
    ids, ind = np.unique(idmap, return_index=True)
    hit = ref.ravel()[ind[ids >= 0]]
    assert np.all(hit > 0)
    keep = idmap >= 0
    np.testing.assert_array_equal(hit[idmap[keep]], ref[keep])
    return hit


def score(out, t, obs, step, rate):
    lab, u = target(t)
    m = out["island_map"]
    n = len(out["area"])
    base = (len(m) - 1) // 2
    anchors = m[::base]
    common = np.unique(anchors)
    common = common[common >= 0]
    idx = np.searchsorted(common, anchors)
    idx[anchors < 0] = -1
    # Relabelling does not change the oil mask on any of the three common planes.
    baseline = label_slices(t[:: (len(t) // 2)])[0] - 1
    np.testing.assert_array_equal(idx, baseline)
    y = labels_on_planes(idx, lab[:: (len(t) // 2)])
    ww = out["area"][common].astype("d") * np.where(out["centres"][common, 0] == base, 1.0, 0.5)
    p = out["pair"]
    all_y = labels_on_planes(m, lab[::step])
    all_w = out["weights"]
    prior = p[np.ix_(common, common)]
    observed = out["measured_form"] * all_w[:, None]
    direct = observed.T @ p @ observed
    v = out["connected_forms"]
    record = dict(
        n=n,
        common=len(common),
        true=u.sum(),
        err=np.abs(v - u).sum(),
        gamma=abs(v.sum() - u.sum()),
        measured=np.abs(direct - u).sum(),
        # Nearest-plane replication is a spacing control. It was not a noise comparator.
        nearest=np.abs(nearest(obs, step) - u).sum() if rate == 0 else np.nan,
        b=brier(p, all_y, all_w),
        fixed=brier(prior, y, ww),
    )
    return record, idx


@torch.inference_mode()
def run(o, pool):
    if o.output.exists():
        raise FileExistsError(o.output)
    if digest(o.archive) != DIGEST:
        raise ValueError("Expected OilSpan_labels_v1.0.0.zip")
    torch.set_num_threads(o.threads)
    o.output.parent.mkdir(exist_ok=True, parents=True)
    sites = pd.read_csv(ROOT / "benchmark/locations.csv").query("region=='centre'")
    ref = pd.read_csv(ROOT / "observations/density.csv")
    if o.settings == "spacing":
        ref = ref.query("rate==0")
    if o.settings == "noise":
        ref = ref.query("m==5")
    opt = ref.groupby("m")["level"].agg(lambda x: x.unique().item()).to_dict()
    if o.model != "volume":
        model = OilSpan(ROOT / "weights", device=o.device, marked=True)
    if o.model != "graph":
        from replay_volume import load_networks, reconstruct

        nets = load_networks("resunet", "P", ROOT.parent / "ComparisonWeights", o.device)
    panel = ref.merge(
        sites[["part", "field", "stack", "pitch", "width", "section0", "row0", "col0"]],
        on=KEY[:2],
        validate="many_to_one",
    )
    assert len(panel) == len(ref)
    with zipfile.ZipFile(o.archive) as zf:
        labels = indexed_labels(zf)
        for stack, sl in panel.groupby("stack", sort=False):
            volume, start = read_volume(zf, labels[stack])

            def cube(r):
                z = r.section0 - start
                return volume[
                    z : z + 4 * r.pitch + 1, r.row0 : r.row0 + r.width, r.col0 : r.col0 + r.width
                ]

            if o.smoke:
                sl = sl[sl.section0 == sl.section0.min()]
            for (m, rate, draw), part in sl.groupby(["m", "rate", "draw"], sort=False):
                step = int(part.step.unique().item())
                rows = []
                for _, group in part.groupby("section0", sort=False):
                    records = list(group.sort_values("field").itertuples(index=False))
                    inp = []
                    noise = []
                    for r in records:
                        x = cube(r)[::step].copy()
                        assert x.shape == (m, r.width, r.width)
                        if rate:
                            x, n = altered(x, rate, draw, r.field, r.part)
                        else:
                            n = 0.0
                        noise.append(n)
                        inp.append(x)
                    if o.model != "volume":
                        pred = model.predict(inp, step, "scan")
                    if o.model != "graph":
                        counts, matrix = reconstruct(nets, inp, step, [opt[m]], o.device, pool)
                    for j, r in enumerate(records):
                        row = {k: getattr(r, k) for k in KEY}
                        row["noise"] = noise[j]
                        if o.model != "volume":
                            values, _ = score(pred[j], cube(r), inp[j], step, rate)
                            values.pop("true")
                            row.update(values)
                        if o.model != "graph":
                            assert counts[j] == r.n
                            row["res"] = np.abs(matrix[j, 0] - target(cube(r))[1]).sum()
                            row["level"] = opt[m]
                        rows.append(row)
                t = pd.DataFrame(rows)
                t.to_csv(o.output, index=False, mode="a", header=not o.output.exists())
                print(stack, m, rate, draw, len(t), flush=True)
            volume = None
    check = pd.read_csv(o.output).set_index(KEY)
    if not o.smoke:
        assert len(check) == len(ref)
    assert not check.index.has_duplicates
    old = ref.set_index(KEY).loc[check.index, check.columns]
    print(abs(check - old).max().to_string())
    np.testing.assert_allclose(check, old, atol=2e-6, rtol=0, equal_nan=True)
    print("Reproduced", len(check), "scores under changes to sampling and labels.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--settings", choices=["spacing", "noise", "all"], default="all")
    p.add_argument("--model", choices=["graph", "volume", "both"], default="both")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--smoke", action="store_true")
    o = p.parse_args()
    with threadpool_limits(o.threads), ThreadPoolExecutor(o.threads) as pool:
        run(o, pool)
