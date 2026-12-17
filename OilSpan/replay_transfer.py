"""Single-connection checks on the eight segmented hydrogen scans of Clashach sandstone.

Jangda et al. (2024), Zenodo v2, https://doi.org/10.5281/zenodo.10500728
Input is a directory of the original zip files. No training or tuning on these images.
"""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from scipy.ndimage import label
from threadpoolctl import threadpool_limits
import torch

from levels import level, sdf_prob
from forest_sweep import Sweep
from predict_oil import OilSpan
from volume_models import StackNet, signed, conditioned

ROOT = Path(__file__).resolve().parent
# File names and checksums as recorded by Zenodo.
FILES = {
    "07_Exp1_Drainage1_Segmented.zip": "a7b2a25680edc069803b8368ca97a2f0",
    "10_Exp1_Imbibition1_Segmented.zip": "86802b6f3f7d7d368bc5b2b209194141",
    "13_Exp1_Drainage2_Segmented.zip": "378b298980d589d8a41f26c606689f52",
    "16_Exp1_Imbibition2_Segmented.zip": "ed51f722917d65e89b78abe5f4d5a996",
    "19_Exp2_Drainage1_Segmented.zip": "034862cbd4795f9f3b6f27a2ca7db2be",
    "22_Exp2_Imbibition1_Segmented.zip": "9efafcd9c53122812e964375d12fe199",
    "25_Exp2_Drainage2_Segmented.zip": "c46d84b50afde3e6bc3552bce8962f74",
    "28_Exp2_Imbibition2_Segmented.zip": "56e71a83ece493db587846b0b7967894",
}
METHODS = ("graph", "vol", "clvol", "sdf")
POLICIES = ("vol", "graph")
STEP = 8
SIZE = 160
ORIGIN = 160
PLANES = 1207
LAYERS = 36
OFFSET = (PLANES - LAYERS * 33) // 2


def intervals(path, subset=None):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != FILES[path.name]:
            raise ValueError(f"Check the file against the Zenodo v2 record: {path.name}")
    with zipfile.ZipFile(path) as zf:
        entries = [x for x in zf.infolist() if x.filename.lower().endswith(".raw")]
        if len(entries) != 1 or entries[0].file_size != PLANES * 800**2:
            raise ValueError(f"Expected one 8-bit 800 by 800 by 1207 scan in {path.name}.")
        with zf.open(entries[0]) as raw:
            raw.read(OFFSET * 800**2)
            for layer in range(LAYERS):
                data = raw.read(33 * 800**2)
                if subset is not None and layer not in subset:
                    continue
                v = np.frombuffer(data, np.uint8).reshape(33, 800, 800)
                if v.max() > 3:
                    raise ValueError("Unexpected phase ID.")
                yield layer, v
            raw.read()  # finish the ZIP checksum


def load_unets(tag, device):
    models = []
    for seed in (23, 67, 109):
        net = StackNet()
        path = ROOT.parent / "ComparisonWeights" / "binary" / tag / f"stack_{seed}.pt"
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models.append(net.eval().to(device, memory_format=torch.channels_last_3d))
    return models


@torch.inference_mode()
def segment(nets, obs, step, device, fp32=False):
    x = torch.as_tensor(np.stack([signed(y) for y in obs]), device=device)[None]
    with torch.autocast(
        device_type=device, dtype=torch.bfloat16, enabled=device == "cuda" and not fp32
    ):
        a = conditioned(x, step)
        y = sum(m(a).sigmoid() for m in nets)
        del a
        a = conditioned(x.flip(1), step)
        y += sum(m(a).sigmoid().flip(1) for m in nets)
    field = (y[0] / (2 * len(nets))).cpu().numpy()
    field[::step] = obs
    return np.rint(255 * field).astype(np.uint8)


def explicit_joint(sweep, query):
    """Directly force an edge set on each tree. This check uses no covariance identity."""
    if query < 0:
        return 0.0
    start, end = sweep.q[query]
    joint = np.zeros(len(sweep.p))
    n = len(sweep.w)
    for edges, r in sweep.trees:
        adj = [[] for _ in range(n)]
        for ident, (u, v) in enumerate(edges):
            adj[u].append((v, ident))
            adj[v].append((u, ident))
        parent = {start: (None, None)}
        todo = [start]
        while todo:
            u = todo.pop()
            for v, ident in adj[u]:
                if v not in parent:
                    parent[v] = (u, ident)
                    todo.append(v)
        if end not in parent:
            continue
        prob = 1.0
        forced = r.copy()
        v = end
        while v != start:
            v, ident = parent[v]
            prob *= r[ident]
            forced[ident] = 1.0
        mat = np.zeros((n, n))
        for root in range(n):
            queue = [(root, -1, prob)]
            while queue:
                v, previous, p = queue.pop()
                mat[root, v] = p
                for nxt, ident in adj[v]:
                    if nxt != previous:
                        queue.append((nxt, v, p * forced[ident]))
        joint += mat[tuple(sweep.q.T)] / len(sweep.trees)
    target = sweep.row(query) + sweep.p[query] * sweep.p
    err = float(np.max(np.abs(target - joint)))
    if err > 1.0e-10:
        raise ValueError(f"Joint probability disagrees by {err}")
    return err


def forecast(probs, k, sweep):
    out = {}
    for name, v in probs.items():
        after = np.stack([v.copy(), v.copy()])
        if k >= 0:
            p = v[k]
            if p * (1.0 - p) > 1.0e-12:
                if name == "graph":
                    after += (np.arange(2)[:, None] - p) * sweep.slope(k)
                else:
                    joint = np.minimum(v, p)
                    after[1] = joint / p
                    after[0] = (v - joint) / (1.0 - p)
            after[:, k] = np.arange(2)
        out[name] = np.clip(after, 0.0, 1.0)
    return out


def measure(d, pred, obs, nets, cal, device, fp32=False):
    sweep = Sweep(d, pred["load"])
    i, j = sweep.q.T
    np.testing.assert_allclose(pred["pair"][i, j], sweep.p, atol=1.0e-7, rtol=0)
    probs = {"graph": sweep.p}
    for tag in METHODS[1:]:
        v = (
            sdf_prob(obs, STEP)
            if tag == "sdf"
            else segment(nets[tag], obs, STEP, device, fp32=fp32)
        )
        probs[tag] = cal[tag][level(d, v)]
    var = probs["vol"] * (1.0 - probs["vol"])
    valid = var > 1.0e-12
    q1 = int(np.argmax(np.where(valid, var * sweep.weight, -1.0))) if valid.any() else -1
    q2 = int(sweep.best("pairs")[0])
    keys = {"vol": q1, "graph": q2}
    responses = {q: forecast(probs, q, sweep) for q in set(keys.values())}
    return sweep, probs, keys, responses


def score(cube, pred, predictions):
    sweep, probs, keys, responses = predictions
    i, j = sweep.q.T
    ids = pred["island_map"]
    marked = ids >= 0
    cc, _ = label(cube)
    mask = cc[::STEP][marked]
    assert mask.min() > 0
    body = np.zeros(len(pred["area"]), dtype=int)
    body[ids[marked]] = mask
    np.testing.assert_array_equal(body[ids[marked]], mask)
    true = body[i] == body[j]
    ret = []
    for rule, k in keys.items():
        yn = int(true[k]) if k >= 0 else -1
        touch = (
            np.zeros(len(i), bool)
            if k < 0
            else (i == i[k]) | (j == j[k]) | (i == j[k]) | (j == i[k])
        )
        for tag, v in probs.items():
            after = responses[k][tag][yn]
            initial = sweep.weight * (v - true) ** 2
            cost = sweep.weight * (after - true) ** 2
            inc = np.where(touch, cost, initial)
            row = dict(
                policy=rule,
                question=k,
                answer=yn,
                method=tag,
                probability=float(v[k]) if k >= 0 else -1.0,
                before=initial.sum(),
                incident=inc.sum(),
                full=cost.sum(),
                disjoint=int(np.any((np.abs(after - v) > 1.0e-12) & ~touch)),
                eligible=len(i),
                touched=int(touch.sum()),
            )
            ret.append(row)
    return ret


def evaluate(path, net, models, cal, o):
    rows, maximum = [], 0.0
    scan = int(path.name[:2])
    phase = "imbibition" if "Imbibition" in path.name else "drainage"
    for layer, v in intervals(path, {17} if o.smoke else None):
        z = OFFSET + 33 * layer
        for k in range(9):
            y, x = ORIGIN + (k // 3) * SIZE, ORIGIN + (k % 3) * SIZE
            crop = v[:, y : y + SIZE, x : x + SIZE]
            cube = crop == 2
            obs = cube[::STEP].copy()
            n = sum(label(t)[1] for t in obs)
            loc = dict(
                scan=scan,
                phase=phase,
                field=9 * layer + k,
                layer=layer,
                z=z,
                y=y,
                x=x,
                islands=n,
                outside=int(np.sum(crop == 0)),
            )
            if n < 2:
                rows.append(loc)
                continue
            d, pred, _ = net.field(obs, STEP)
            assert len(d["a"]) == n
            estimates = measure(d, pred, obs, models, cal, o.device, fp32=o.fp32)
            for item in set(estimates[2].values()):
                maximum = max(maximum, explicit_joint(estimates[0], item))
            for result in score(cube, pred, estimates):
                rows.append({**loc, **result})
        if o.smoke or (layer + 1) % 6 == 0:
            print(scan, phase, "layer", layer + 1, "of", LAYERS, "records", len(rows), flush=True)
    print(scan, "max joint probability difference", maximum)
    return pd.DataFrame(rows)


def run(o):
    if o.output.exists():
        raise FileExistsError(o.output)
    o.output.parent.mkdir(exist_ok=True, parents=True)
    paths = [o.directory / key for key in FILES if int(key[:2]) in o.scans]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing: " + ", ".join(missing))
    if o.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("No CUDA device. Set --device cpu.")
    torch.set_num_threads(o.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    models = {tag: load_unets(tag, o.device) for tag in ["vol", "clvol"]}
    net = OilSpan(ROOT / "weights", device=o.device, marked=False)
    maps = json.loads((ROOT / "benchmark/binary_calibration.json").read_text())
    cal = {k: np.array(v, dtype=float) for k, v in maps.items()}
    stored = ROOT / "observations/transfer.csv"
    for path in paths:
        tab = evaluate(path, net, models, cal, o)
        tab.to_csv(
            o.output, index=False, float_format="%.16g", header=not o.output.exists(), mode="a"
        )
    tab = pd.read_csv(o.output)
    if "policy" in tab:
        print(
            tab.groupby(["phase", "policy", "method"])[["before", "incident", "full", "disjoint"]]
            .mean()
            .round(7)
        )
    if not o.smoke and stored.is_file():
        ref = pd.read_csv(stored)
        compare(tab, ref[ref.scan.isin(o.scans)].reset_index(drop=True))


def compare(a, b):
    keys = ["scan", "field", "policy", "method"]
    for k in ("phase", "scan", "field", "outside", "islands", "x", "y", "z"):
        np.testing.assert_array_equal(a[k], b[k])
    x = a.query("islands>=2").set_index(keys)
    y = b.query("islands>=2").set_index(keys)
    assert x.index.is_unique and x.index.equals(y.index)
    changed = x.question != y.question
    print("Questions changed", int(changed.sum()) // 4)
    for tag in METHODS:
        ok = (~changed) & (x.index.get_level_values("method") == tag)
        cols = ["before", "incident", "full"]
        print(
            tag,
            "max. absolute difference on matched selections",
            (x.loc[ok, cols] - y.loc[ok, cols]).abs().max().max(),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    nums = [int(name[:2]) for name in FILES]
    cli.add_argument("--scans", type=int, nargs="+", default=nums, choices=nums)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    cli.add_argument("--threads", type=int, default=3)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument(
        "--fp32",
        action="store_true",
        help="Use float32 instead of CUDA autocast for the volume networks.",
    )
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    with threadpool_limits(args.threads), torch.inference_mode():
        run(args)
