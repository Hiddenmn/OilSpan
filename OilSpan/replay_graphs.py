"""Score the independent GATv2 and GPS controls using only observed sections."""

from pathlib import Path
import argparse
import json
import zipfile
import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi
from threadpoolctl import threadpool_limits

from graph import extract
import graph_controls as gc
from training_data import counts, digest, SOURCES
from verify_benchmark import indexed_labels, read_volume, DIGEST

ROOT = Path(__file__).resolve().parent
ID = ["part", "field"]


def ensemble(args, kind, fold, mode):
    models = {}
    norm = None
    for seed in args.seeds:
        stem = f"{kind}_{mode}_{fold}_{seed}"
        meta = json.loads((args.weights / (stem + ".json")).read_text())
        assert meta["seed"] == seed and meta["kind"] == kind
        assert [",".join(meta[k]) for k in ["source", "valid"]] == list(SOURCES[fold])
        if norm is None:
            norm = meta["normalisation"]
        assert meta["normalisation"] == norm
        for index, tag in enumerate(["B"] if mode == "binary" else ["B", "U"]):
            values = [v["valid"][index] for v in meta["history"]]
            assert np.argmin(values) + 1 == meta["best"][tag]
            net = gc.Direct(kind, lateral=mode == "lateral")
            state = torch.load(
                args.weights / (stem + "_" + tag + ".pt"), map_location="cpu", weights_only=True
            )
            net.load_state_dict(state)
            assert sum(t.numel() for t in net.parameters()) == meta["params"]
            models[seed, tag] = net.eval().to(args.device)
    return models, norm


def observed(v, start, r):
    step = r.pitch
    z = r.section0 - start
    cube = v[z : z + 4 * step + 1, r.row0 : r.row0 + r.width, r.col0 : r.col0 + r.width]
    assert cube.shape == (4 * step + 1, r.width, r.width)
    d = extract(cube[::step].copy(), step)
    assert len(d["a"]) == r.islands
    d["key"] = (r.stack, r.section0)
    # Response arrays enter scoring after the forward passes. They cannot affect the graph.
    labels, n = ndi.label(cube >= 3)
    c = counts(cube, labels, n)
    z = d["pos"][:, 0].astype(int)
    d["truth"] = labels[::step].reshape(d["nz"], -1)[z, d["rep"]]
    d["marked"] = c.T @ c / c.sum() ** 2
    return d


def results(rows, nets, marked, args):
    preds = []
    for group in gc.batches(rows, 6, None):
        batch = gc.pack(group, args.device)
        # Keep both supervisory arrays out of the model inputs.
        y = batch.pop("y")
        t = batch.pop("t")
        batch["size"] = len(group)
        logit = [nets[k, "B"](batch, False)[0] for k in args.seeds]
        score = (torch.stack([p.sigmoid() for p in logit]).mean(0) - t).square()
        b = gc.scatter(batch["a"] * score, batch["batch"], dim=0, dim_size=len(group), reduce="sum")
        if marked:
            matrices = [nets[k, "U"](batch, True)[1] for k in args.seeds]
            u = torch.stack(matrices).mean(0)
            err = abs(u - y).sum((1, 2))
            b = torch.stack((b, err), dim=1)
        else:
            b = b[:, None]
        preds.append(b.cpu().numpy())
    return np.vstack(preds)


def compare(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    if digest(args.archive) != DIGEST:
        raise ValueError("Check the label archive and version")
    table = pd.read_csv(ROOT / "benchmark/locations.csv")
    for f in ["benchmark/extra_controls", "observations/individual"]:
        table = table.merge(pd.read_csv(ROOT / (f + ".csv")), on=ID, validate="1:1")
    assert len(table) == 3370
    if args.first_group:
        table = table.query("region=='centre' and stack=='WI' and depth==625")
    totals = []
    cache = {}
    with zipfile.ZipFile(args.archive) as zf:
        mapping = indexed_labels(zf)
        for stack, df in table.groupby("stack", sort=False):
            volume, start = read_volume(zf, mapping[stack])
            for region, sub in df.groupby("region", sort=False):
                fold = (
                    {"P": "HP", "K": "HK", "B1": "HB"}[sub.rock.unique().item()]
                    if region == "held"
                    else "P"
                )
                ds = [observed(volume, start, r) for r in sub.itertuples()]
                for mode in args.modes:
                    marked = mode != "binary"
                    base = gc.encode(ds, marked, mode == "lateral")
                    for kind in args.models:
                        key = kind, fold, mode
                        if key not in cache:
                            cache[key] = ensemble(args, *key)
                        nets, norm = cache[key]
                        rows = gc.apply([r.copy() for r in base], norm)
                        values = results(rows, nets, marked, args)
                        refs = {
                            "binary": [f"B_{kind}2"],
                            "forms": [f"B_{kind}5", f"U_{kind}5"],
                            "lateral": [f"alt_brier_{kind}", kind],
                        }[mode]
                        for i, tag in enumerate(refs):
                            data = sub[ID + ["region", "rock"]].copy()
                            data["outcome"] = tag
                            data["score"] = values[:, i]
                            data["original"] = sub[tag]
                            totals.append(data)
                print(stack, region, len(ds), flush=True)
                del ds, base
            del volume
    result = pd.concat(totals, ignore_index=True)
    assert np.isfinite(result[["score", "original"]].to_numpy()).all()
    assert not result.duplicated(ID + ["outcome"]).any()
    result["difference"] = result.score - result.original
    args.output.parent.mkdir(exist_ok=True, parents=True)
    result.to_csv(args.output, index=False)
    print("Outcomes", len(result))
    print(result.groupby("outcome").difference.agg(["mean", "min", "max"]).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--weights", type=Path, default=ROOT.parent / "ComparisonWeights/graphs")
    p.add_argument("--output", type=Path, default=Path("graph_scores.csv"))
    p.add_argument("--seeds", type=int, nargs=3, default=gc.SEEDS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--models", choices=gc.GEN, nargs="+", default=gc.GEN)
    modes = ["binary", "forms", "lateral"]
    p.add_argument("--modes", choices=modes, nargs="+", default=modes)
    p.add_argument("--first-group", action="store_true")
    torch.set_num_threads(2)
    with threadpool_limits(1), torch.inference_mode():
        compare(p.parse_args())
