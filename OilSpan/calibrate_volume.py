"""Select the voxel occupancy threshold and residual threshold mixture on validation fields."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits

from training_data import read_table, group_arrays, volume, SOURCES
from replay_volume import load_networks, reference, reconstruct, BASE, TYPES

LEVELS = [64, 96, 128, 160, 192]


def solve(specimens):
    # For each ordered cell error e, an epigraph variable bounds both e and -e.
    X = np.concatenate([v for v, _ in specimens])
    Y = np.concatenate([y for _, y in specimens])
    w = np.concatenate([np.full(len(y), 1.0 / (len(y) * len(specimens))) for _, y in specimens])
    d = X.shape[1]
    T = sparse.csr_matrix(X.transpose(0, 2, 3, 1).reshape(-1, d))
    rhs = Y.ravel()
    eye = sparse.eye(len(rhs), format="csr")
    a = sparse.bmat([[T, -eye], [-T, -eye]], format="csr")
    b = np.r_[rhs, -rhs]
    obj = np.r_[np.zeros(d), np.repeat(w, 25)]
    fit = linprog(
        obj,
        A_ub=a,
        b_ub=b,
        A_eq=np.r_[np.ones(d), np.zeros(len(rhs))][None],
        b_eq=[1.0],
        method="highs",
        options={"dual_feasibility_tolerance": 1.0e-9, "primal_feasibility_tolerance": 1.0e-9},
    )
    assert fit.success, fit.message
    weights = np.maximum(fit.x[:d], 0.0)
    weights /= weights.sum()
    estimated = np.einsum("nljk,l->njk", X, weights)
    err = np.sum(np.abs(estimated - Y).sum((1, 2)) * w)
    direct = np.sum(np.abs(X - Y[:, None]).sum((2, 3)) * w[:, None], axis=0)
    np.testing.assert_allclose(err, fit.fun, atol=3e-8)
    assert err <= np.min(direct) + 1.0e-8
    return weights, err, direct


def fields(part, rows, bank, networks, device, pool):
    groups = defaultdict(list)
    for r in rows:
        if r.part != part or r.islands < 2:
            raise ValueError("Unexpected validation field")
        groups[(r.stack, r.section0, r.pitch)].append(r)
    preds = np.empty((len(rows), len(LEVELS), 5, 5))
    truth = np.empty((len(rows), 5, 5))
    for (_, _, pitch), group in groups.items():
        inputs = [volume(r, bank)[::pitch].copy() for r in group]
        n, u = reconstruct(networks, inputs, pitch, LEVELS, device, pool)
        for r, k, v in zip(group, n, u, strict=True):
            if k != r.islands:
                raise ValueError("Validation island count changed")
            preds[r.field] = v
            truth[r.field] = reference(volume(r, bank))
    return preds, truth


@torch.inference_mode()
def main(opt, pool):
    torch.set_num_threads(2)
    table = read_table()
    files = [opt.output / "thresholds.csv"]
    if "resunet" in opt.models:
        files.append(opt.output / "threshold_mixture.csv")
    if any(f.exists() for f in files):
        raise FileExistsError("Choose a fresh directory for calibration")
    opt.output.mkdir(parents=True, exist_ok=True)
    parts = {fold: SOURCES[fold][1].split(",") for fold in opt.folds}
    keep = {r.stack for keys in parts.values() for k in keys for r in table[k]}
    cache = opt.work / "sections"
    group_arrays(opt.archive, keep, cache)
    bank = {
        k: (
            np.load(cache / f"{k}.npy", mmap_mode="r", allow_pickle=False),
            json.loads((cache / f"{k}.json").read_text())["start"],
        )
        for k in keep
    }
    settings, blends = [], []
    for name in opt.models:
        for fold, valid in parts.items():
            nets = load_networks(name, fold, opt.weights, opt.device, opt.seeds)
            data = [fields(p, table[p], bank, nets, opt.device, pool) for p in valid]
            if name == "resunet":
                weights, loss, errors = solve(data)
            else:
                errors = np.mean([np.abs(X - Y[:, None]).sum((2, 3)).mean(0) for X, Y in data], 0)
            best = LEVELS[int(np.argmin(errors))]
            for level, err in zip(LEVELS, errors, strict=True):
                settings.append(
                    dict(
                        fold=fold,
                        method=name,
                        level=level,
                        valid=err,
                        validation=",".join(valid),
                        selected=level == best,
                    )
                )
            if name == "resunet":
                blends.append(
                    dict(
                        fold=fold,
                        one=min(errors),
                        best=best,
                        error=loss,
                        **{f"w{k}": a for k, a in zip(LEVELS, weights, strict=True)},
                    )
                )
            print(
                name,
                fold,
                "validation groups",
                valid,
                "threshold",
                best,
                "loss",
                round(min(errors), 7),
                "blend " + str(round(loss, 7)) if name == "resunet" else "",
                flush=True,
            )
            del nets
    pd.DataFrame(settings).to_csv(files[0], index=False)
    if blends:
        pd.DataFrame(blends).to_csv(files[1], index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--work", type=Path, default=Path("work"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--models", choices=TYPES, nargs="+", default=["resunet"])
    p.add_argument("--folds", choices=list(SOURCES), nargs="+", default=list(SOURCES))
    p.add_argument("--weights", type=Path, default=BASE.parent / "ComparisonWeights")
    p.add_argument(
        "--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    p.add_argument("--seeds", nargs=3, type=int, default=[23, 67, 109])
    with threadpool_limits(2), ThreadPoolExecutor(2) as pool:
        main(p.parse_args(), pool)
