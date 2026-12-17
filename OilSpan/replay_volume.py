"""Repeat the volumetric controls from the archived native labels.

The five original sections are copied before calling a predictor. Every fitted
network sees the same fields. Validation determines all thresholds and weights.
"""

from concurrent.futures import ThreadPoolExecutor
import argparse
import time
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from scipy.ndimage import label
from threadpoolctl import threadpool_limits
import torch
from verify_benchmark import read_volume, indexed_labels, DIGEST
from training_data import digest
from volume_models import Residual, MarkNet, predict, counts
import balance

BASE = Path(__file__).resolve().parent
DATA = BASE / "benchmark"
TYPES = ["unet", "maximin", "resunet"]


def load_networks(name, fold, weights, device, seeds=(23, 67, 109)):
    states = []
    for seed in seeds:
        path = weights / fold / f"{name}_{seed}.pt"
        net = Residual() if name == "resunet" else MarkNet()
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        states.append(net.eval().to(device, memory_format=torch.channels_last_3d))
    return states


def reference(cube):
    oil = cube >= 3
    cc, n = label(oil)
    parts = (cc[oil].astype(np.int64) - 1) * 5 + cube[oil].astype(np.int64) - 3
    h = np.bincount(parts, minlength=5 * n).reshape(n, 5).astype(float)
    return (h.T @ h) / h.sum() ** 2


def reconstruct(nets, measured, pitch, levels, device, pool, fp32=False):
    completed = []
    queue = []
    for img in measured:
        if len(queue) >= 2:
            completed.append(queue.pop(0).result())
        if device == "cuda" and img.shape[-1] >= 640:
            torch.cuda.empty_cache()
        prob, marks = predict(nets, img, pitch, device, fp32=fp32)
        queue.append(pool.submit(counts, img, pitch, prob, marks, levels))
    completed.extend(t.result() for t in queue)
    nums, census, forms = zip(*completed, strict=True)
    obs = np.sum(census, axis=0)
    mat = np.zeros((len(nums), len(levels), 5, 5))
    for k in range(len(levels)):
        extra = np.vstack([f[k][:, 5:] for f in forms])
        mult = balance.fit(extra, np.broadcast_to(obs, extra.shape))
        for j, row in enumerate(forms):
            x = row[k]
            y = x[:, :5] + balance.apply(x[:, 5:], mult)
            mat[j, k] = (y.T @ y) / y.sum() ** 2
    return nums, mat


def controls(units, model, fold, calibration=DATA):
    chosen = units.query("method==@model and fold==@fold and selected")
    if len(chosen) != 1:
        raise ValueError("Expected one threshold")
    t = int(chosen.level.iloc[0])
    if model != "resunet":
        return [t], None
    rec = pd.read_csv(calibration / "threshold_mixture.csv").set_index("fold").loc[fold]
    if int(rec.best) != t:
        raise ValueError("Threshold mismatch")
    levels = [u for u in (64, 96, 128, 160, 192) if u == t or rec["w" + str(u)] > 0]
    levels = [t] + [u for u in levels if u != t]
    alpha = np.array([rec["w" + str(u)] for u in levels])
    np.testing.assert_allclose(alpha.sum(), 1.0)
    return levels, alpha


@torch.inference_mode()
def run(opt, pool):
    torch.set_num_threads(2)
    if opt.fp32:
        if opt.sequence:
            raise ValueError("Use --fp32 for matrix comparisons without --sequence")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    settings = pd.read_csv(opt.calibration / "thresholds.csv")
    grid = pd.read_csv(DATA / "locations.csv")
    if opt.sequence:
        if (
            opt.first_group
            or opt.regions
            or opt.models != ["resunet"]
            or opt.weights != BASE.parent / "ComparisonWeights"
            or opt.calibration != DATA
            or opt.seeds != [23, 67, 109]
        ):
            raise ValueError(
                "Use --sequence with --models resunet and default weights, seeds and grid."
            )
        grid = grid[grid.part.isin(["te8", "foPe"])]
    elif opt.first_group:
        grid = grid.query("region=='centre' and stack=='WI' and depth==625")
        assert len(grid) == 16
    elif opt.regions:
        grid = grid[grid.region.isin(opt.regions)]
    if opt.output.exists():
        raise FileExistsError(opt.output)
    if digest(opt.archive) != DIGEST:
        raise ValueError("Use OilSpan_labels_v1.0.0.zip")
    opt.output.parent.mkdir(exist_ok=True, parents=True)
    began = time.perf_counter()

    def report(rows):
        pd.DataFrame(rows).to_csv(opt.output, mode="a", header=not opt.output.exists(), index=False)

    with zipfile.ZipFile(opt.archive) as z:
        labels = indexed_labels(z)
        for stack, fields in grid.groupby("stack", sort=False):
            native, start = read_volume(z, labels[stack])

            def crop(r):
                t = r.section0 - start
                v = native[
                    t : t + 4 * r.pitch + 1, r.row0 : r.row0 + r.width, r.col0 : r.col0 + r.width
                ]
                if v.shape != (4 * r.pitch + 1, r.width, r.width):
                    raise ValueError("Crop")
                return v

            for name in opt.models:
                previous = None
                for region, part in fields.groupby("region", sort=False):
                    rock = part.rock.unique().item()
                    fold = {"P": "HP", "B1": "HB", "K": "HK"}[rock] if region == "held" else "P"
                    if previous != fold:
                        networks = load_networks(name, fold, opt.weights, opt.device, opt.seeds)
                        previous = fold
                    levels, mix = controls(settings, name, fold, opt.calibration)
                    rows = []
                    for _, samples in part.groupby("section0", sort=False):
                        pitch = int(samples.pitch.unique().item())
                        meta = list(samples.itertuples())
                        inp = [crop(r)[::pitch].copy() for r in meta]
                        ns, A = reconstruct(
                            networks, inp, pitch, levels, opt.device, pool, fp32=opt.fp32
                        )
                        for r, n, a in zip(meta, ns, A, strict=True):
                            if n != r.islands:
                                raise ValueError("Island mismatch")
                            ref = reference(crop(r))
                            if a.min() < 0 or not np.all(a.sum(axis=(1, 2)) <= 1.000001):
                                raise ValueError("Out-of-range probability")
                            field = float(abs(a[0] - ref).sum())
                            mixture = (
                                float(abs(np.einsum("k,kij->ij", mix, a) - ref).sum())
                                if mix is not None
                                else None
                            )
                            rows.append(
                                dict(
                                    part=r.part,
                                    field=r.field,
                                    region=region,
                                    rock=rock,
                                    stack=stack,
                                    fold=fold,
                                    method=name,
                                    threshold=levels[0],
                                    error=field,
                                    mixture=mixture,
                                    saved=getattr(r, name),
                                    deviation=field - getattr(r, name),
                                )
                            )
                            if opt.sequence:
                                matrix = np.einsum("k,kij->ij", mix, a)
                                rows[-1].update(
                                    {
                                        f"u{i}{j}": matrix[i, j]
                                        for i, j in zip(*np.triu_indices(5), strict=True)
                                    }
                                )
                    report(rows)
                    print(
                        name,
                        region,
                        stack,
                        len(rows),
                        round(time.perf_counter() - began, 1),
                        "s",
                        flush=True,
                    )
                del networks
            native = None
    a = pd.read_csv(opt.output)
    if len(a) != len(grid) * len(opt.models) or a.duplicated(["method", "part", "field"]).any():
        raise ValueError("Incomplete replay")
    if opt.sequence:
        cols = [f"u{i}{j}" for i, j in zip(*np.triu_indices(5), strict=True)]
        idx = ["part", "field"]
        ref = pd.read_csv(BASE / "observations/sequence_mixture.csv").set_index(idx).sort_index()
        got = a.set_index(idx).sort_index()
        assert len(ref) == 576 and ref.index.equals(got.index)
        delta = abs(got[cols] - ref[cols]).to_numpy().max()
        print("Maximum absolute difference across 576 mixture matrices", delta)
        np.testing.assert_allclose(got[cols], ref[cols], atol=2e-6, rtol=0)
    print("Equal specimen means in replayed grids")
    print(
        a.groupby(["region", "method", "rock"])[["error", "saved", "mixture"]]
        .mean()
        .groupby(level=[0, 1])
        .mean()
    )
    print("Max absolute difference from the original fits", a.deviation.abs().max())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--weights", type=Path, default=BASE.parent / "ComparisonWeights")
    p.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    p.add_argument("--regions", nargs="+", choices=["centre", "rim", "corners", "held"])
    p.add_argument("--first-group", action="store_true")
    p.add_argument(
        "--fp32",
        action="store_true",
        help="Disable mixed precision and TensorFloat-32 for inference.",
    )
    p.add_argument(
        "--sequence",
        action="store_true",
        help="With --models resunet, check all 576 mixture matrices in P and HP.",
    )
    p.add_argument("--models", nargs="+", choices=TYPES, default=TYPES)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs=3, default=[23, 67, 109])
    p.add_argument(
        "--calibration",
        type=Path,
        default=DATA,
        help="Directory containing validation thresholds and mixture weights.",
    )
    with threadpool_limits(2), ThreadPoolExecutor(2) as pool:
        run(p.parse_args(), pool)
