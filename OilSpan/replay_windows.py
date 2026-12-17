"""Change the measured extent or depth while retaining the published networks."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import zipfile
import numpy as np
import pandas as pd
from scipy.ndimage import label
from threadpoolctl import threadpool_limits
import torch

from predict_oil import OilSpan
from verify_benchmark import read_volume, indexed_labels, truth, DIGEST
from training_data import digest

BASE = Path(__file__).resolve().parent
FOLDS = dict(P="HP", B1="HB", K="HK")
KEY = ["test", "rock", "group", "z", "y", "x", "d", "s", "w", "n"]


def span(cube):
    def square(labels):
        counts = np.bincount(labels.reshape(-1))[1:]
        return int(counts @ counts)

    groups = label(cube >= 3)[0]
    w = cube.shape[-1] // 2
    local = same = 0
    for y in [0, w]:
        for x in [0, w]:
            section = groups[:, y : y + w, x : x + w]
            same += square(section)
            local += square(label(section > 0)[0])
    return dict(all_pairs=square(groups), same_square=same, local_pairs=local)


@torch.inference_mode()
def run(opt, pool):
    if opt.output.exists():
        raise FileExistsError(opt.output)
    if digest(opt.archive) != DIGEST:
        raise ValueError("Use OilSpan_labels_v1.0.0.zip")
    torch.set_num_threads(opt.threads)
    settings = pd.read_csv(BASE / "benchmark/thresholds.csv")
    grid = pd.read_csv(BASE / "benchmark/grids.csv").set_index("stack")
    tests = pd.read_csv(BASE / "observations/windows.csv")
    tests = tests[tests.test.isin(opt.regions)].copy()
    tests["stack"] = tests.group.str.removeprefix("side_")
    if opt.model != "graph":
        from replay_volume import reconstruct, load_networks, controls, reference
    opt.output.parent.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(opt.archive) as arc:
        catalog = indexed_labels(arc)
        for stack, measures in tests.groupby("stack", sort=False):
            native, start = read_volume(arc, catalog[stack])
            g = grid.loc[stack]
            for kind, samples in measures.groupby("test", sort=False):
                fold = "P" if kind == "wide" else FOLDS[samples.rock.unique().item()]
                if opt.model != "volume":
                    model = OilSpan(
                        BASE / "weights" / ("" if fold == "P" else fold),
                        device=opt.device,
                        marked=True,
                    )
                if opt.model != "graph":
                    nets = load_networks(
                        "resunet", fold, BASE.parent / "ComparisonWeights", opt.device
                    )
                    levels, alpha = controls(settings, "resunet", fold)

                def take(r):
                    t = int(g.z0) - start + r.z
                    y = r.y + (0 if kind == "rim" else int(g.y0))
                    x = r.x + (0 if kind == "rim" else int(g.x0))
                    cube = native[t : t + r.d + 1, y : y + r.w, x : x + r.w]
                    if cube.shape != (4 * r.s + 1, r.w, r.w):
                        raise ValueError("Grid mismatch")
                    return cube

                eval_rows = []
                for _, v in samples.groupby("z", sort=False):
                    records = list(v.itertuples(index=False))
                    step = int(v.s.unique().item())
                    measured = [take(r)[::step].copy() for r in records]
                    if opt.model != "volume":
                        pred = model.predict(measured, step, "scan")
                    if opt.model != "graph":
                        n, M = reconstruct(nets, measured, step, levels, opt.device, pool)
                    for j, r in enumerate(records):
                        cube = take(r)
                        row = {k: getattr(r, k) for k in KEY}
                        if opt.model != "volume":
                            assert len(pred[j]["area"]) == r.n
                            target, row["B"] = truth(cube, pred[j], step)
                            est = pred[j]["connected_forms"]
                            row["C"] = abs(est - target).sum()
                            row["C_total"] = abs(est.sum() - target.sum())
                        else:
                            target = reference(cube)
                        row["actual"] = target.sum()
                        if kind == "wide":
                            row.update(span(cube))
                            for key in ("all_pairs", "same_square", "local_pairs"):
                                assert row[key] == getattr(r, key)
                        if opt.model != "graph":
                            assert r.n == n[j]
                            for k, a in [
                                ("resenc", M[j, 0]),
                                ("mixture", np.einsum("k,kij->ij", alpha, M[j])),
                            ]:
                                row[k] = abs(a - target).sum()
                                row[k + "_total"] = abs(a.sum() - target.sum())
                        eval_rows.append(row)
                    if opt.smoke:
                        break
                df = pd.DataFrame(eval_rows)
                if not opt.output.exists():
                    for k in ("all_pairs", "same_square", "local_pairs"):
                        if k not in df:
                            df[k] = np.nan
                hdr = not opt.output.exists()
                if hdr:
                    columns = list(df.columns)
                df.reindex(columns=columns).to_csv(opt.output, index=False, mode="a", header=hdr)
                print(stack, kind, fold, len(df), flush=True)
            native = None
    out = pd.read_csv(opt.output).set_index(KEY)
    assert not out.index.has_duplicates
    if not opt.smoke:
        assert len(out) == len(tests)
    ref = tests.set_index(KEY).loc[out.index, out.columns]
    err = (out - ref).abs()
    print(err.max().to_string())
    np.testing.assert_allclose(out.to_numpy(), ref.to_numpy(), atol=2.0e-6, rtol=0, equal_nan=True)
    print(len(out), "field estimates reproduced.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("--model", choices=["graph", "volume", "both"], default="both")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument(
        "--regions", nargs="+", choices=["rim", "end", "wide"], default=["rim", "end", "wide"]
    )
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    o = p.parse_args()
    with threadpool_limits(o.threads), ThreadPoolExecutor(o.threads) as pool:
        run(o, pool)
