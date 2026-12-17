"""Recreate predictions from the label archive and check the sixteen equal-depth contrasts.

Examples from the top of the OilSpan directory:
  python verify_benchmark.py --ledger-only
  python verify_benchmark.py /data/OilSpan_labels_v1.0.0.zip --output replay.csv

Field errors stored for four comparators are used only in summarize(). The model
does not receive section numbers, field identifiers, or any of the scores.
"""

import argparse
import hashlib
from io import BytesIO
import zipfile
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.ndimage import label
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
DIGEST = "91321a886edd71acb578ae93bc5e1c730683b61753951699e7ca56d737eaaecc"
METRICS = ["B", "field_error", "band_error", "stack_error"]


def indexed_labels(archive):
    """Index the native two-dimensional form maps in the OilSpan release."""
    ranges = {
        "Oil": (0, 845), "WI": (0, 845), "NPI-006": (0, 845), "NPI-012": (0, 845),
        "bentheimer_core1": (50, 950), "wf1_base": (100, 1000),
        "wf1_middle": (0, 1000), "wf1_top": (0, 950),
    }
    data = {stack: {} for stack in ranges}
    for entry in json.loads(archive.read("index.json")):
        group, section = entry["stack"], entry["section"]
        if group not in data or section in data[group]:
            raise ValueError(f"Unexpected section {group} {section}")
        if entry["path"] != f"slices/{group}/{section:04d}.png":
            raise ValueError("Unexpected section path")
        data[group][section] = entry
    for group, bounds in ranges.items():
        if set(data[group]) != set(range(*bounds)):
            raise ValueError("Missing or out-of-range sections in " + group)
    return data


def read_volume(archive, files):
    from PIL import Image

    lo, hi = min(files), max(files)
    allowed = np.zeros(256, dtype=bool)
    allowed[[0, 3, 4, 5, 6, 7]] = True
    for k in range(lo, hi + 1):
        entry = files[k]
        raw = archive.read(entry["path"])
        if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError("Changed label file: " + entry["path"])
        with Image.open(BytesIO(raw)) as im:
            if im.mode != "L" or im.size != (entry["width"], entry["height"]):
                raise ValueError("Invalid label image: " + entry["path"])
            plane = np.asarray(im)
        if k == lo:
            volume = np.empty((hi - lo + 1, *plane.shape), dtype=np.uint8)
        if plane.shape != volume.shape[1:] or not np.all(allowed[plane]):
            raise ValueError("Expected OilSpan form codes")
        volume[k - lo] = plane
    return volume, lo


def reference_targets(cube, record, step):
    """Full-volume form matrix and body identifiers of the measured islands."""
    cc, n = label(cube >= 3)
    oil = cc > 0
    ix = cc[oil].astype(np.int64) * 5 + cube[oil].astype(np.int64) - 3
    counts = np.bincount(ix, minlength=(n + 1) * 5).reshape(n + 1, 5)[1:]
    shares = counts / counts.sum()
    U = shares.T @ shares
    indices = record["island_map"]
    mask = indices >= 0
    if not np.array_equal(mask, oil[::step]):
        raise AssertionError("Oil masks disagree")
    ids = np.empty(len(record["area"]), dtype=int)
    ids[indices[mask]] = cc[::step][mask]
    if not (ids > 0).all() or not np.array_equal(cc[::step][mask], ids[indices[mask]]):
        raise AssertionError("Inconsistent island maps")
    return U, ids


def truth(cube, record, step):
    """Score the measured pairs after prediction."""
    U, ids = reference_targets(cube, record, step)
    i, j = np.triu_indices(len(ids), 1)
    pred = record["pair"]
    w = record["weights"]
    if not (
        np.allclose(pred, pred.T)
        and np.all(np.diag(pred) == 1)
        and pred.min() >= 0.0
        and pred.max() <= 1.000001
    ):
        raise AssertionError("Invalid matrix of pair probabilities")
    b = np.average((pred[i, j] - (ids[i] == ids[j])) ** 2, weights=w[i] * w[j])
    return U, b


def replay(files, table, engine):
    import balance
    from torch import inference_mode

    cube, offset = files

    def view(row):
        z = row.section0 - offset
        if z != row.depth:
            raise ValueError("Section offset")
        H = row.width
        vol = cube[z : z + 4 * row.pitch + 1, row.row0 : row.row0 + H, row.col0 : row.col0 + H]
        if vol.shape != (4 * row.pitch + 1, H, H):
            raise ValueError("Incorrect crop")
        return vol

    result = {}
    for region, cells in table.groupby("region"):
        if not cells.index.is_unique:
            raise ValueError("Non-unique fields")
        fields = {}
        # The only array passed into the predictor is a copy of the five measured planes.
        with inference_mode():
            for row in cells.itertuples():
                obs = view(row)[:: row.pitch].copy()
                _, record, (inside, seen) = engine.field(obs, row.pitch)
                fields[row.Index] = (record, inside, seen)

        def ratio(ix):
            return balance.fit(*(np.vstack([fields[j][k] for j in ix]) for k in (1, 2)))

        scan = ratio(cells.index)
        bands = {k: ratio(t.index) for k, t in cells.groupby("section0")}
        for row in cells.itertuples():
            rec, inside, seen = fields[row.Index]
            if len(rec["area"]) != row.islands:
                raise AssertionError((row.part, row.field, row.islands))
            U, b = truth(view(row), rec, row.pitch)
            errors = [b]
            for weights in [None, bands[row.section0], scan]:
                amounts = seen + (balance.apply(inside, weights) if weights is not None else inside)
                M = amounts / amounts.sum()
                est = M.T @ rec["pair"] @ M
                if not np.isfinite(est).all() or est.min() < 0 or est.sum() > 1.000001:
                    raise AssertionError("Invalid joint probability")
                errors.append(abs(est - U).sum())
            result[row.Index] = errors
        fields.clear()
    return pd.DataFrame.from_dict(result, orient="index", columns=METRICS)


def reproduce(path, scores, device, refitted=None, seeds=(23, 67, 109)):
    import torch
    from predict_oil import OilSpan

    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST:
            raise ValueError("Expected OilSpan_labels_v1.0.0.zip, SHA-256 " + DIGEST)
    torch.set_num_threads(1)
    weights = Path(refitted) if refitted else HERE / "weights"
    engines = {
        k: OilSpan(weights / k, device=device, marked=True, seeds=seeds)
        for k in [("P" if refitted else ""), "HP", "HB", "HK"]
    }
    rows = []
    with zipfile.ZipFile(path) as z:
        mapping = indexed_labels(z)
        for group, tab in scores.groupby("stack"):
            v = read_volume(z, mapping[group])
            answers = []
            for region, sub in tab.groupby("region"):
                key = (
                    ("P" if refitted else "")
                    if region != "held"
                    else {"P": "HP", "K": "HK", "B1": "HB"}[sub.rock.iloc[0]]
                )
                answers.append(replay(v, sub, engines[key]))
            ans = pd.concat(answers).reindex(tab.index)
            delta = (ans - tab[METRICS]).abs().max().max()
            print(f"{group}  n={len(ans)}  max deviation {delta:.3g}", flush=True)
            rows.append(ans)
    pred = pd.concat(rows).reindex(scores.index)
    if len(pred) != len(scores) or pred.isna().any().any():
        raise AssertionError("Missing scores")
    if refitted is None:
        np.testing.assert_allclose(pred, scores[METRICS], atol=2.0e-6, rtol=0)
    out = scores.copy()
    out[METRICS] = pred
    return out


def exact_p(c):
    """Enumerate both tails by symmetry and meet in the middle."""

    def values(a):
        t = np.zeros(1)
        for x in a:
            t = np.r_[t + x, t - x]
        return t

    mid = len(c) // 2
    a, b = values(c[:mid]), np.sort(values(c[mid:]))
    tol = 32 * np.finfo(float).eps * max(1.0, np.sum(np.abs(c)))
    total = abs(np.sum(c))
    if total <= tol:
        return 1.0
    return 2 * np.sum(len(b) - np.searchsorted(b, total - a - tol)) / (len(a) * len(b))


def summarize(scores, check=True):
    rows = []
    for region, group in scores.groupby("region"):
        rng = np.random.default_rng(66000)
        contrasts = []
        draws = []
        means = []
        for rock in ["P", "B1", "K"]:
            sub = group.loc[group.rock == rock]
            errors = sub[["band_error", "trees", "unet", "maximin", "resunet"]].to_numpy()
            means.append(errors.mean(0))
            t = ((sub.depth - sub.depth.min()) // (4 * sub.pitch + 1)).to_numpy()
            k = max(1, (int(max(t)) + 1) // 2)
            depth = np.minimum(t // 2, k - 1)
            n = np.bincount(depth, minlength=k)
            values = np.zeros((k, 4))
            np.add.at(values, depth, errors[:, 1:] - errors[:, :1])
            contrasts.append(values / len(errors) / 3.0)
            freq = rng.multinomial(k, np.full(k, 1.0 / k), 30000)
            draws.append((freq @ values) / (freq @ n)[:, None])
            # Advance the same generator used for the separate crossed-site sensitivity.
            sites = len(sub[["row0", "col0"]].drop_duplicates())
            rng.multinomial(sites, np.full(sites, 1.0 / sites), 30000)
        estimates = np.mean(means, axis=0)
        diff = np.concatenate(contrasts)
        lo, hi = np.quantile(np.mean(draws, axis=0), [0.025, 0.975], axis=0)
        for j, model in enumerate(["trees", "unet", "maximin", "resunet"]):
            gain = estimates[j + 1] - estimates[0]
            rows.append(
                dict(
                    region=region,
                    model=model,
                    blocks=len(diff),
                    ours=estimates[0],
                    other=estimates[j + 1],
                    effect=gain,
                    fraction=gain / estimates[j + 1],
                    low=lo[j],
                    high=hi[j],
                    p=exact_p(diff[:, j]),
                )
            )
    out = pd.DataFrame(rows).sort_values("p")
    out["holm"] = np.minimum(
        1, np.maximum.accumulate(out.p.to_numpy() * np.arange(len(out), 0, -1))
    )
    out = out.set_index(["region", "model"]).sort_index()
    print(out.round(7).to_string())
    if not check:
        return out
    ref = (
        pd.read_csv(HERE / "benchmark" / "comparisons.csv")
        .set_index(["region", "model"])
        .sort_index()
    )
    pd.testing.assert_index_equal(out.index, ref.index)
    np.testing.assert_allclose(out, ref[out.columns], atol=2.0e-6, rtol=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path, nargs="?")
    ap.add_argument(
        "--ledger-only", action="store_true", help="Recompute statistics from saved scores only"
    )
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument(
        "--refitted",
        type=Path,
        help="Directory with newly fitted P, HP, HB, HK. Score without requiring equality to supplied weights.",
    )
    ap.add_argument("--output", type=Path)
    ap.add_argument("--seeds", type=int, nargs=3, default=[23, 67, 109])
    o = ap.parse_args()
    if o.ledger_only == (o.archive is not None):
        ap.error("Give the label archive or --ledger-only")
    if o.refitted and not o.archive:
        ap.error("Refitted models require a label archive")
    scores = pd.read_csv(HERE / "benchmark" / "locations.csv")
    if len(scores) != 3370 or scores.duplicated(["part", "field"]).any():
        raise ValueError("Unexpected grid")
    if o.archive:
        scores = reproduce(o.archive, scores, o.device, o.refitted, o.seeds)
    if o.output:
        if o.output.exists():
            raise FileExistsError(o.output)
        scores.to_csv(o.output, index=False)
    print(scores.groupby(["region", "rock"])[METRICS].mean().groupby("region").mean().to_string())
    summarize(scores, check=o.refitted is None)
    kind = (
        "Stored scores"
        if o.ledger_only
        else ("Refitted predictions" if o.refitted else "Verified checkpoint predictions")
    )
    print(
        kind,
        len(scores),
        "rows (2862 locations plus 508 specimen omissions), 16 equal-depth comparisons",
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
