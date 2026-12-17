"""Select OilSpan questions afresh. Compare the update for each saved question too.

The graph sees only the observed planes. Every possible answer to the selected
queries is propagated before the full field is used for scoring. The independent
binary U-Net supplied a question index in the central and outer experiments.
This script uses that index, without recreating the binary network.
"""

from pathlib import Path
import argparse
import hashlib
import zipfile
import numpy as np
import pandas as pd
from scipy.ndimage import label
from threadpoolctl import threadpool_limits
import torch
from forest_sweep import Sweep
from predict_oil import OilSpan
from verify_benchmark import DIGEST, HERE, indexed_labels, read_volume, truth


def choose(f):
    indices = {k: f.best(k)[0] for k in ("pairs", "forms", "sum")}
    for name, priority in [
        ("uncertainty", f.D),
        ("weighted", f.weight * f.D),
        ("variance", f.probs.var(axis=0)),
    ]:
        indices[name] = int(np.argmax(np.where(f.valid, priority, -1))) if f.valid.any() else -1
    return indices


def value(f, index, name):
    if index < 0:
        return 0.0
    if name == "pairs":
        return f.pair_gain(index)
    if name == "uncertainty":
        return f.D[index]
    if name == "weighted":
        return f.D[index] * f.weight[index]
    if name == "variance":
        return f.probs[:, index].var()
    return f.gains[name][index]


def check(pred, available, questions, matrix=False):
    """available is a callable. It is first called after the questions are chosen."""
    data = dict(
        a=pred["area"], pos=pred["centres"], ij=pred["candidate"], nz=pred["island_map"].shape[0]
    )
    m = pred["island_form_shares"]
    f = Sweep(data, pred["load"], m)
    if matrix:
        questions = questions[questions.policy == "forms"]
        fresh = {"forms": f.best("forms")[0]}
    else:
        fresh = choose(f)
    i, j = f.q.T
    np.testing.assert_allclose(f.p, pred["pair"][i, j], atol=1.0e-7, rtol=0)
    frozen = questions.set_index("policy")["query"].to_dict()
    assert set(fresh) <= set(frozen)
    if "unet" in frozen:
        fresh["unet"] = frozen["unet"]
    candidates = set(fresh.values()) | set(frozen.values())
    updates = {}
    for q in candidates:
        if q < 0:
            continue
        updates[q] = np.clip(f.p + (np.arange(2)[:, None] - f.p[q]) * f.slope(q), 0.0, 1.0)
        updates[q][:, q] = np.arange(2)

    cube = available()
    target, prior = truth(cube, pred, pred["pitch"])
    cc, _ = label(cube >= 3)
    ids = pred["island_map"]
    sample = ids >= 0
    body = np.zeros(len(m), dtype=int)
    body[ids[sample]] = cc[:: pred["pitch"]][sample]
    y = (body[i] == body[j]).astype(float)
    np.testing.assert_allclose(f.weight @ (f.p - y) ** 2, prior, atol=1.0e-8)

    proxy = m.T @ (body[:, None] == body[None, :]).astype(float) @ m
    first = m.T @ pred["pair"] @ m
    proxy_before = np.square(first - proxy).sum()
    actual_before = np.square(first - target).sum()

    def losses(q):
        p = f.p if q < 0 else updates[q][int(y[q])]
        mat = np.eye(len(m))
        mat[i, j] = mat[j, i] = p
        after = m.T @ mat @ m
        residual = after - target
        delta = after - first
        proxy_after = np.square(after - proxy).sum()
        cross = 2.0 * np.sum((target - proxy) * delta)
        np.testing.assert_allclose(
            actual_before - np.square(residual).sum(),
            proxy_before - proxy_after + cross,
            rtol=0.0,
            atol=1.0e-12,
        )
        cost = f.weight * (p - y) ** 2
        base = f.weight * (f.p - y) ** 2
        direct = base.copy()
        touch = base.copy()
        if q >= 0:
            hit = (i == i[q]) | (i == j[q]) | (j == i[q]) | (j == j[q])
            direct[q] = cost[q]
            touch[hit] = cost[hit]
        partial = {}
        if matrix:
            # Ablate parts of the update while holding the same measured
            # masses and the same answer. Both orientations enter the readout.
            touched = pred["pair"].copy()
            for label_name in ("direct", "incident"):
                if q >= 0:
                    selection = [q] if label_name == "direct" else np.flatnonzero(hit)
                    a, b = i[selection], j[selection]
                    touched[a, b] = touched[b, a] = p[selection]
                u = m.T @ touched @ m
                partial["mae_" + label_name] = np.abs(u - target).sum()
                partial["sq_" + label_name] = np.square(u - target).sum()
            partial["prior_mae"] = np.abs(first - target).sum()
            partial["prior_sq"] = actual_before
            partial["movement_disjoint"] = np.abs(after - u).sum()
        return dict(
            **partial,
            observed=int(y[q]) if q >= 0 else -1,
            direct=direct.sum(),
            touch=touch.sum(),
            B=cost.sum(),
            mae=np.abs(residual).sum(),
            sq=(residual**2).sum(),
            total=abs(residual.sum()),
            vsq=residual.sum() ** 2,
            proxy_before=proxy_before,
            proxy_after=proxy_after,
            proxy_difference=proxy_before - proxy_after,
            interaction=cross,
            measured_change=actual_before - np.square(residual).sum(),
            representation=np.square(target - proxy).sum(),
            movement=np.square(delta).sum(),
        )

    evaluated = {q: losses(q) for q in candidates}
    results = []
    for row in questions.itertuples():
        k = row.policy
        a, b = fresh[k], frozen[k]
        assert evaluated[b]["observed"] == row.observed
        rec = dict(
            part=row.part,
            field=row.field,
            policy=k,
            selected=a,
            recorded=b,
            change=int(a != b),
            prior_B=prior,
        )
        if k != "unet":
            rec["regret"] = value(f, a, k) - value(f, b, k)
        for column, x in evaluated[b].items():
            rec[column] = evaluated[a][column]
            if hasattr(row, column):
                rec["deviation_" + column] = x - getattr(row, column)
        results.append(rec)
    if matrix:
        for r in results:
            frozen_answer = evaluated[r["recorded"]]
            for metric in (
                "prior_mae",
                "mae_direct",
                "mae_incident",
                "mae",
                "prior_sq",
                "sq_direct",
                "sq_incident",
                "sq",
                "movement_disjoint",
            ):
                r["fixed_" + metric] = frozen_answer[metric]
    return results


def run(o):
    if o.output.exists():
        raise FileExistsError(o.output)
    o.output.parent.mkdir(exist_ok=True, parents=True)
    with o.archive.open("rb") as h:
        if hashlib.file_digest(h, "sha256").hexdigest() != DIGEST:
            raise ValueError("Use the OilSpan v1.0.0 reference labels")
    loc = pd.read_csv(HERE / "benchmark/locations.csv")
    answers = pd.read_csv(HERE / "observations/answers.csv").groupby(["part", "field"])
    engines = {}
    with zipfile.ZipFile(o.archive) as z:
        paths = indexed_labels(z)
        for name, scan in loc.groupby("stack", sort=False):
            masks, offset = read_volume(z, paths[name])
            data = []
            for (region, depth), group in scan.groupby(["region", "section0"], sort=False):
                fold = (
                    ""
                    if region != "held"
                    else {"P": "HP", "B1": "HB", "K": "HK"}[group.rock.iloc[0]]
                )
                if fold not in engines:
                    engines[fold] = OilSpan(HERE / "weights" / fold, o.device, True)
                step = int(group.pitch.iloc[0])
                assert group.pitch.eq(step).all()
                start = int(depth) - offset
                assert group.depth.eq(start).all()

                def volume(r):
                    return masks[
                        start : start + 4 * step + 1,
                        r.row0 : r.row0 + r.width,
                        r.col0 : r.col0 + r.width,
                    ]

                rows = list(group.itertuples())
                observed = [volume(r)[::step].copy() for r in rows]
                predictions = engines[fold].predict(observed, step, match="scan")
                for pred, r in zip(predictions, rows, strict=True):
                    records = answers.get_group((r.part, r.field))
                    data.extend(check(pred, lambda: volume(r), records, matrix=o.matrix))
                if o.first_group:
                    break
            frame = pd.DataFrame(data)
            frame.to_csv(o.output, mode="a", index=False, header=not o.output.exists())
            print(
                name,
                len(frame),
                "rows",
                int(frame.change.sum()),
                "selections changed",
                "max fixed-question difference",
                frame.filter(like="deviation_").abs().max().max(),
                flush=True,
            )
            masks = None
            if o.first_group:
                break
    out = pd.read_csv(o.output)
    if not o.first_group:
        assert len(out) == (3370 if o.matrix else 22730)
    out = out.merge(loc[["part", "field", "rock", "region"]], on=["part", "field"], validate="m:1")
    print(out.groupby("policy")[["change", "regret"]].agg({"change": "sum", "regret": "max"}))
    if o.matrix:
        ids = ["part", "field"]
        reference = pd.read_csv(HERE / "observations" / "matrix_update.csv").set_index(ids)
        idx = pd.MultiIndex.from_frame(out[ids])
        assert idx.is_unique
        ref = reference.loc[idx]
        np.testing.assert_array_equal(out.recorded, ref["query"])
        errors = ref.drop(columns=["query", "observed"])
        new = out[["fixed_" + c for c in errors.columns]].to_numpy()
        print(
            "Largest difference with fixed questions",
            float(np.max(np.abs(new - errors.to_numpy()))),
        )
        np.testing.assert_allclose(new, errors.to_numpy(), rtol=1e-5, atol=2e-6)
        print(
            out.groupby(["region", "rock"])[["prior_mae", "mae_direct", "mae_incident", "mae"]]
            .mean()
            .groupby("region")
            .mean()
        )
        return
    print(
        out.loc[out.policy == "pairs"]
        .groupby(["region", "rock"])[["prior_B", "direct", "touch", "B"]]
        .mean()
        .groupby("region")
        .mean()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument(
        "--matrix",
        action="store_true",
        help="Compare partial and full updates of the form matrix on the original form-gain questions",
    )
    p.add_argument("--first-group", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    torch.set_num_threads(1)
    with torch.inference_mode(), threadpool_limits(1):
        run(p.parse_args())
