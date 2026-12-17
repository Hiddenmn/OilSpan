"""Exchange connection laws at fixed masses, and count missing support from the native masks."""

import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits

from predict_oil import OilSpan
from training_data import digest
from verify_benchmark import DIGEST, indexed_labels, read_volume

ROOT = Path(__file__).resolve().parent
ID = ["part", "field"]
MODES = ("distance", "residual")


def read_joins(where):
    with np.load(where, allow_pickle=False) as a:
        data = {k: a[k] for k in a.files}
    result = {}
    for key, ids in data.items():
        if key.endswith("_field"):
            part = key[:-6]
            idx = data[part + "_index"]
            for field, beg, end in zip(ids, idx[:-1], idx[1:], strict=True):
                result[part, field] = {
                    name: data[f"{name}_{part}_codes"][beg:end] for name in MODES
                }
    return data, result


def check_codes(obs, step, nets, device):
    import graph
    from levels import level, sdf_prob
    from volume_models import predict

    d = graph.extract(obs, step)
    h, marks = predict(nets, obs, step, device)
    del marks
    return dict(distance=level(d, sdf_prob(obs >= 3, step)), residual=level(d, h))


def count(t, record, step, missing, laws):
    """Compute reference statistics only after the complete five-section group is predicted."""
    cc, n = label(t >= 3)
    mask = cc > 0
    x = cc[mask].astype(np.int64) * 5 + t[mask].astype(np.int64) - 3
    h = np.bincount(x, minlength=(n + 1) * 5).reshape(n + 1, 5)[1:].astype(float)
    h /= h.sum()
    target = h.T @ h
    idx = record["island_map"]
    k = len(record["area"])
    z = idx >= 0
    np.testing.assert_array_equal(z, mask[::step])
    ids = np.empty(k, dtype=np.int32)
    ids[idx[z]] = cc[::step][z] - 1
    assert (ids >= 0).all()
    np.testing.assert_array_equal(ids[idx[z]], cc[::step][z] - 1)
    absent = missing & (np.diag(target) > 0.0)
    lost = absent[:, None] | absent[None, :]
    absent_mass = target[lost].sum()
    assert np.all(record["connected_forms"][lost] < 1.0e-12)
    volumes = h.sum(axis=1)
    no_contact = np.ones(n, dtype=bool)
    no_contact[ids] = False
    i, j = record["candidate"].T
    graph = csr_matrix((np.ones(len(i)), (i, j)), shape=(k, k))
    _, classes = connected_components(graph, directed=False)
    i, j = np.triu_indices(k, 1)
    same = np.equal.outer(ids, ids).astype(float)
    hit = same[i, j] > 0
    disconnected = classes[i] != classes[j]
    w = record["weights"][i] * record["weights"][j]
    w = w / w.sum()
    assert np.all(laws["graph"][i[disconnected], j[disconnected]] == 0)
    out = dict(
        positive=w[hit].sum(),
        unreachable=w[hit & disconnected].sum(),
        n_pairs=len(i),
        n_positive=int(hit.sum()),
        n_unreachable=int((hit & disconnected).sum()),
        missing_forms=int(absent.sum()),
        missing_mass=absent_mass,
        missing_bodies=volumes[no_contact].sum(),
        missing_pair=np.square(volumes[no_contact]).sum(),
        connected=target.sum(),
        **{f"miss{m + 3}": int(a) for m, a in enumerate(absent)},
    )
    allocations = dict(
        fitted=record["island_form_shares"],
        observed=record["weights"][:, None] * record["measured_form"],
        fixed=record["island_form_shares"].sum(axis=1, keepdims=True) * record["measured_form"],
    )
    for tag, P in {**laws, "known": same}.items():
        out["b_" + tag] = w @ np.square(P[i, j] - same[i, j])
        for key, M in allocations.items():
            np.testing.assert_allclose(M.sum(), 1.0, atol=1.0e-6, rtol=0.0)
            out[key + "_" + tag] = np.abs(M.T @ P @ M - target).sum()
    return out


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    if digest(args.archive) != DIGEST:
        raise ValueError("Use OilSpan_labels_v1.0.0.zip")
    loc = pd.read_csv(ROOT / "benchmark/locations.csv")
    table = pd.read_csv(ROOT / "observations/joints.csv")
    rows = loc.merge(
        table.loc[table.policy == "pairs", ID + ["resnet_prior"]], on=ID, validate="1:1"
    )
    assert len(rows) == 3370
    if args.first_group:
        rows = rows.query("stack=='WI' and region=='centre' and depth==625")
        assert len(rows) == 16
    data, codes = read_joins(ROOT / "benchmark/merges.npz")
    models = {}
    nets = None
    active = None
    results = []
    with zipfile.ZipFile(args.archive) as archive:
        sources = indexed_labels(archive)
        for stack, frame in rows.groupby("stack", sort=False):
            native, z0 = read_volume(archive, sources[stack])
            for (region, rock), tab in frame.groupby(["region", "rock"], sort=False):
                fold = {"P": "HP", "B1": "HB", "K": "HK"}[rock] if region == "held" else "P"
                if fold not in models:
                    models[fold] = OilSpan(
                        ROOT / "weights" / ("" if fold == "P" else fold), device=args.device
                    )
                if args.recompute and active != fold:
                    from replay_volume import load_networks

                    nets = load_networks(
                        "resunet", fold, ROOT.parent / "ComparisonWeights", args.device
                    )
                    active = fold
                for origin, block in tab.groupby("section0"):
                    step = int(block.pitch.iloc[0])
                    windows = [
                        native[
                            origin - z0 : origin - z0 + 4 * step + 1,
                            r.row0 : r.row0 + r.width,
                            r.col0 : r.col0 + r.width,
                        ]
                        for r in block.itertuples()
                    ]
                    obs = [x[::step].copy() for x in windows]
                    missing = np.ones(5, dtype=bool)
                    for a in obs:
                        missing &= np.bincount(a.ravel(), minlength=8)[3:] == 0
                    estimated = models[fold].predict(obs, step, match="scan")
                    for r, raw, img, out in zip(
                        block.itertuples(), windows, obs, estimated, strict=True
                    ):
                        assert len(out["area"]) == r.islands
                        laws = {"graph": out["pair"]}
                        i, j = np.triu_indices(r.islands, 1)
                        item = codes[r.part, r.field]
                        dmax = dict()
                        if args.recompute:
                            more = check_codes(img, step, nets, args.device)
                            for name in MODES:
                                dmax["delta_" + name] = int(
                                    np.max(np.abs(more[name].astype(int) - item[name]))
                                )
                            item = more
                        for name in MODES:
                            prob = data[f"{name}_{fold}"][item[name]]
                            a = np.eye(r.islands)
                            a[i, j] = a[j, i] = prob
                            laws[name] = a
                        summary = count(raw, out, step, missing, laws)
                        np.testing.assert_allclose(
                            summary["fitted_graph"], r.band_error, atol=2.0e-6, rtol=0
                        )
                        np.testing.assert_allclose(summary["b_graph"], r.B, atol=2.0e-6, rtol=0)
                        if not args.recompute:
                            np.testing.assert_allclose(
                                summary["b_residual"], r.resnet_prior, atol=1.0e-7, rtol=0
                            )
                        results.append(dict(part=r.part, field=r.field, **summary, **dmax))
                print(stack, region, len(tab), flush=True)
            del windows, raw, native
    result = pd.DataFrame(results)
    assert len(result) == len(rows) and not result.duplicated(ID).any()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    result.to_csv(args.output, index=False, float_format="%.16g")
    pairs = rows.merge(result, on=ID, validate="1:1")
    print(
        pairs.groupby(["region", "rock"])[
            [
                "fitted_graph",
                "fitted_residual",
                "fitted_distance",
                "fitted_known",
                "missing_mass",
                "unreachable",
            ]
        ]
        .mean()
        .groupby("region")
        .mean()
    )
    if args.recompute:
        print(result[["delta_" + n for n in MODES]].max())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, default=Path("exchange.csv"))
    p.add_argument(
        "--recompute",
        action="store_true",
        help="Recreate both merge-level arrays from the measured sections and the residual networks.",
    )
    p.add_argument("--first-group", action="store_true")
    with threadpool_limits(1):
        run(p.parse_args())
