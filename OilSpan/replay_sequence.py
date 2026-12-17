"""Estimate the four carbonate stages, then verify the decomposition by counting individual bodies."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import label
import balance
from training_data import group_arrays
from predict_oil import OilSpan

HERE = Path(__file__).resolve().parent
STAGES = ("Oil", "WI", "NPI-006", "NPI-012")
KEY = ["group", "z", "y", "x"]
TRI = [f"u{i}{j}" for i in range(5) for j in range(i, 5)]


def count_bodies(volume):
    # Reference joint matrix and exact distribution over bodies given connection.
    mask = volume >= 3
    ids, n = label(mask)
    h = np.column_stack([np.bincount(ids[volume == i], minlength=n + 1)[1:] for i in range(3, 8)])
    N = h.sum(1)
    assert N.min() > 0 and N.sum() == mask.sum()
    a = (N.astype(float) / N.sum()) ** 2
    f = h / N[:, None]
    u = (a @ f) / a.sum()
    spread = a @ np.sum((f - u) ** 2, axis=1)
    return h.T @ h / float(N.sum()) ** 2, a.sum(), u, spread


def field_form(record, obs):
    ids = record["island_map"]
    n = len(record["area"])
    c = np.column_stack([np.bincount(ids[obs == i], minlength=n) for i in range(3, 8)])
    np.testing.assert_array_equal(c.sum(1), record["area"])
    return record["weights"][:, None] * c / c.sum(1)[:, None]


@torch.inference_mode()
def section_group(v, band, net):
    predictions = []
    for row in band.itertuples():
        cube = v[row.z : row.z + 33, row.y : row.y + 160, row.x : row.x + 160]
        obs = cube[::8].copy()
        _, record, (inside, seen) = net.field(obs, 8)
        predictions.append((record, inside, seen, obs, cube))
    factor = balance.fit(*(np.vstack([a[j] for a in predictions]) for j in (1, 2)))
    for record, inside, seen, obs, cube in predictions:
        M = balance.apply(inside, factor) + seen
        M = M / M.sum()
        F = field_form(record, obs)
        P = record["pair"]
        raw, connected, end, spread = count_bodies(cube)
        yield dict(truth=raw, measured=F.T @ P @ F, OilSpan=M.T @ P @ M), connected, end, spread


def main(args):
    torch.set_num_threads(1)
    data = pd.read_csv(HERE / "observations/stages.csv")
    target = data.set_index(KEY + ["method"])[TRI]
    assert target.index.is_unique
    net = OilSpan(HERE / "weights", device="cpu", marked=True)
    root = args.work / "sections"
    group_arrays(args.archive, STAGES, root)
    rows = []
    for stage in STAGES:
        tab = data.query("group==@stage and method=='truth'").sort_values(["z", "y", "x"])
        assert len(tab) == 96
        v = np.load(root / (stage + ".npy"), mmap_mode="r", allow_pickle=False)
        stats = []
        peak = {k: 0.0 for k in ("truth", "measured", "OilSpan")}
        for depth, band in tab.groupby("z"):
            assert len(band) == 16
            for row, (answers, w, u, h) in zip(
                band.itertuples(), section_group(v, band, net), strict=True
            ):
                stats.append((w, u, h))
                for method, m in answers.items():
                    a = m[np.triu_indices(5)]
                    b = target.loc[(stage, depth, row.y, row.x, method)].to_numpy()
                    peak[method] = max(peak[method], abs(a - b).max())
                    np.testing.assert_allclose(
                        a, b, rtol=0, atol=2e-12 if method == "truth" else 2e-6
                    )
                    rows.append([stage, depth, row.y, row.x, method, *a])
        w, u, h = map(np.stack, zip(*stats))
        w_norm = w / w.sum()
        pooled = w_norm @ u
        across = w_norm @ np.sum((u - pooled) ** 2, axis=1)
        within = h.sum() / w.sum()
        diag = tab[["u00", "u11", "u22", "u33", "u44"]].to_numpy().sum() / w.sum()
        np.testing.assert_allclose(across + within, diag - pooled @ pooled, atol=2.0e-12, rtol=0)
        print(
            stage,
            "endpoint shares",
            pooled.round(6),
            "between fields",
            round(across, 7),
            "within fields",
            round(within, 7),
            "max matrix differences",
            {k: float(v) for k, v in peak.items()},
            flush=True,
        )
    pd.DataFrame(rows, columns=KEY + ["method"] + TRI).to_csv(args.output, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--output", type=Path, default=Path("stage_replay.csv"))
    main(parser.parse_args())
