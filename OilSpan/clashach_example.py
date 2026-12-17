"""Recreate the two views of one field in the hydrogen figure.

Use the first drainage and imbibition segmented archives of Jangda et al.,
Zenodo version 2, https://doi.org/10.5281/zenodo.10500728 (CC BY 4.0).
Select a centred window by gas occupancy on the input planes. Trace the two
queried islands in the full binary field only after selecting the question.
"""

from pathlib import Path
import argparse
import numpy as np
import torch
from scipy.ndimage import label
from threadpoolctl import threadpool_limits
from replay_transfer import FILES, OFFSET, STEP, LAYERS, intervals, OilSpan, Sweep


def select(paths):
    # Count only the measured plane pixels. Row order breaks ties by depth.
    counts = np.zeros((LAYERS, len(paths)), np.int64)
    for col, path in enumerate(paths):
        for index, block in intervals(path):
            counts[index, col] = np.count_nonzero(block[::STEP, 320:480, 320:480] == 2)
    return int(np.argmax(counts.min(axis=1))), counts


def extract(source, out):
    paths = [source / name for name in list(FILES)[:2]]
    ix, counts = select(paths)
    print("Layer", ix, "observed hydrogen pixels", counts[ix])
    net = OilSpan(Path(__file__).resolve().parent / "weights", device="cpu", marked=False)
    out.mkdir(parents=True, exist_ok=False)
    for col, path in enumerate(paths):
        scan = int(path.name[:2])
        [(layer, block)] = intervals(path, {ix})
        cut = block[:, 320:480, 320:480]
        cube = cut == 2
        obs = cube[::STEP].copy()
        assert layer == ix and obs.sum() == counts[ix, col]
        d, p, _ = net.field(obs, STEP)
        sweep = Sweep(d, p["load"])
        k = int(sweep.best("pairs")[0])
        assert k >= 0
        i, j = sweep.q[k]
        ids = p["island_map"]
        cc, _ = label(cube)
        mask = ids >= 0
        body = np.zeros(len(d["a"]), np.int32)
        body[ids[mask]] = cc[::STEP][mask]
        np.testing.assert_array_equal(body[ids[mask]], cc[::STEP][mask])
        focus = np.isin(ids, [i, j])
        truth = body[sweep.q[:, 0]] == body[sweep.q[:, 1]]
        disjoint = ~np.isin(sweep.q, [i, j]).any(axis=1)
        after = np.clip(sweep.p + sweep.slope(k) * (int(truth[k]) - sweep.p[k]), 0, 1)
        gain = sweep.weight * ((sweep.p - truth) ** 2 - (after - truth) ** 2)
        print(
            "Scan",
            scan,
            "question",
            k,
            "island IDs",
            i,
            j,
            "probability",
            sweep.p[k],
            "connected",
            truth[k],
            "disjoint gain",
            gain[disjoint].sum(),
        )
        np.savez_compressed(
            out / f"case_{scan}.npz",
            scan=scan,
            layer=ix,
            field=ix * 9 + 4,
            z=OFFSET + 33 * ix,
            view=block[16],
            cut=cut,
            ids=ids,
            body=body,
            cc=cc,
            pair=[i, j],
            question=k,
            probability=sweep.p[k],
            answer=truth[k],
            focus=focus,
            after=after,
            prior=sweep.p,
            truth=truth,
            weight=sweep.weight,
            disjoint=disjoint,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(2), torch.inference_mode():
        extract(args.directory, args.output)
