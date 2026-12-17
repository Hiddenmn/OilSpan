"""Reproduce the water-injection example in Supplementary Section S8 from five sections.

The only input file is the OilSpan v1.0.0 label archive (CC BY 4.0).
Create the conditional predictions before reading any intervening sections.
Write the 25 estimates and references for each square and one row per check.
"""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.ndimage import label
from threadpoolctl import threadpool_limits
import torch

from verify_benchmark import indexed_labels, read_volume, truth
from predict_oil import OilSpan

ROOT = Path(__file__).resolve().parent
PLANES = [625, 633, 641, 649, 657]
FORMS = ["film", "corner", "droplet", "column", "cluster"]


def crop(v, r):
    return v[:, r.row0 : r.row0 + r.width, r.col0 : r.col0 + r.width].copy()


def check(volume, output, step):
    reference, before = truth(volume, output, step)
    islands = output["island_map"]
    components = label(volume >= 3)[0][::step]
    keep = islands >= 0
    member = np.zeros(len(output["area"]), int)
    member[islands[keep]] = components[keep]
    q = output["question"]
    if q[0] < 0:
        return reference, before, -1, before, output["connected_forms"]
    answer = int(member[q[0]] == member[q[1]])
    # Score with the same reference and conditional probabilities after the one answer.
    conditioned = dict(output)
    conditioned["pair"] = output["pair_given_answer"][answer]
    _, after = truth(volume, conditioned, step)
    return reference, before, answer, after, output["matrix_given_answer"][answer]


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    grid = pd.read_csv(ROOT / "benchmark/locations.csv")
    cells = grid.query("part == 'te8' and stack == 'WI' and section0 == 625").sort_values("field")
    assert len(cells) == 16 and cells.pitch.eq(8).all() and cells.width.eq(160).all()
    with ZipFile(args.archive) as z:
        labels = indexed_labels(z)["WI"]
        planes = np.stack([read_volume(z, {k: labels[k]})[0][0] for k in PLANES])
        obs = [crop(planes, r) for r in cells.itertuples()]
        net = OilSpan(ROOT / "weights", device=args.device, marked=True)
        estimates = net.predict(obs, 8, match="scan", ask="pairs")
        # Scoring starts here. The predictor has seen just the five measured planes.
        stack, start = read_volume(z, {k: labels[k] for k in range(PLANES[0], PLANES[-1] + 1)})
    assert start == PLANES[0] and np.array_equal(planes, stack[::8])
    results, matrices = [], []
    for row, out in zip(cells.itertuples(), estimates, strict=True):
        ref, initial, answer, final, posterior = check(crop(stack, row), out, row.pitch)
        u = out["connected_forms"]
        q = out["question"]
        results.append(
            dict(
                field=row.field,
                row=row.row0,
                column=row.col0,
                islands=len(out["area"]),
                score=initial,
                matrix_error=abs(u - ref).sum(),
                total=u.sum(),
                reference_total=ref.sum(),
                first=q[0],
                second=q[1],
                probability=out.get("link_probability", np.nan),
                answer=answer,
                expected_gain=out["expected_gain"],
                updated_score=final,
                updated_matrix_error=abs(posterior - ref).sum(),
            )
        )
        for i, x in enumerate(FORMS):
            for j, y in enumerate(FORMS):
                matrices.append(
                    dict(
                        field=row.field,
                        first_form=x,
                        second_form=y,
                        predicted=u[i, j],
                        reference=ref[i, j],
                        updated=posterior[i, j],
                    )
                )
    result = pd.DataFrame(results)
    np.testing.assert_allclose(result.score, cells.B, rtol=0, atol=2e-6)
    np.testing.assert_allclose(result.matrix_error, cells.band_error, rtol=0, atol=2e-6)
    known = pd.read_csv(ROOT / "observations/answers.csv")
    known = known.query("part=='te8' and policy=='pairs'").set_index("field").loc[result.field]
    np.testing.assert_allclose(result.updated_score, known.B, rtol=0, atol=2e-6)
    np.testing.assert_allclose(result.updated_matrix_error, known.mae, rtol=0, atol=2e-6)
    print(
        result[["score", "matrix_error", "updated_score", "updated_matrix_error"]]
        .mean()
        .to_string()
    )
    args.output.mkdir(parents=True, exist_ok=False)
    result.to_csv(args.output / "squares.csv", index=False)
    pd.DataFrame(matrices).to_csv(args.output / "matrices.csv", index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = cli.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(2), torch.inference_mode():
        run(args)
