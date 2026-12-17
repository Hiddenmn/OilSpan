"""Calculate the matrix targets under three different contact rules with the same inputs."""

import argparse
from pathlib import Path
import zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from threadpoolctl import threadpool_limits
from verify_benchmark import indexed_labels, read_volume

ROOT = Path(__file__).resolve().parent
FACE = ndi.generate_binary_structure(3, 1)
CUBE = ndi.generate_binary_structure(3, 3)
ID = ["part", "field"]
TRI_ROW, TRI_COL = np.triu_indices(5)
NAMES = [f"u{i}{j}" for i, j in zip(TRI_ROW, TRI_COL, strict=True)]
COLUMNS = ID + ["method", "oil", "bodies"] + NAMES


def counts(v, mask, struct):
    labels, n = ndi.label(mask, structure=struct)
    z = v[mask].astype("int64") - 3
    assert z.min() >= 0 and z.max() < 5
    h = np.bincount((labels[mask] - 1) * 5 + z, minlength=n * 5).reshape(n, 5)
    assert np.all(h.sum(1) > 0) and h.sum() == z.size
    return z.size, n, h.T @ h


def target(row, volume, start):
    s = row.pitch
    x, y, z = row.col0 - start[2], row.row0 - start[1], row.section0 - start[0]
    v = volume[z : z + 4 * s + 1, y : y + row.width, x : x + row.width]
    assert v.shape == (4 * s + 1, row.width, row.width)
    mask = v >= 3
    no, co, base = counts(v, mask, FACE)
    nd, cd, diagonal = counts(v, mask, CUBE)
    assert nd == no and cd <= co and (diagonal >= base).all()
    thin = ndi.binary_opening(np.pad(mask, 2, mode="edge"), structure=FACE)[2:-2, 2:-2, 2:-2].copy()
    thin[::s] = mask[::s]
    assert not (thin & ~mask).any()
    nt, ct, opened = counts(v, thin, FACE)
    assert nt <= no and (opened <= base).all()
    return [
        [row.part, row.field, key, m, n, *(u[TRI_ROW, TRI_COL] / (m * m))]
        for key, m, n, u in (
            ("truth", no, co, base),
            ("diagonal", nd, cd, diagonal),
            ("one_voxel_opening", nt, ct, opened),
        )
    ]


def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    fields = pd.read_csv(ROOT / "benchmark/locations.csv")
    if args.first_group:
        fields = fields[fields.part == "te8"].iloc[:16]
    group = ["stack", "section0", "row0", "col0", "pitch", "width"]
    unique = fields.drop_duplicates(group)
    records = []
    with zipfile.ZipFile(args.archive) as archive, ThreadPoolExecutor(args.workers) as pool:
        mapping = indexed_labels(archive)
        for k, sub in unique.groupby("stack"):
            a, offset = read_volume(archive, mapping[k])
            jobs = [pool.submit(target, r, a, (offset, 0, 0)) for r in sub.itertuples()]
            for j in jobs:
                records.extend(j.result())
            del a
            print(k, len(sub), "unique fields", flush=True)
    u = pd.DataFrame(records, columns=COLUMNS)
    table = fields[group + ID].merge(
        unique[group + ID].rename(columns={"part": "set0", "field": "key0"}),
        on=group,
        validate="m:1",
    )
    pieces = []
    for label, subset in u.groupby("method"):
        mapped = table.merge(
            subset.rename(columns={"part": "set0", "field": "key0"}),
            on=["set0", "key0"],
            validate="m:1",
        )
        assert len(mapped) == len(fields)
        pieces.append(mapped[COLUMNS])
    expanded = pd.concat(pieces, ignore_index=True)
    measurements = expanded.query("method!='truth'").copy()
    truth = pd.read_csv(ROOT / "observations/matrices.csv").query("method=='truth'").set_index(ID)
    native = expanded.query("method=='truth'").set_index(ID)
    np.testing.assert_allclose(native[NAMES], truth.loc[native.index, NAMES], rtol=0, atol=3.0e-8)
    ref = ROOT / "observations/contacts.csv"
    if ref.exists():
        keys = ID + ["method"]
        m = measurements.set_index(keys)
        reference = pd.read_csv(ref).set_index(keys)
        assert m.index.is_unique and reference.index.is_unique
        saved = reference.loc[m.index]
        np.testing.assert_allclose(m, saved, rtol=0, atol=1e-12)
    measurements.to_csv(args.output, index=False, float_format="%.17g")
    print("Verified native references:", len(native), "New targets:", len(measurements))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, default=Path("contacts.csv"))
    p.add_argument("--first-group", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    with threadpool_limits(1):
        main(p.parse_args())
