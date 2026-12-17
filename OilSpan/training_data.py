"""Rebuild the OilSpan training examples from the versioned section archive.

No generated volume, external training library, or previous experiment directory is required.
Run this script from the directory containing predict_oil.py.
"""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import time
import zipfile
import argparse
from types import SimpleNamespace
import numpy as np
from scipy.ndimage import label
from threadpoolctl import threadpool_limits
from verify_benchmark import DIGEST, indexed_labels, read_volume
from predict_oil import measured

BASE = Path(__file__).resolve().parent
SOURCES = {
    "P": ("tr8,tr4,tr16,aug", "va8"),
    "HP": ("foBt,foKt", "foBv,foKv"),
    "HB": ("foPt,foKt", "foPv,foKv"),
    "HK": ("foPt,foBt", "foPv,foBv"),
}
MANIFEST = BASE / "benchmark" / "training.csv"


def read_table():
    table = {}
    with MANIFEST.open(newline="", encoding="utf8") as file:
        for row in csv.DictReader(file):
            v = SimpleNamespace(
                **{k: (a if k in ("part", "stack") else int(a)) for k, a in row.items()}
            )
            g = table.setdefault(v.part, [])
            if v.field != len(g):
                raise ValueError("Unexpected field order")
            g.append(v)
    return table


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def group_arrays(path, keep, root):
    """Store only the central 640-pixel crops used for fitting."""
    if digest(path) != DIGEST:
        raise ValueError("Expected OilSpan_labels_v1.0.0.zip")
    root.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(path) as z:
        labels = indexed_labels(z)
        for name in sorted(keep):
            dest = root / (name + ".npy")
            meta = root / (name + ".json")
            if (
                dest.exists()
                and meta.exists()
                and digest(dest) == json.loads(meta.read_text())["sha256"]
            ):
                continue
            raw, z0 = read_volume(z, labels[name])
            y, x = [(k - 640) // 2 for k in raw.shape[1:]]
            with dest.open("wb") as stream:
                np.save(stream, raw[:, y : y + 640, x : x + 640], allow_pickle=False)
            meta.write_text(json.dumps(dict(start=[int(z0), int(y), int(x)], sha256=digest(dest))))
            print("Prepared", name, raw.shape, flush=True)
            del raw


def volume(row, bank):
    v, (z0, y0, x0) = bank[row.stack]
    z, y, x = row.section0 - z0, row.row0 - y0, row.col0 - x0
    a = v[z : z + row.depth, y : y + row.width, x : x + row.width]
    if min(z, y, x) < 0 or a.shape != (row.depth, row.width, row.width):
        raise ValueError("Window exceeds available labels")
    return a


def counts(t, c, n):
    flag = c > 0
    index = (c[flag].astype(np.int64) - 1) * 5 + t[flag].astype(np.int64) - 3
    return np.bincount(index, minlength=n * 5).reshape(n, 5).astype(float)


def training_item(row, bank):
    t = volume(row, bank)
    s = row.pitch
    # Derive every predictor input from measured sections only.
    d, _ = measured(t[::s].copy(), s, True)
    n = len(d["a"])
    if n != row.islands or len(d["ij"]) != row.edges:
        raise ValueError("Unexpected islands or edges")
    if not n:
        return None
    if not len(d["ij"]):
        d["merge"] = np.empty((0, 4), "f")
        d["node_patch"] = np.zeros((n, 24, 24), "u1")
        d["edge_patch"] = np.zeros((0, 24, 24), "u1")
    # Grid labels below are used for supervision and validation only.
    z = d["pos"][:, 0].astype("i")
    volumes, N = label(t >= 3)
    y = volumes[::s].reshape(d["nz"], -1)[z, d["rep"]]
    total = counts(t, volumes, N)
    oil = int(total.sum())
    assert oil and y.min() > 0
    U = total.T @ total / oil**2
    del volumes
    face = np.zeros((2, n), np.int32)
    charge = np.zeros((n, 2, 5), float)
    areas = d["a"].astype(float)
    for k in range(d["nz"] - 1):
        slab = t[s * k : s * (k + 1) + 1]
        cc, nc = label(slab >= 3)
        ids = np.flatnonzero((z == k) | (z == k + 1))
        side = z[ids] - k
        b = cc.reshape(len(slab), -1)[side * s, d["rep"][ids]] - 1
        assert np.all(b >= 0)
        face[side, ids] = b + 1
        seen = np.bincount(b, weights=areas[ids], minlength=nc)
        a = counts(slab[1:-1], cc[1:-1], nc)
        charge[ids, 1 - side] = a[b] * (areas[ids] / seen[b])[:, None]
    i, j = d["ij"].T
    # Candidate edges are in plane order or join islands on the same observed face.
    across = z[i] != z[j]
    assert np.all(z[i[across]] + 1 == z[j[across]])
    local = np.where(
        across,
        face[0, i] == face[1, j],
        ((face[0, i] == face[0, j]) & (face[0, i] > 0))
        | ((face[1, i] == face[1, j]) & (face[1, i] > 0)),
    )
    assert not np.any(local & (y[i] != y[j]))
    d.update(volOil=oil, truth=y, marked=U, charge=charge, local=local)
    return d


def prepare(part, table, bank, where, workers):
    # Array-only shards. Keep field order and train/validation membership fixed.
    folder = where / part
    folder.mkdir(exist_ok=True, parents=True)
    tag = digest(MANIFEST)
    t = time.perf_counter()

    def work(row):
        return training_item(row, bank)

    with ThreadPoolExecutor(workers) as pool:
        for pos in range(0, len(table), 48):
            views = table[pos : pos + 48]
            path = folder / f"group_{pos:04d}.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as a:
                    if int(a["count"]) == len(views) and str(a["manifest"]) == tag:
                        continue
            items = dict(count=len(views), manifest=tag)
            for row, d in zip(views, pool.map(work, views), strict=True):
                if d is not None:
                    for k, v in d.items():
                        items[str(row.field) + "_" + k] = v
            workfile = path.with_suffix(".partial")
            with workfile.open("wb") as f:
                np.savez_compressed(f, **items)
            workfile.replace(path)
            if pos % 240 == 0 or pos + len(views) == len(table):
                print(
                    part,
                    pos + len(views),
                    len(table),
                    round(time.perf_counter() - t, 1),
                    "s",
                    flush=True,
                )
    (folder / "size.txt").write_text(str(len(table)))


def read_parts(parts, where, smoke=False):
    manifest = read_table()
    tag = digest(MANIFEST)
    data = []
    for p in parts.split(","):
        folder = where / p
        n = int((folder / "size.txt").read_text())
        if not smoke and n != len(manifest[p]):
            raise ValueError("Incomplete data. Prepare without --smoke.")
        for j in range(0, n, 48):
            with np.load(folder / f"group_{j:04d}.npz", allow_pickle=False) as f:
                if str(f["manifest"]) != tag or int(f["count"]) != min(48, n - j):
                    raise ValueError("Changed training list")
                group = {}
                for key in f.files:
                    if key in ("count", "manifest"):
                        continue
                    index, name = key.split("_", 1)
                    value = f[key]
                    group.setdefault(int(index), {})[name] = (
                        value.item() if not value.ndim else value
                    )
                for r in manifest[p][j : min(j + 48, n)]:
                    if not r.islands:
                        continue
                    d = group[r.field]
                    d["key"] = (r.stack, r.section0, r.row0, r.col0, r.width, r.depth - 1, r.pitch)
                    data.append(d)
    return data


def main(o):
    readings = read_table()
    parts = list(
        dict.fromkeys(p for fold in o.folds for keys in SOURCES[fold] for p in keys.split(","))
    )
    if o.smoke:
        readings = {p: v[:6] for p, v in readings.items()}
    needed = {u.stack for p in parts for u in readings[p]}
    cache = o.work / "sections"
    group_arrays(o.archive, needed, cache)
    bank = {
        k: (
            np.load(cache / (k + ".npy"), mmap_mode="r", allow_pickle=False),
            json.loads((cache / (k + ".json")).read_text())["start"],
        )
        for k in needed
    }
    where = o.work / ("sample" if o.smoke else "prepared")
    for part in parts:
        prepare(part, readings[part], bank, where, o.workers)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--folds", nargs="+", choices=list(SOURCES), default=["P"])
    p.add_argument("--work", type=Path, default=Path("work"))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--smoke", action="store_true")
    with threadpool_limits(1):
        main(p.parse_args())
