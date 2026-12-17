"""Count connections requiring a reversal or an excursion, starting from the full central masks.

The paper uses shortest paths. This independent check propagates reachability sets in
increasing section order and labels induced intervals in a second calculation.
"""

import argparse
from pathlib import Path
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits
import numba
from training_data import group_arrays

BASE = Path(__file__).resolve().parent
FACE = ndi.generate_binary_structure(3, 1)
TAGS = ["original", "diagonal", "one_voxel_opening"]
NAMES = ["n_direct", "n_back", "n_beyond", "positive", "back", "outside"]


@numba.njit(nogil=True, cache=True)
def contacts(links, n, diagonal):
    # Label 0 is the background. A higher label belongs to a later section.
    d, H, W = links.shape
    edges = set()
    radius = 1 if diagonal else 0
    for k in range(d - 1):
        for y in range(H):
            for x in range(W):
                u = links[k, y, x]
                if not u:
                    continue
                for j in range(max(0, y - radius), min(y + radius + 1, H)):
                    for i in range(max(0, x - radius), min(x + radius + 1, W)):
                        v = links[k + 1, j, i]
                        if v:
                            edges.add(u * (n + 1) + v)
    pairs = np.empty(len(edges), np.int64)
    k = 0
    for edge in edges:
        pairs[k] = edge
        k += 1
    return np.sort(pairs)


def count_paths(mask, which, ids, coor, wt, z, step):
    # Endpoints are fixed by the original four-neighbour sections in all three checks.
    diagonal = which == "diagonal"
    struct = ndi.generate_binary_structure(3, 3 if diagonal else 1)
    struct[[0, 2]] = False
    a, n = ndi.label(mask, struct)
    keep = a[coor]
    assert np.all(keep > 0)
    codes = contacts(a, n, diagonal)
    left, right = np.divmod(codes, n + 1)
    assert np.all(left < right)
    adj = csr_matrix((np.ones(len(left), np.uint8), (left, right)), shape=(n + 1, n + 1))
    plane = np.zeros(n + 1, np.int32)
    for i, row in enumerate(a):
        plane[row] = i
    _, cc = connected_components(adj, directed=False)
    i, j = ids
    on_path = cc[keep[i]] == cc[keep[j]]

    # Python integers implement arbitrary-length bitsets, one bit per measured island.
    bits = [0] * (n + 1)
    for k, node in enumerate(keep):
        bits[node] |= 1 << k
    for u, v in zip(left, right, strict=True):
        bits[v] |= bits[u]
    mono = np.array([bool((bits[keep[v]] >> int(u)) & 1) for u, v in zip(i, j, strict=True)])

    limits = np.zeros((5, 2), int)
    levels = plane[1:]
    assert (np.diff(levels) >= 0).all()
    for ix in range(5):
        limits[ix] = 1 + np.searchsorted(levels, [ix * step, ix * step + 1])
    internal = np.zeros(len(i), bool)
    for lo in range(4):
        for hi in range(lo + 1, 5):
            use = (z[i] == lo) & (z[j] == hi)
            if not use.any():
                continue
            start, stop = limits[lo, 0], limits[hi, 1]
            _, inv = connected_components(adj[start:stop, start:stop], directed=False)
            internal[use] = inv[keep[i[use]] - start] == inv[keep[j[use]] - start]
    assert not np.any((mono & ~internal) | (internal & ~on_path))
    bent = on_path & ~mono
    out = on_path & ~internal
    return [mono.sum(), bent.sum(), out.sum(), wt[on_path].sum(), wt[bent].sum(), wt[out].sum()]


def check(row, volume, start, all_variants):
    s = row.pitch
    x, y, z = row.col0 - start[2], row.row0 - start[1], row.section0 - start[0]
    v = volume[z : z + 4 * s + 1, y : y + row.width, x : x + row.width]
    mask = v >= 3
    layers = v[::s]
    assert v.shape == (4 * s + 1, row.width, row.width)
    st = FACE.copy()
    st[[0, 2]] = False
    selected, n = ndi.label(layers >= 3, st)
    assert n == row.islands
    index, runs, area = np.unique(selected, return_index=True, return_counts=True)
    assert index[0] == 0
    plane, iy, ix = np.unravel_index(runs[1:], layers.shape)
    mark = layers[plane, iy, ix]
    assert np.array_equal(layers[selected > 0], mark[selected[selected > 0] - 1])
    coor = (plane * s, iy, ix)
    i, j = np.triu_indices(n, 1)
    m = area[1:].astype(float)
    m[(plane == 0) | (plane == 4)] *= 0.5
    w = m[i] * m[j]
    w /= w.sum()
    cross = plane[i] != plane[j]
    ids = (i[cross], j[cross])
    rows = []
    for mode in TAGS if all_variants else TAGS[:1]:
        h = mask
        if mode == "one_voxel_opening":
            h = ndi.binary_opening(np.pad(mask, 2, mode="edge"), structure=FACE)[
                2:-2, 2:-2, 2:-2
            ].copy()
            h[::s] = mask[::s]
        data = count_paths(h, mode, ids, coor, w[cross], plane, s)
        rows.append([row.part, row.field, mode, *data])
    return rows


def main(args):
    t = pd.read_csv(BASE / "benchmark/locations.csv").query("region=='centre'")
    if args.first_group:
        t = t[t.part == "te8"].iloc[:16]
    root = args.work / "sections"
    group_arrays(args.archive, set(t["stack"]), root)
    records = []
    with ThreadPoolExecutor(args.workers) as pool:
        for k, sub in t.groupby("stack"):
            a = np.load(root / (k + ".npy"), allow_pickle=False, mmap_mode="r")
            start = json.loads((root / (k + ".json")).read_text())["start"]
            jobs = [pool.submit(check, r, a, start, args.sensitivity) for r in sub.itertuples()]
            for j in jobs:
                records.extend(j.result())
            print(k, len(sub), "fields", flush=True)
    keys = ["part", "field", "method"]
    out = pd.DataFrame(records, columns=keys + NAMES)
    ref = pd.read_csv(BASE / "observations/reversals.csv")
    match = out.merge(ref, on=keys, suffixes=("", "_ref"), validate="1:1")
    assert len(match) == len(out)
    for col in NAMES:
        np.testing.assert_allclose(match[col], match[col + "_ref"], atol=1.0e-9, rtol=0)
    out.to_csv(args.output, index=False)
    print("Path frequencies matched", len(out), "field and mask combinations.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--work", type=Path, default=Path("work"))
    p.add_argument("--output", type=Path, default=Path("reversals.csv"))
    p.add_argument("--sensitivity", action="store_true")
    p.add_argument("--first-group", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    with threadpool_limits(1):
        main(p.parse_args())
