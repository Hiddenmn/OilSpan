"""Independently verify the main spatial tests from unrounded scores."""

from functools import lru_cache
from pathlib import Path
import argparse
import pandas as pd
import numpy as np

package = Path(__file__).resolve().parent
keys = ["part", "field"]


def read(name, typ="observations"):
    t = pd.read_csv(package / typ / (name + ".csv")).set_index(keys)
    if name != "matrices":
        assert t.index.is_unique
    return t


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("tables", type=Path, help="Output directory from summarize.py")
args = parser.parse_args()
if not __debug__:
    parser.error("Run with Python assertions enabled.")
loc = read("locations", "benchmark")
data = (
    loc.join(read("extra_controls", "benchmark"))
    .join(read("ablations"))
    .join(read("matrix_update"))
)
new = read("new_seeds", "benchmark").join(loc[["region", "rock", "row0", "col0", "pitch", "depth"]])
allmat = read("matrices")
pr = read("path_rules").join(loc[["region", "rock", "row0", "col0", "pitch", "depth"]])
t = pd.read_csv(args.tables / "paired.csv")
om = read("omission_modules").join(loc[["region", "rock", "row0", "col0", "pitch", "depth"]])
prc = read("precision").join(
    loc[["region", "rock", "row0", "col0", "pitch", "depth", "band_error", "trees"]]
)
groups = [
    "precision",
    "main",
    "links",
    "forms",
    "links_to_matrix",
    "new_seeds",
    "extensions",
    "endpoints_only",
    "matrix_update_mae",
    "matrix_update_sq",
    "omission_links",
    "omission_matrix",
    "path_rules",
]
tests = t[t.family.isin(groups)].copy()
assert len(tests) == 314, len(tests)


@lru_cache(None)
def mat(name):
    a = allmat[allmat.method.eq(name)].loc[loc.index]
    return np.stack(
        [a["u" + str(min(i, j)) + str(max(i, j))] for i in range(5) for j in range(5)], axis=1
    ).reshape(-1, 5, 5)


@lru_cache(None)
def product(name):
    u = mat(name)
    e = u.sum(1)
    b = np.einsum("ni,nj->nij", e, e / e.sum(1)[:, None])
    assert np.allclose(u.sum(1), b.sum(1), rtol=0, atol=5e-14)
    ret = loc.copy()
    ret["product"] = abs(mat("truth") - b).sum((1, 2))
    ret["joint"] = abs(mat("truth") - u).sum((1, 2))
    return ret


@lru_cache(None)
def signs(n):
    seq = np.arange(1 << n, dtype=np.int32)[:, None]
    return 1.0 - 2 * ((seq >> np.arange(n, dtype=np.int32)) & 1)


def exhaustive(v):
    # Positive first sign, both tails. Enumerate the remaining 2^(n-1) terms.
    n = len(v) - 1
    k = min(n, 13)
    u = signs(k) @ v[1 : k + 1] + v[0]
    w = signs(n - k) @ v[k + 1 :]
    count = 0
    threshold = abs(v.sum()) - 32 * np.finfo(float).eps * max(1.0, abs(v).sum())
    for i in range(0, len(w), 64):
        count += np.count_nonzero(abs(w[i : i + 64, None] + u) >= threshold)
    return count / (1 << n)


@lru_cache(None)
def bootstrap(shape):
    # Preserve the common RNG sequence for the depth and lateral resamples.
    # This calculation uses only the depth draws.
    rng = np.random.default_rng(66000)
    draws = []
    for n, slots in shape:
        draws.append(rng.multinomial(n, np.repeat(1.0 / n, n), size=30000))
        rng.multinomial(slots, np.repeat(1.0 / slots, slots), size=30000)
    return draws


def one(z):
    source = (
        product(z.condition)
        if z.family == "endpoints_only"
        else (
            new
            if z.family == "new_seeds"
            else om
            if z.family.startswith("omission")
            else pr
            if z.family == "path_rules"
            else prc
            if z.family == "precision"
            else data
        )
    )
    d = source[source.region == z.region].copy()
    assert len(d) == z.fields and not d[[z.control, z.model]].isna().any().any()
    d["value"] = d[z.control] - d[z.model]
    m = d.groupby("rock")[[z.model, z.control, "value"]].mean()
    np.testing.assert_allclose(m.mean(), [z.ours, z.other, z.effect], rtol=0, atol=1e-12)
    vals = []
    layout = []
    parts = []
    for rock in ("P", "B1", "K"):
        assert abs(m.loc[rock, "value"] - getattr(z, rock)) < 1e-12
        sub = d.loc[d.rock == rock]
        depths = sorted(sub.depth.unique())
        h = 4 * sub.pitch.iloc[0] + 1
        assert all(b - a == h for a, b in zip(depths, depths[1:]))
        groups = [depths[i : i + z.length] for i in range(0, len(depths), z.length)]
        if len(groups) > 1 and len(groups[-1]) < z.length:
            last = groups.pop()
            groups[-1].extend(last)
        # Recompute within depth groups without using any block IDs from summarize.py.
        blocks = [sub.value.loc[sub.depth.isin(xs)] for xs in groups]
        count = np.array([len(x) for x in blocks])
        sums = np.array([x.sum() for x in blocks])
        assert count.sum() == len(sub)
        vals.extend(sums / (3 * len(sub)))
        layout.append((len(groups), len(set(zip(sub.row0, sub.col0, strict=True)))))
        parts.append((count, sums))
    samples = np.zeros(30000)
    for mult, (count, sums) in zip(bootstrap(tuple(layout)), parts, strict=True):
        samples += np.einsum("ij,j->i", mult, sums) / np.einsum("ij,j->i", mult, count) / 3.0
    vals = np.array(vals)
    assert len(vals) == z.blocks and int((vals > 1e-14).sum()) == z.wins, (z, vals)
    np.testing.assert_allclose(
        np.percentile(samples, [2.5, 97.5]), [z.low, z.high], rtol=0, atol=1e-12
    )
    pv = exhaustive(vals)
    assert abs(z.p - pv) < 1.0e-13, (z, pv)
    return pv


tests["raw"] = [one(z) for z in tests.itertuples()]
for name, frame in tests.groupby(["family", "length"]):
    arr = frame.sort_values("raw")
    best = 0
    for i, z in enumerate(arr.itertuples()):
        best = max(best, min(1, z.raw * (len(arr) - i)))
        assert abs(z.adjusted - best) < 1e-13, (z, best)
print(
    f"Verified {len(tests)} errors, intervals, raw and corrected exact tests across {tests.family.nunique()} families."
)
