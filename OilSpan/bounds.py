"""Fixed-form error bounds, with optional certificate of inconsistency with transitivity.

One slot for each (unordered form pair, number of end islands) with useful capacity.
The optimisation fixes the form and amount on each island and varies its connections.
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from summarize import observations, matrices, BASE, ID


def slots(plane, area, form, body, pitch, target, totals):
    ends = (plane == 0) | (plane == 4)
    w = np.where(ends, 0.5, 1.0) * area
    w = w / w.sum()
    z = w.copy()
    if totals == "model":
        z = w * (1.0 + ends / pitch)
        z = z / z.sum()
    elif totals != "section":
        raise ValueError(totals)
    counts = np.eye(5)[form - 3] * z[:, None]
    Y = body[:, None] == body[None, :]
    delta = target - counts.T @ Y @ counts
    i, j = np.triu_indices(len(area), 1)
    c = 2 * w[i] * w[j]
    c /= c.sum()
    d = 2 * z[i] * z[j]
    a, b = np.minimum(form[i], form[j]) - 3, np.maximum(form[i], form[j]) - 3
    useful = (~Y[i, j] & (delta[a, b] > 0)) | (Y[i, j] & (delta[a, b] < 0))
    group = 3 * (5 * a + b) + ends[i].astype(int) + ends[j].astype(int)
    lab = group[useful]

    def pool(x):
        return np.bincount(lab, weights=x[useful], minlength=75).reshape(25, 3)

    capacity = pool(d)
    cost = pool(c)
    ratio = capacity / np.maximum(cost, 1.0e-60)
    if len(lab) > 0:
        np.testing.assert_allclose(ratio.ravel()[lab], (d / c)[useful], rtol=1.0e-9)
    scale = capacity * ratio
    need = (np.triu(np.abs(delta)) * (2.0 - np.eye(5))).ravel()
    # Remove moves past the optimum for each form pair separately.
    goal = np.minimum(need, capacity.sum(1))
    open_slot = capacity > 0
    cap = np.zeros_like(capacity)
    for _ in range(3):
        residual = (goal - cap.sum(1)).clip(0.0)
        rates = (scale * open_slot).sum(1)
        proposed = scale * (residual / rates.clip(1.0e-60))[:, None]
        done = np.all((proposed <= capacity) | ~open_slot, axis=1)
        fill = open_slot & ((proposed > capacity) | done[:, None])
        cap[fill] = np.minimum(capacity, proposed)[fill]
        open_slot[fill] = False
    np.testing.assert_allclose(cap.sum(1), goal, atol=1.0e-10)

    def relaxed(level):
        # Reconstruct a symmetric optimiser for the relaxed problem.
        x = np.minimum(cap, level * scale) if np.isfinite(level) else cap
        moves = x.ravel()[lab] / capacity.ravel()[lab]
        Q = Y.astype(float)
        Q[i[useful], j[useful]] = np.where(Y[i, j][useful], 1.0 - moves, moves)
        Q[j, i] = Q[i, j]
        np.testing.assert_allclose(
            abs(counts.T @ Q @ counts - target).sum(), need.sum() - x.sum(), atol=1.0e-10
        )
        B = c @ ((Q[i, j] - Y[i, j]) ** 2)
        np.testing.assert_allclose(B, (x * x / scale.clip(1.0e-60)).sum(), atol=1.0e-10)
        return Q, c, B

    return need.sum(), cap[cap > 0], scale[cap > 0], relaxed


def pool(items):
    return (
        sum(it[0] for it in items),
        np.concatenate([it[1] for it in items]),
        np.concatenate([it[2] for it in items]),
    )


def solve(base, cap, rate, budget):
    """Solve the allocation in the Supplement. Return error and water level."""
    if budget < 0 or np.any(rate <= 0):
        raise ValueError("Invalid allocation")
    if not len(cap) or budget >= (cap**2 / rate).sum():
        return max(0.0, base - cap.sum()), np.inf
    order = np.argsort(cap / rate)
    s = rate[order]
    g = cap[order]
    before = np.r_[0.0, np.cumsum(g * g / s)[:-1]]
    slope = np.cumsum(s[::-1])[::-1]
    candidate = np.sqrt(np.maximum(0.0, budget - before) / slope)
    idx = np.where(candidate <= g / s + 1.0e-14)[0][0]
    level = candidate[idx]
    x = np.minimum(g, level * s)
    np.testing.assert_allclose(np.sum(x * x / s), budget, atol=1.0e-10, rtol=1.0e-10)
    return max(0.0, base - x.sum()), level


def transitivity(Q, c):
    """Certificate from a greedy collection of edge-disjoint violated triangles."""
    n = len(Q)
    i, j = np.triu_indices(n, 1)
    # A triangle can violate at most one orientation.
    v = Q[i] + Q[j] - 1.0 - Q[i, j, None]
    u, k = np.nonzero(v > 1.0e-10)
    if not len(u):
        return 0.0, 0
    recip = np.zeros_like(Q)
    recip[i, j] = recip[j, i] = 1.0 / c
    a, b = i[u], j[u]
    gain = v[u, k] ** 2 / (recip[a, b] + recip[b, k] + recip[a, k])
    used = np.zeros_like(Q, dtype=bool)
    total = 0.0
    accepted = 0
    for idx in np.argsort(-gain, kind="stable"):
        l1, l2, l3 = a[idx], b[idx], k[idx]
        if used[l1, l2] or used[l1, l3] or used[l2, l3]:
            continue
        used[l1, l2] = used[l2, l1] = used[l1, l3] = used[l3, l1] = used[l2, l3] = used[l3, l2] = (
            True
        )
        total += gain[idx]
        accepted += 1
    return total, accepted


def evaluate(triangles):
    grid = BASE.query("region in ['centre','rim']")
    truth = observations("matrices", False).query("method=='truth'").set_index(ID)
    islands = observations("islands", False).groupby(ID)
    split = observations("split", False).set_index(ID)
    results = []
    for (region, rock), group in grid.groupby(["region", "rock"]):
        target = matrices(truth.loc[pd.MultiIndex.from_frame(group[ID])])
        budget = group.B.sum()
        n = len(group)
        for totals in ["section", "model"]:
            collection = []
            per = []
            for t, U in zip(group.itertuples(), target, strict=True):
                key = t.part, t.field
                a = islands.get_group(key)
                if len(a) != t.islands:
                    raise ValueError(key)
                args = [a[c].to_numpy() for c in ["plane", "area", "form", "body"]]
                item = slots(*args, t.pitch, U, totals)
                collection.append(item)
                err = solve(*item[:3], t.B)[0]
                per.append(err)
                prefix = "z" if totals == "model" else "w"
                np.testing.assert_allclose(
                    [item[0], err],
                    split.loc[key, [prefix + "base", prefix + "per"]].to_numpy(),
                    atol=1.0e-7,
                )
            agg = pool(collection)
            pooled, level = solve(*agg, budget)
            if pooled > sum(per) + 1.0e-8:
                raise ValueError("Pooled result above separate bound")
            row = dict(
                region=region,
                rock=rock,
                weights=totals,
                n=n,
                B=budget / n,
                true_links=agg[0] / n,
                separate=np.mean(per),
                pooled=pooled / n,
                estimate=group.band_error.mean(),
            )
            if triangles and totals == "model" and np.isfinite(level) and level > 0:
                spent = 0.0
                additional = []
                for item in collection:
                    Q, c, m = item[3](level)
                    spent += m
                    penalty, number = transitivity(Q, c)
                    additional.append(penalty / (2.0 * level))
                np.testing.assert_allclose(spent, budget, atol=1.0e-9)
                row["triangle_bound"] = (pooled + sum(additional)) / n
                row["fields_with_violations"] = int(np.count_nonzero(additional))
                if (
                    row["triangle_bound"]
                    > split.loc[pd.MultiIndex.from_frame(group[ID]), "zs"].mean() + 1.0e-8
                ):
                    raise AssertionError("Bound exceeds attainable error.")
            results.append(row)
    return pd.DataFrame(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--triangles", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    report = evaluate(args.triangles)
    print(report.round(7).to_string(index=False))
    if args.output:
        report.to_csv(args.output, index=False, mode="x")
