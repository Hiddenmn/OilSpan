"""Continue a one-answer inspection with a partially labelled array. CPU only."""

import numpy as np
from pathlib import Path
import argparse
from certified import certificates, contract, path
import forest as fr


def blank(pred):
    seg = pred["island_map"]
    s = int(pred["pitch"])
    if s < 1 or seg.ndim != 3 or len(seg) < 2:
        raise ValueError("Invalid section geometry")
    a = np.full((1 + s * (len(seg) - 1), *seg.shape[1:]), -1, dtype=np.int8)
    a[::s] = seg >= 0
    return a


def data(pred, a):
    s = int(pred["pitch"])
    seg = pred["island_map"]
    if (
        a.dtype != np.int8
        or a.shape != (1 + s * (len(seg) - 1), *seg.shape[1:])
        or not np.isin(a, [-1, 0, 1]).all()
    ):
        raise ValueError("Use the int8 template with -1 unknown, 0 nonoil and 1 oil")
    if not np.array_equal(a[::s], seg >= 0):
        raise ValueError("Measured sections differ from those in the supplied prediction")
    n = len(pred["pair"])
    if n < 2:
        raise ValueError("No distinct island pair to inspect")
    ids, idx, area = np.unique(seg, return_index=True, return_counts=True)
    keep = ids >= 0
    if not np.array_equal(ids[keep], np.arange(n)):
        raise ValueError("Invalid island numbering")
    w = seg.shape[1] * seg.shape[2]
    z = idx[keep] // w
    d = dict(rep=idx[keep] % w, nz=len(seg), pos=z[:, None], a=area[keep], pitch=s)
    np.testing.assert_allclose(fr.area_weight(d), pred["weights"], atol=1.0e-10)
    return d


def suggest(a, s, seg, ids, side, remaining):
    """First missing tile in the causal prefix. Return zero-based half-open coordinates."""
    if remaining <= 0:
        return []
    # A placeholder fill can change the trace only after its first uninspected tile.
    v = np.where(a == 1, 3, 1).astype("u1")
    order, _ = path(v, s, seg + 1, ids, a.size, side)
    visited = np.argwhere(order > 0)
    t = np.argsort(order[tuple(visited.T)])
    for z, i, j in visited[t]:
        y, x = i * side, j * side
        stop_y, stop_x = min(y + side, a.shape[1]), min(x + side, a.shape[2])
        unseen = np.count_nonzero(a[z, y:stop_y, x:stop_x] < 0)
        if unseen:
            return [z, y, stop_y, x, stop_x] if unseen <= remaining else []
    return []


def update(pred, a, cap=2.0, side=None):
    d = data(pred, a)
    s = d["pitch"]
    n = len(d["a"])
    q = fr.queries(n)
    if not np.isfinite(cap) or cap < 0 or (side is not None and side < 1):
        raise ValueError("Specify a nonnegative budget and a positive tile size")
    if "question" not in pred:
        raise ValueError("Use predict_oil.py --ask pairs to obtain a query first")
    ids = pred["question"]
    i, j = ids
    if not (0 <= i < j < n):
        raise ValueError("The prediction has no unresolved query")
    step = side or 2 * s
    unit = a.shape[1] * a.shape[2]
    spent = int(np.count_nonzero(a >= 0) - unit * d["nz"])
    lo, hi = certificates(a, s, d)
    proj = contract(d, q, lo, hi)
    answer = 1 if lo[i] == lo[j] else (0 if hi[i] != hi[j] else -1)
    base = pred["pair_given_answer"][answer] if answer >= 0 else pred["pair"]
    out = np.eye(n)
    ix = tuple(q.T)
    x = base[ix]
    out[ix] = out[ix[::-1]] = proj(x)
    if answer < 0:
        region = suggest(a, s, pred["island_map"], ids, step, int(cap * unit) - spent)
    else:
        region = []
    w = fr.area_weight(d)
    info = dict(
        question=ids,
        answer=answer,
        pair=out,
        section_connectivity=w @ out @ w,
        lower=lo,
        upper=hi,
        known_area=spent,
        cost=spent / unit,
        area_cap=cap,
        next_tile=np.asarray(region, np.int64),
        certified_mass=proj.wt @ (proj.fixed >= 0),
        projection_gain=proj.wt @ np.square(out[ix] - x),
    )
    if "island_form_shares" in pred:
        m = pred["island_form_shares"]
        u = m.T @ out @ m
        info.update(connected_forms=u, volume_connectivity=u.sum())
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prediction", type=Path)
    p.add_argument("partial", type=Path, help="Signed int8 .npy, unknown=-1, background=0, oil=1")
    p.add_argument("output", type=Path)
    p.add_argument(
        "--initialise", action="store_true", help="Create a new template at the partial path"
    )
    p.add_argument("--budget", type=float, default=2.0)
    p.add_argument("--tile", type=int)
    o = p.parse_args()
    if o.output.suffix.lower() != ".npz" or o.partial.suffix.lower() != ".npy":
        p.error("Use .npy for partial and .npz for output")
    if o.output.resolve() in (o.prediction.resolve(), o.partial.resolve()):
        p.error("Keep the original prediction and partial labels separate")
    with np.load(o.prediction, allow_pickle=False) as pred:
        if "question" not in pred:
            p.error("Create a prediction using predict_oil.py --ask pairs first.")
        if np.any(pred["question"] < 0):
            p.error("No uncertain pair is available for this field.")
        if o.initialise:
            a = blank(pred)
            if o.partial.exists():
                p.error("The partial mask exists. Omit --initialise to resume.")
            o.partial.parent.mkdir(parents=True, exist_ok=True)
            with o.partial.open("xb") as h:
                np.save(h, a, allow_pickle=False)
        else:
            a = np.load(o.partial, allow_pickle=False)
        result = update(pred, a, o.budget, o.tile)
    o.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(o.output, **result)
    print(
        "Answer",
        {-1: "unknown", 0: "disconnected", 1: "connected"}[result["answer"]],
        "| area used %.4f sections | section connectivity %.7f"
        % (result["cost"], result["section_connectivity"]),
    )
    if len(result["next_tile"]):
        z, y, yy, x, xx = result["next_tile"]
        print(f"Inspect partial[{z}, {y}:{yy}, {x}:{xx}] next. Rerun with the same prediction.")
    elif result["answer"] < 0:
        print("No complete tile within the remaining budget.")


if __name__ == "__main__":
    main()
