"""Bottleneck voxel penalty for the maximin comparison and small exhaustive checks."""

from numba import njit
import numpy as np
import torch
from scipy.ndimage import label, generate_binary_structure
import levels


@njit(cache=True, nogil=True)
def weld(par, head, link, tail, p, q, i, n, out):
    if par[q] == 0:
        return 0
    a = levels._root(par, p)
    b = levels._root(par, q)
    if a == b:
        return 0
    if par[a] > par[b]:
        a, b = b, a
    par[a] += par[b]
    par[b] = a + 1
    ha = head[a]
    hb = head[b]
    if hb == -1:
        return 0
    if ha == -1:
        head[a] = hb
        return 0
    count = 0
    u = ha
    while u != -1:
        v = hb
        while v != -1:
            first, last = (u, v) if u < v else (v, u)
            ix = first * (2 * n - first - 1) // 2 + last - first - 1
            out[ix] = i
            count += 1
            v = link[v]
        u = link[u]
    link[tail[ha]] = hb
    tail[ha] = tail[hb]
    return count


@njit(cache=True, nogil=True)
def flooding(order, m, nz, h, w):
    a = h * w
    n = len(m)
    par = np.zeros(nz * a, np.int32)
    head = np.full(len(par), -1, np.int32)
    link = np.full(n, -1, np.int32)
    tail = np.arange(n, dtype=np.int32)
    for t in range(n):
        head[m[t]] = t
    out = np.full(n * (n - 1) // 2, -1, np.int32)
    count = 0
    for i in order:
        par[i] = -1
        if i >= a:
            count += weld(par, head, link, tail, i, i - a, i, n, out)
        if i + a < len(par):
            count += weld(par, head, link, tail, i, i + a, i, n, out)
        z = i % a
        if z >= w:
            count += weld(par, head, link, tail, i, i - w, i, n, out)
        if z + w < a:
            count += weld(par, head, link, tail, i, i + w, i, n, out)
        if z % w > 0:
            count += weld(par, head, link, tail, i, i - 1, i, n, out)
        if z % w + 1 < w:
            count += weld(par, head, link, tail, i, i + 1, i, n, out)
        if count == len(out):
            break
    return out


def terminals(oil, s):
    n, h, w = oil.shape
    assert (n - 1) % s == 0 and s > 1
    v = oil[::s].copy()
    st = generate_binary_structure(3, 1)
    st[0] = False
    st[2] = False
    islands, num = label(v, structure=st)
    found = np.flatnonzero(v)
    tags = islands.ravel()[found]
    ix = np.full(num + 1, v.size, np.int64)
    np.minimum.at(ix, tags, found)
    ix = ix[1:]
    k = ix // (h * w)
    reps = k * h * w * s + ix % (h * w)
    size = np.bincount(tags, minlength=num + 1)[1:].astype(float)
    size[(k == 0) | (k + 1 == len(v))] *= 0.5
    size /= max(size.sum(), 1.0e-9)
    return reps, size


def selected(logit, oil, s):
    reps, w = terminals(oil, s)
    if len(w) < 2:
        return (np.empty(0, np.int64), np.empty(0), np.empty(0))
    t = logit.copy()
    t[::s] = np.where(oil[::s], np.inf, -np.inf)
    # Exact descending order on the network logits, raster order for ties.
    order = np.argsort(-t.ravel(), kind="stable")
    order = order[: t.size - np.count_nonzero(~oil[::s])].astype("i")
    pix = flooding(order, reps, *t.shape)
    i, j = np.triu_indices(len(w), 1)
    k = label(oil)[0].ravel()[reps]
    y = (k[i] == k[j]).astype(float)
    weight = w[i] * w[j]
    weight /= weight.sum()
    assert not np.any(y[pix < 0])
    use = pix >= 0
    assert np.isfinite(t.ravel()[pix[use]]).all()
    return pix[use].astype("i8"), y[use], weight[use]


def penalty(logits, oil, s, workers=None):
    b = logits.detach().cpu().numpy()
    tasks = zip(b, oil, [s] * len(b))
    rows = (
        [selected(*k) for k in tasks]
        if workers is None
        else list(workers.map(lambda arg: selected(*arg), tasks))
    )
    ix = np.concatenate([i + k * b[0].size for k, (i, y, w) in enumerate(rows)])
    ref = np.concatenate([y for i, y, w in rows])
    weights = np.concatenate([w for i, y, w in rows]) / len(rows)

    def cv(a, dtype):
        return torch.as_tensor(a, device=logits.device, dtype=dtype)

    sel = logits.flatten()[cv(ix, torch.int64)]
    return (cv(weights, logits.dtype) * (sel.sigmoid() - cv(ref, logits.dtype)).square()).sum()


def test():
    rng = np.random.default_rng(938)
    checked = 0
    for it in range(120):
        s = int(rng.integers(2, 5))
        v = rng.normal(size=(1 + 2 * s, 6, 7))
        if it % 4 == 1:
            v = v.round()
        o = rng.random(v.shape) < rng.uniform(0.02, 0.8)
        if it == 6:
            o[s] = False
        if it == 8:
            o[:] = False
        if it == 9:
            o[:] = True
        ptr, w = terminals(o, s)
        ix, y, wt = selected(v, o, s)
        t = v.copy()
        t[::s] = np.where(o[::s], np.inf, -np.inf)
        i, j = np.triu_indices(len(w), 1)
        cc = label(t > -np.inf)[0].ravel()[ptr]
        ok = cc[i] == cc[j]
        assert len(ix) == ok.sum()
        # Exhaust all levels of a random discrete and a continuous draw.
        for a in np.unique(t[np.isfinite(t)]):
            u = label(t >= a)[0].ravel()[ptr]
            np.testing.assert_array_equal((u[i] == u[j])[ok], v.ravel()[ix] >= a)
            checked += 1
        if it % 4 != 1 and len(ix):
            X = torch.tensor(v[None], requires_grad=True)
            z = penalty(X, o[None], s)
            z.backward()
            shift = rng.normal(size=v.shape)
            h = 1.0e-8

            def val(a):
                return float(penalty(torch.tensor(a[None]), o[None], s))

            numerical = (val(v + h * shift) - val(v - h * shift)) / (2 * h)
            np.testing.assert_allclose(numerical, (X.grad.numpy() * shift).sum(), atol=1e-7)
    print(
        "Bottleneck voxel losses and directional derivatives verified. Thresholds:",
        checked,
        flush=True,
    )


if __name__ == "__main__":
    test()
