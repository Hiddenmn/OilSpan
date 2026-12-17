"""Use only the known pixels of a partially traced volume. Codes: -1 unknown, 0 nonoil, 1 oil."""

from dataclasses import dataclass
import numpy as np
from scipy import ndimage as ndi
from tracing import trace, seeds
from forest import queries, pair_weights


def partial(v, s, tickets, cap, side=None):
    """Copy all sampled faces and only visited tiles, in the order they were opened."""
    assert v.ndim == 3 and (len(v) - 1) % s == 0 and cap >= 0
    side = 2 * s if side is None else side
    depth, h, w = v.shape
    a = np.full(v.shape, -1, np.int8)
    a[::s] = v[::s] >= 3
    idx = np.nonzero(tickets)
    order = np.argsort(tickets[idx])
    cost = 0
    count = 0
    planes = set()
    for t in order:
        k, y, x = [int(i[t]) for i in idx]
        assert k % s and tickets[k, y, x] == count + 1
        r = (k, slice(y * side, (y + 1) * side), slice(x * side, (x + 1) * side))
        size = a[r].size
        if cost + size > cap:
            break
        a[r] = v[r] >= 3
        cost += size
        count += 1
        planes.add(k)
    return a, cost, count, len(planes)


def certificates(a, s, d):
    """Sharp simultaneous extremal partitions on the measured islands, by monotonicity."""
    if a.dtype != np.int8 or a.ndim != 3 or a.max() > 1 or a.min() < -1 or a[::s].min() < 0:
        raise ValueError("Invalid or incomplete measured section")
    z = d["pos"][:, 0].astype(int) * s
    reps = d["rep"]
    assert (a.reshape(len(a), -1)[z, reps] == 1).all()
    lower = ndi.label(a == 1)[0].reshape(len(a), -1)[z, reps]
    upper = ndi.label(a != 0)[0].reshape(len(a), -1)[z, reps]
    return lower, upper


@dataclass
class Contraction:
    """Projection on equalities with weights proportional to w_i w_j."""

    index: np.ndarray
    fixed: np.ndarray
    wt: np.ndarray
    size: np.ndarray

    def __call__(self, p):
        p = np.asarray(p, float)
        assert p.ndim == 1 and len(p) == len(self.index)
        pooled = np.bincount(self.index, weights=self.wt * p, minlength=len(self.size)) / self.size
        return np.where(self.fixed < 0, pooled[self.index], self.fixed)


def contract(d, q, lower, upper):
    n = len(d["a"])
    if len(lower) != n or len(upper) != n:
        raise ValueError("Expected one label per island")
    _, g = np.unique(lower, return_inverse=True)
    i, j = q.T
    x, y = g[i], g[j]
    same = x == y
    apart = upper[i] != upper[j]
    if (same & apart).any():
        raise ValueError("Inconsistent bounding partitions")
    fixed = np.where(same, 1, np.where(apart, 0, -1)).astype("i1")
    code = np.minimum(x, y) * max(1, n) + np.maximum(x, y)
    _, idx = np.unique(code, return_inverse=True)
    wt = pair_weights(d, q)
    return Contraction(idx, fixed, wt, np.bincount(idx, weights=wt))


def path(v, s, seg, ij, cap, side=None):
    if min(cap, s) <= 0:
        raise ValueError("Need an area budget and section spacing")
    a, b = (seeds(seg, s, k) for k in ij)
    ans, _, _, tickets, _ = trace(v, s, a, b, pixel_limit=int(cap), tile_size=side or 2 * s)
    return tickets, ans


def revise(prior, q, j, slope, proj):
    """Condition on a certified answer if available. Never read an unobserved truth here."""
    p = np.asarray(prior, float)
    if p.shape != (len(q),) or slope.shape != p.shape:
        raise ValueError("Incorrect probabilities or slope")
    y = int(proj.fixed[j]) if j >= 0 else -1
    variants = dict(prior=p)
    if y >= 0:
        diff = y - p[j]
        i, k = q[j]
        touch = (q == i).any(1) | (q == k).any(1)
        direct = p.copy()
        direct[j] = y
        conditional = p + diff * slope
        if not (-1.0e-5 <= conditional.min() and conditional.max() <= 1.0 + 1.0e-5):
            raise ArithmeticError("Invalid conditional law")
        conditional = np.clip(conditional, 0.0, 1.0)
        other = np.where(touch, conditional, p)
    else:
        direct = conditional = other = p
    variants.update(
        direct=direct,
        touch=other,
        condition=conditional,
        project=proj(p),
        incident=proj(other),
        both=proj(conditional),
    )
    return y, variants


def follow(v, seg, d, prior, j, slope, budgets=(0.5, 1.0, 2.0, 4.0), side=None):
    """Nested counterfactual budgets using a single causal trace, truncated by paid area."""
    s = d["pitch"]
    q = queries(len(d["a"]))
    if len(q) == 0:
        raise ValueError("No distinct islands")
    h, w = v.shape[1:]
    unit = h * w
    if j < 0:
        for b in budgets:
            yield (
                dict(
                    query=-1,
                    budget=b,
                    cost=0.0,
                    tiles=0,
                    planes=0,
                    answer=-1,
                    paid=0.0,
                    proved=0.0,
                    mass=0.0,
                ),
                dict.fromkeys(
                    ["prior", "direct", "touch", "condition", "project", "incident", "both"], prior
                ),
            )
        return
    tickets, outcome = path(v, s, seg, q[j], int(max(budgets) * unit), side)
    previous = -1
    for b in sorted(budgets):
        a, cost, nt, ns = partial(v, s, tickets, int(unit * b), side)
        if cost != previous:
            lower, upper = certificates(a, s, d)
            proj = contract(d, q, lower, upper)
            y, variants = revise(prior, q, j, slope, proj)
            proved = proj.fixed >= 0
            mass = proj.wt @ proved
            if nt == np.count_nonzero(tickets) and outcome >= 0:
                assert y == outcome
            previous = cost
        info = dict(
            query=j,
            budget=b,
            cost=cost / unit,
            tiles=nt,
            planes=ns,
            answer=y,
            paid=cost,
            proved=int(proved.sum()),
            mass=mass,
        )
        yield info, variants
