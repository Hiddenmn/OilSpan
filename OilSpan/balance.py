"""Fit a common five-form density ratio to measured sections, with fixed island amounts.
Neither connectivity nor any label on a missing plane is an input to this module.
"""

import numpy as np


def fractions(rows):
    a = np.asarray(rows, dtype="d")
    if a.ndim != 2 or not np.isfinite(a).all() or a.min(initial=0.0) < 0:
        raise ValueError("Expected finite nonnegative row counts")
    return a / a.sum(1, keepdims=True).clip(1.0e-30)


def tilt(pi, weights):
    """Return compositions; exactly absent categories have zero multiplier."""
    return fractions(np.maximum(pi, 1.0e-12) * weights)


def fit(pred, seen, replication=None):
    """pred: m x 5 interior counts. seen: m x 5 supplied-section counts.
    Optional replication reweights entire observations, e.g., in a block bootstrap.
    """
    pred = np.asarray(pred, float)
    q = fractions(pred)
    f = fractions(seen)
    if q.shape != f.shape or q.shape[1] != 5:
        raise ValueError("Use five columns on corresponding islands")
    a = pred.sum(1)
    if replication is not None:
        rep = np.asarray(replication, float)
        if rep.shape != a.shape or np.any(rep < 0.0):
            raise ValueError("Invalid weights")
        a *= rep
    if a.sum() == 0.0:
        return np.ones(5)
    if np.any(f.sum(1)[a > 0] < 0.999999999):
        raise ValueError("Missing observed marks for represented oil")
    a /= a.sum()
    target = a @ f
    active = np.flatnonzero(target > 0)
    if len(active) == 1:
        return (target > 0).astype("d")
    # Work on the active simplex, fixing the largest category as reference.
    ref = int(target.argmax())
    free = active[active != ref]
    x = np.maximum(q, 1.0e-12)
    w = target / (a @ x)
    w /= w.max()
    for it in range(1600):
        y = x * w
        y /= y.sum(1, keepdims=True)
        get = a @ y
        delta = get - target
        err = np.max(np.abs(delta))
        if err <= 1.0e-11:
            return w
        if it < 4 or it > 80:
            w[active] *= target[active] / get[active]
        else:
            # Hessian of the convex log-normaliser. The fixed reference removes the null direction.
            h = np.diag(get) - y.T @ (y * a[:, None])
            step = np.linalg.solve(h[np.ix_(free, free)], delta[free])
            w[free] *= np.exp(-step / max(1.0, np.abs(step).max() / 2.0))
        w /= w.max()
    raise ArithmeticError(("Unconverged tilt", target, get))


def apply(pred, weights):
    a = np.asarray(pred, float)
    return a.sum(1, keepdims=True) * tilt(fractions(a), weights)
