"""Analytic moments of a marked or unmarked connectivity functional on a sparse window."""

import numpy as np
import forest as fr


def requirements(d, q, r):
    if len(q) > 6000:
        from all_pairs import compact

        return compact(d, q, r)
    z = d["pos"][:, 0].astype(np.int32)
    edges = d["ij"]
    rr, cc, off, _ = fr.routing(edges, r, z, q)
    ptr = np.r_[0, np.cumsum(np.bincount(rr, minlength=len(q)))].astype(np.int64)
    e = cc // 5
    k = cc % 5
    # Global key 0, plane bands 1..2L-1, node effects, then private edge effects.
    i, j = edges[e].T
    f = 2 * d["nz"]
    src = np.select(
        [k == 0, k == 2, k == 3, k == 4], [e + f + len(z), 1 + z[i] + z[j], f + i, f + j], default=0
    ).astype("i")
    v = r.ravel()[cc].astype("d")
    req = np.bincount(rr, v, minlength=len(q)).astype("d", copy=False)
    req[off] = np.inf
    return ptr, src, v, req
