"""Exact bidirectional reachability with lazily inspected tiles on an existing scan."""

from numba import njit
import numpy as np


@njit(cache=True, nogil=True)
def trace(v, s, left, right, limit=0, pixel_limit=0, tile_size=0):
    """v codes: 0..2 nonoil, >=3 oil. Seeds are C-flat indices on observed planes.
    Writes to the ticket table occur BEFORE access to any previously unobserved
    label. The returned ordered tickets suffice to verify the answer independently.
    limit counts tiles, pixel_limit charges the area inside the image. A zero limit means unlimited.
    """
    dep, h, w = v.shape
    area = h * w
    count = dep * area
    assert (dep - 1) % s == 0 and s >= 1
    u = tile_size or 2 * s
    assert u > 0
    assert len(left) > 0 and len(right) > 0
    seen = np.zeros(count, np.int8)
    queue = np.empty(count, np.int32)
    tails = np.zeros(2, np.int64)
    heads = tails.copy()
    marks = np.zeros((dep, (h + s - 1) // s, (w + s - 1) // s), np.int32)
    tickets = np.zeros((dep, (h + u - 1) // u, (w + u - 1) // u), np.int32)
    cost = 0
    pixels = 0
    for j in range(2):
        starts = left if j == 0 else right
        for pos in starts:
            assert 0 <= pos < count and (pos // area) % s == 0 and seen[pos] == 0
            seen[pos] = 1 + j
            queue[tails[j] if j == 0 else count - 1 - tails[j]] = pos
            tails[j] += 1
    while heads[0] < tails[0] and heads[1] < tails[1]:
        j = 0 if tails[0] - heads[0] <= tails[1] - heads[1] else 1
        n = queue[heads[j] if j == 0 else count - 1 - heads[j]]
        heads[j] += 1
        z = n // area
        y = (n // w) % h
        x = n % w
        for k in range(6):
            zz = z - (k == 0) + (k == 1)
            yy = y - (k == 2) + (k == 3)
            xx = x - (k == 4) + (k == 5)
            if zz < 0 or zz >= dep or yy < 0 or yy >= h or xx < 0 or xx >= w:
                continue
            a = zz * area + yy * w + xx
            if seen[a] == 2 - j:
                return 1, cost, marks, tickets, heads
            if seen[a] != 0:
                continue
            if zz % s:
                ty = yy // u
                tx = xx // u
                if tickets[zz, ty, tx] == 0:
                    if limit > 0 and cost >= limit:
                        return -1, cost, marks, tickets, heads
                    area0 = min(h - ty * u, u) * min(w - tx * u, u)
                    if pixel_limit > 0 and pixels + area0 > pixel_limit:
                        return -1, cost, marks, tickets, heads
                    pixels += area0
                    cost += 1
                    tickets[zz, ty, tx] = cost
                marks[zz, yy // s, xx // s] = 1
            # No other read from v occurs.
            if v[zz, yy, xx] >= 3:
                seen[a] = 1 + j
                queue[tails[j] if j == 0 else count - 1 - tails[j]] = a
                tails[j] += 1
            else:
                seen[a] = -1
    return 0, cost, marks, tickets, heads


def seeds(seg, pitch, i):
    a = np.flatnonzero(seg.ravel() == (i + 1))
    frame = seg.shape[1] * seg.shape[2]
    return (a + (a // frame) * frame * (pitch - 1)).astype("i")


def costs(seg, v, s, i, j):
    u = seeds(seg, s, i)
    w = seeds(seg, s, j)
    val, cost, marks, tix, h = trace(v, s, u, w)
    assert (tix > 0).sum() == cost
    dep, ny, nx = marks.shape
    planes = int(marks.any((1, 2)).sum())
    coarse = marks.reshape(dep, ny // 4, 4, nx // 4, 4).any((2, 4))
    scale = ny * nx
    return val, dict(
        fine=marks.sum() / scale,
        standard=4 * cost / scale,
        coarse=16 * coarse.sum() / scale,
        expanded=h.sum(),
        touch=planes,
        tiles=cost,
    )
