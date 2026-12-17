"""Double-precision CUDA reduction of selected covariance rows."""

import math
from numba import cuda, float64
import numpy as np
from accel import device_args, _lock


@cuda.jit(cache=True)
def _contract(idx, ptr, src, v, h, out, dim):
    row = cuda.blockIdx.y
    a = idx[row]
    t = cuda.threadIdx.x
    buf = cuda.shared.array(0, float64)
    for k in range(t, dim, cuda.blockDim.x):
        buf[k] = 0.0
    cuda.syncthreads()
    for k in range(ptr[a] + t, ptr[a + 1], cuda.blockDim.x):
        buf[src[k]] = v[k]
    cuda.syncthreads()
    for b in range(
        cuda.blockIdx.x * cuda.blockDim.x + t, out.shape[1], cuda.gridDim.x * cuda.blockDim.x
    ):
        ov = 0.0
        for k in range(ptr[b], ptr[b + 1]):
            ov += min(buf[src[k]], v[k])
        if ov > 0.0:
            out[row, b] += math.exp(ov - h[a] - h[b]) * (-math.expm1(-ov))


def prepare(req, P):
    if any(len(a[1]) and a[1].max() >= 5800 for a in req):
        return []
    with _lock:
        return [
            (device_args(ptr, src, v, h), int(src.max(initial=0) + 1)) for ptr, src, v, h in req
        ]


def run(prepared, idx, n):
    with _lock:
        ix = cuda.to_device(idx)
        out = cuda.to_device(np.zeros((len(idx), n), float))
        for args, dim in prepared:
            _contract[(min(24, (n + 127) // 128), len(idx)), 128, 0, 8 * dim](ix, *args, out, dim)
        return out.copy_to_host()
