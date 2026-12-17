"""Exact double precision pair-law reductions. Opt in with OILSPAN_ACCELERATOR=cuda.
The CPU routines in decision, treebounds and envelope are the numerical references.
Each block owns a row. No dense matrix over pairs is materialized.
"""

import threading
from numba import cuda
import numpy as np

_lock = threading.RLock()


def device_args(*xs):
    return [cuda.to_device(np.ascontiguousarray(x)) for x in xs]
