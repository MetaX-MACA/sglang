"""Guard the regular SWA128 address pattern entirely on device.
The tested P12/P13 SWA kernels obtain the last 96 addresses by additions,
so a damaged or partial result must never be used for those kernels.
"""

import torch, triton, triton.language as tl
from .pd_fast31 import Short
from .pd_knext31 import image as regular
from .pd_kfold31 import image as forward


@triton.jit
def _window(I, L, Safe, Bad, Size):
    row = tl.program_id(0)
    col = tl.arange(0, 128)
    n = tl.load(L + row)
    k = tl.load(I + 128 * row + col)
    first = tl.load(I + 128 * row)
    ok = (
        (n == 128)
        & (first >= 0)
        & (first <= Size - 128)
        & (tl.max((k != first + col).to(tl.int32), 0) == 0)
    )
    if not ok:
        tl.atomic_or(Bad, 1, sem="relaxed")
    # Even if a contract check fails on device, issue only legal loads.
    tl.store(Safe + 128 * row + col, tl.where(ok, k, col))


def prepare(ix, l, n, size, bad):
    if size < 128 or ix.shape[-1] != 128 or l.dtype != torch.int32:
        raise ValueError("incompatible SWA")
    x = torch.empty((n, 1, 128), device=ix.device, dtype=torch.int32)
    full = torch.full((n,), 128, device=ix.device, dtype=torch.int32)
    _window[(n,)](ix, l, x, bad, size, num_warps=1)
    return x, full


def op(q, v, i, s, l, which):
    handle = Short(q, v, i, s, l)
    if which != "old":
        kernel = (
            regular("c5q3a1", q.device.index)
            if which == "p12"
            else forward(0, q.device.index)
        )
        handle.launches = (kernel, handle.launches[1])
    return lambda: handle()[0]
