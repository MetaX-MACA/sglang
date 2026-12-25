"""Device-only bridge for the v0.2.2 workspace and C600-U P kernels.
No model state, no changes to shared tensors. Valid slots retain their order.
This module consumes the very same rebased indices as flash_mla_sparse_fwd.
"""

from functools import lru_cache
import torch, triton, math
import triton.language as tl
from .pd_rows31 import Rows
from .pd_scan31 import repair
from .pd_livemix31 import image
from .pd_kshape31 import load
from .pd_fan31 import load as per_row


@triton.jit
def _rebase(Indices, Lengths, Packed, Lens, Bad, K, P: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, B)
    n = tl.load(Lengths + i)
    ix = tl.load(Indices + i * P + j, (j < P) & (j < n), other=-1)
    # Only the scanned prefix belongs to the operation. -1 means a hole.
    illegal = (
        (n < 1) | (n > P) | (tl.max(((ix < -1) | (ix >= K)).to(tl.int32), axis=0) != 0)
    )
    bit = ((ix >= 0) & (ix < K)).to(tl.int32)
    size = tl.sum(bit, axis=0)
    # The unmasked lanes of the ISA can still prefetch unused positions.
    # Map these lanes to one valid position of this row.
    spare = tl.min(tl.where(bit != 0, ix, 2147483647), axis=0)
    spare = tl.where(size > 0, spare, 0)
    if n == size:
        tl.store(Packed + i * P + j, tl.where(bit != 0, ix, spare), j < P)
    else:
        at = tl.cumsum(bit, axis=0)
        col = tl.where(bit != 0, at - 1, size + j - at)
        tl.store(Packed + i * P + col, tl.where(bit != 0, ix, spare), j < P)
    tl.store(Lens + i, tl.maximum(1, size))
    if illegal | (size == 0):
        tl.atomic_or(Bad, 1, sem="relaxed")


@lru_cache(None)
def code(dev, p, key):
    if p == 128:
        return image(dev, 4)
    if key == "plain":
        return image(dev, 20)
    if key == "row6":
        return per_row(dev, "row6")
    return load(dev, key)


def prepare(indices, lens, n, nk, bad):
    p = indices.shape[-1]
    assert 0 < n <= 6144 and p in (128, 640)
    t = torch.empty(
        (n * p + (8192 if n > 2048 else 2048),),
        device=indices.device,
        dtype=torch.int32,
    )
    dest = t[: n * p].view(n, 1, p)
    count = t[n * p : n * p + n]
    _rebase[(n,)](
        indices,
        lens,
        dest,
        count,
        bad,
        nk,
        p,
        128 if p == 128 else 1024,
        num_warps=1 if p == 128 else 4,
    )
    return dest, count


def supported(q, v, idx, l, s, scale, dv, n):
    return (
        q.ndim == 3
        and tuple(q.shape[1:]) == (64, 512)
        and q.is_cuda
        and 0 < n <= len(q) <= 2048
        and 0 < len(v) <= 1048576
        and tuple(v.shape[1:]) == (1, 512)
        and idx.ndim == 3
        and idx.shape[0] == len(q)
        and idx.shape[1] == 1
        and idx.shape[2] in (128, 640)
        and l is not None
        and l.shape == (len(q),)
        and s is not None
        and s.shape == (64,)
        and dv == 512
        and math.isclose(scale, 512**-0.5, rel_tol=1e-7)
        and q.dtype == v.dtype == torch.bfloat16
        and idx.dtype == l.dtype == torch.int32
        and s.dtype == torch.float32
        and all(
            t.device == q.device and t.is_contiguous() and not t.data_ptr() % 16
            for t in (q, v, s, idx, l)
        )
        and torch.cuda.current_device() == q.device.index
        and not torch.cuda.is_current_stream_capturing()
        and "C600-U" in torch.cuda.get_device_name(q.device.index)
    )


def launch(q, v, idx, s, l, counter, key="b6c5d8"):
    p = idx.shape[-1]
    z = q, v, idx, s, l
    op = Rows(z, 4 if p == 128 else 20, code(q.device.index, p, key))
    y, m, h = op()
    repair(z, y, m, h, counter)
    return y


def main(q, v, idx, s, l, n, bad, counter, key="b6c5d8"):
    clean, count = prepare(idx, l, n, len(v), bad)
    y = launch(q[:n], v, clean, s, count, counter, key)
    if n != len(q):
        full = torch.empty_like(q)
        full[:n].copy_(y)
        full[n:].zero_()
        y = full
    return y
