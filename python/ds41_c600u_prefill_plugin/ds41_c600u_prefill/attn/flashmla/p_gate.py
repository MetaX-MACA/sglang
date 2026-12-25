"""Recompute a dense block with exact masks if the GPU found any partial
row. The masked replay is a single branch for full blocks. Numeric repair
uses the existing guarded routine and is skipped on full blocks.
"""

import torch, triton, triton.language as tl
from .p_gate_prepare import binary
from .pd_scan31 import _scan
from .p_bridge import Rows


@triton.jit
def _fill(src, out, partial, rows, offset):
    pos = tl.arange(0, 2048)
    x = tl.load(src + pos, pos < rows, other=640)
    tl.store(out + pos, x)
    flag = tl.max(((pos >= offset) & (x != 640)).to(tl.int32), 0)
    tl.store(partial, flag)


def prepare(l, skip=0):
    assert 0 <= skip < len(l) <= 2048 and skip % 16 == 0
    assert l.is_contiguous() and l.dtype == torch.int32 and l.is_cuda
    root = torch.empty((skip + 2048 + 4,), device=l.device, dtype=l.dtype)
    flag = root[skip + 2048 : skip + 2049]
    _fill[(1,)](l, root, flag, len(l), skip, num_warps=4, num_stages=1)
    return root[: len(l)], flag


@triton.jit
def _conditional(q, kv, ix, sink, lens, y, mx, lse, counter, n, flag):
    if tl.load(flag) == 0:
        return
    _scan(q, kv, ix, sink, lens, y, mx, lse, counter, n, 16, 640, 16, 32, True)


def make(q, v, i, s, l, flag, dst, numeric):
    assert (
        flag.shape == (1,)
        and flag.is_contiguous()
        and flag.dtype == l.dtype == torch.int32
    )
    assert l.data_ptr() + 2048 * 4 == flag.data_ptr()
    assert flag.device == l.device == q.device and i.size(-1) == 640
    assert l.untyped_storage().data_ptr() == flag.untyped_storage().data_ptr()
    assert l.untyped_storage().nbytes() >= 4 * (l.storage_offset() + 2049)
    assert (
        dst.shape == q.shape
        and dst.dtype == q.dtype
        and dst.is_contiguous()
        and dst.device == q.device
    )
    z = q, v, i, s, l
    kernel = Rows(z, 20, binary(q.device.index))
    kernel.out = (dst, kernel.out[1], kernel.out[2])

    def emit():
        y, m, h = kernel()
        _conditional[(triton.cdiv(len(q), 16),)](
            q, v, i, s, l, y, m, h, numeric, len(q), flag, num_warps=4, num_stages=1
        )
        return y

    return emit
