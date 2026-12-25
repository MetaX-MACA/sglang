"""The two 288-wide halves of W13 are stored as two 256-wide main
blocks and two 32-wide tails. The local tail for four consecutive experts
is a 256-wide matrix. Keep the full-output order until after selection.
"""

import torch
import triton, triton.language as tl


@triton.jit
def _join(H, T, R, Y, B: tl.constexpr, G: tl.constexpr):
    s = tl.program_id(0) * B + tl.arange(0, B)
    row = s // 2
    local = tl.load(R + row) & (G - 1)
    a = tl.arange(0, 256)
    col = tl.arange(0, 32)
    p = tl.load(H + s[:, None] * 256 + a[None, :])
    q = tl.load(T + (row * G * 64 + local * 64 + s % 2 * 32)[:, None] + col[None, :])
    tl.store(Y + s[:, None] * 288 + a[None, :], p)
    tl.store(Y + (s * 288 + 256)[:, None] + col[None, :], q)


def stitch(h, t, ids, y, slots, rows_per=4):
    assert y.numel() == ids.numel() * 576 and h.numel() == ids.numel() * 512
    assert slots in (1, 2, 4)
    assert t.numel() == ids.numel() * 64 * slots
    assert ids.dtype == torch.int32 and all(z.is_contiguous() for z in (h, t, ids, y))
    assert (
        h.dtype == t.dtype == y.dtype == torch.bfloat16
        and ids.numel() * 2 % rows_per == 0
    )
    _join[(ids.numel() * 2 // rows_per,)](h, t, ids, y, rows_per, slots, num_warps=4)


def group(t, s, g):
    assert t.shape == (384, 64, 2560) and s.shape == (384, 160, 64)
    if g == 1:
        return t, s
    return t.view(384 // g, g * 64, 2560), s.view(-1, g, 160, 64).transpose(
        1, 2
    ).contiguous().view(-1, 160, g * 64)
