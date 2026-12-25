"""Build the P19 row selector inline while validating workspace indices.
No new read of the padded lengths on the CPU or in a second kernel.
The dedicated flag has one zero-initialized slot for each of the 21
possible layers, reused only together with the corresponding packed map.
"""

import torch, triton, triton.language as tl


@triton.jit
def _pack(
    Indices,
    Lengths,
    Packed,
    Lens,
    Bad,
    Flag,
    Offset,
    K,
    P: tl.constexpr,
    B: tl.constexpr,
):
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
    if (i >= Offset) & (size != 640):
        tl.atomic_or(Flag, 1, sem="relaxed")
    if illegal | (size == 0):
        tl.atomic_or(Bad, 1, sem="relaxed")


WIDTH = 2048 + 128 + 4


def create(device):
    return torch.zeros((21, WIDTH), dtype=torch.int32, device=device)


def pack(src, valid, n, nk, bad, tab, slot, skip):
    assert 0 <= slot < 21 and 0 <= skip <= 128 and skip % 16 == 0 and skip < n <= 2048
    assert (
        tab.shape == (21, WIDTH)
        and tab.device == src.device
        and tab.dtype == torch.int32
        and tab.is_contiguous()
    )
    assert src.shape[-1] == 640 and src.size(0) >= n and valid.size(0) >= n
    ix = torch.empty((n, 1, 640), device=src.device, dtype=torch.int32)
    count = tab[slot, :n]
    flag = tab[slot, 2048 + skip : 2048 + skip + 1]
    _pack[(n,)](src, valid, ix, count, bad, flag, skip, nk, 640, 1024, num_warps=4)
    return ix, count, flag
