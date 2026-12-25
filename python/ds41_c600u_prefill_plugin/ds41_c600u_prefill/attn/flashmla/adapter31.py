"""Independent layout kernels for C600-U sparse prefill.
The same packed KV can be populated directly by the V4 FP8+BF16 page gather.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _permute(
    src,
    dst,
    query: tl.constexpr,
    vec: tl.constexpr,
    reverse: tl.constexpr,
    B: tl.constexpr,
):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    x = idx * vec
    if query:
        if reverse:
            # original bits: [13:14] group, [9:12] head, 8 half, [5:7] pair, 4 flip, [2:3] sublane
            y = (
                (x & -8192)
                | ((x & 7680) >> 6)
                | ((x & 256) << 1)
                | ((x & 224) << 5)
                | ((x & 12) << 5)
                | ((((x >> 4) ^ (x >> 2)) & 1) << 2)
                | (x & 3)
            )
        else:
            y = (
                (x & -8192)
                | ((x & 120) << 6)
                | ((x & 512) >> 1)
                | ((x & 7168) >> 5)
                | ((x & 384) >> 5)
                | ((((x >> 2) ^ (x >> 7)) & 1) << 4)
                | (x & 3)
            )
    else:
        if reverse:
            y = (
                (x & -32)
                | ((x & 12) << 1)
                | ((((x >> 4) ^ (x >> 2)) & 1) << 2)
                | (x & 3)
            )
        else:
            y = (
                (x & -32)
                | ((x & 24) >> 1)
                | ((((x >> 2) ^ (x >> 3)) & 1) << 4)
                | (x & 3)
            )
    if reverse:
        tl.store(dst + y // vec, tl.load(src + idx))
    else:
        tl.store(dst + idx, tl.load(src + y // vec))


def permute(src, dst, query=True, vector=4, b=256, w=1, reverse=False):
    if (
        src.shape != dst.shape
        or src.dtype != torch.bfloat16
        or dst.dtype != src.dtype
        or not src.is_contiguous()
        or not dst.is_contiguous()
    ):
        raise ValueError("expected contiguous BF16 tensors of the same shape")
    if (
        src.numel() % (b * vector)
        or src.numel() % (32768 if query else 512)
        or src.data_ptr() == dst.data_ptr()
    ):
        raise ValueError("incompatible input size or overlapping buffers")
    v = {4: torch.int64, 2: torch.int32, 1: torch.bfloat16}[vector]
    _permute[(src.numel() // (b * vector),)](
        src.view(v), dst.view(v), query, vector, reverse, b, num_warps=w
    )
    return dst


@triton.jit
def _swizzle(
    f8,
    raw,
    b16,
    ids,
    out,
    n,
    slots,
    PS: tl.constexpr,
    STRIDE: tl.constexpr,
    ROWS: tl.constexpr,
    STANDARD: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    tok = tl.load(ids + row, mask=row < n, other=-1)
    live = (tok >= 0) & (tok < slots)
    j = tl.where(live, tok, 0)
    base = (j // PS).to(tl.int64) * STRIDE
    offset = j % PS
    src = base + offset * 576
    scale_ptr = base + 576 * PS + offset * 8
    # 8 groups, each covering 64 output values. Group 7 is stored in BF16.
    col = tl.arange(0, 512)
    group = tl.arange(0, 8)
    e = tl.load(raw + scale_ptr[:, None] + group[None, :]).to(tl.int32)
    scale = tl.exp2((e - 127).to(tl.float32))
    a = tl.load(f8 + src[:, None] + col[None, :], mask=col[None, :] < 448, other=0.0)
    x = tl.reshape(
        tl.reshape(a.to(tl.float32), (ROWS, 8, 64)) * scale[:, :, None], (ROWS, 512)
    )
    b = tl.load(
        b16 + (src // 2)[:, None] + (col[None, :] - 224),
        mask=col[None, :] >= 448,
        other=0.0,
    )
    y = tl.where(col[None, :] < 448, x.to(tl.bfloat16), b)
    if STANDARD:
        dst = col
    else:
        dst = (
            (col & -32)
            | ((col & 12) << 1)
            | ((((col >> 4) ^ (col >> 2)) & 1) << 2)
            | (col & 3)
        )
    tl.store(
        out + row[:, None].to(tl.int64) * 512 + dst[None, :],
        tl.where(live[:, None], y, 0.0),
        mask=row[:, None] < n,
    )


def validate_pool(cache, ids, ps, out):
    if ps not in (128, 256) or cache.ndim != 2 or not len(cache):
        raise ValueError("expected V4 128- or 256-token cache pages")
    if (
        not ids.is_cuda
        or ids.device != cache.device
        or out.device != cache.device
        or ids.dtype != torch.int32
        or ids.ndim != 1
        or not ids.is_contiguous()
        or not len(ids)
    ):
        raise ValueError("expected a contiguous vector of physical int32 positions")
    if (
        cache.dtype != torch.uint8
        or cache.stride(1) != 1
        or cache.stride(0) < cache.shape[1]
        or cache.shape[1] < 584 * ps
        or cache.shape[1] % 2
        or cache.stride(0) % 2
        or cache.data_ptr() % 2
    ):
        raise ValueError("incompatible page storage or alignment")
    if (
        out.shape != (len(ids), 1, 512)
        or not out.is_contiguous()
        or out.dtype != torch.bfloat16
    ):
        raise ValueError("expected a contiguous BF16 output")
    if out.untyped_storage().data_ptr() in (
        cache.untyped_storage().data_ptr(),
        ids.untyped_storage().data_ptr(),
    ):
        raise ValueError("gather requires separate source and output buffers")


def gather_swizzled(cache, ids, ps, out, rows=4, warps=1, standard=False):
    validate_pool(cache, ids, ps, out)
    if rows not in (1, 2, 4, 8, 16) or warps not in (1, 2, 4, 8):
        raise ValueError("unsupported gather launch parameters")
    # The JIT kernel masks physical slots outside the page pool. The high-level
    # wrapper also rejects invalid positions during preparation.
    n = ids.numel()
    _swizzle[(triton.cdiv(n, rows),)](
        cache.view(torch.float8_e4m3fn),
        cache,
        cache.view(torch.bfloat16),
        ids,
        out,
        n,
        cache.shape[0] * ps,
        ps,
        cache.stride(0),
        rows,
        standard,
        num_warps=warps,
    )
    return out
