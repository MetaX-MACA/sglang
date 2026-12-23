# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Shared group128 INT8 MLA codec for dense Kimi and sparse DSA consumers.

Rows contain 512 INT8 NoPE values, four FP32 scales and optional BF16 RoPE.
Compact gathers and physical-slot workspaces share a reader kernel while
retaining their distinct output address spaces and graph-count semantics.
"""

from typing import Optional

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.kernels.ops.kvcache.paged_rows import paged_layout, paged_row_offset
from sglang.srt.utils import is_hip

_is_hip = is_hip()


def quantize_k_cache_int8_separate(
    k_nope: torch.Tensor,
    k_rope: Optional[torch.Tensor],
    group_size: int = 128,
    *,
    policy: str = "kimi",
):
    """Encode packed MLA rows, preserving each caller's numerical policy."""
    if group_size != 128:
        raise ValueError("INT8 MLA KV cache requires group_size=128")
    if policy not in ("kimi", "dsa"):
        raise ValueError(f"Unknown INT8 MLA quantization policy: {policy}")
    if k_rope is None:
        if policy == "kimi":
            raise ValueError("Kimi INT8 MLA requires 64 RoPE dimensions")
        k_rope = k_nope.new_empty((k_nope.shape[0], 0))
    k_nope = k_nope.squeeze(1) if k_nope.ndim == 3 else k_nope
    k_rope = k_rope.squeeze(1) if k_rope.ndim == 3 else k_rope
    if k_nope.ndim != 2 or k_nope.shape[1] != 512:
        raise ValueError(f"Expected k_nope shape (num_tokens, 512), got {k_nope.shape}")
    rope_dims = (64,) if policy == "kimi" else (0, 64)
    if k_rope.ndim != 2 or k_rope.shape[1] not in rope_dims:
        raise ValueError(f"Expected k_rope shape (num_tokens, 64), got {k_rope.shape}")
    if k_nope.device != k_rope.device:
        raise ValueError("NoPE and RoPE must be on the same device")
    if k_nope.shape[0] != k_rope.shape[0]:
        raise ValueError("k_nope and k_rope must have the same number of tokens")
    if k_nope.dtype != torch.bfloat16 or k_rope.dtype != torch.bfloat16:
        raise TypeError("INT8 MLA KV cache expects BF16 inputs")

    k_nope = k_nope.contiguous()
    k_rope = k_rope.contiguous()
    num_tokens = k_nope.shape[0]
    nope_part = torch.empty((num_tokens, 528), dtype=torch.uint8, device=k_nope.device)
    # Allocate in BF16 so even zero-width NoPE rows keep a byte stride that
    # can be viewed back as BF16 by callers (empty uint8 allocations use 1).
    rope_bf16 = torch.empty(
        (num_tokens, k_rope.shape[1]), dtype=torch.bfloat16, device=k_rope.device
    )
    rope_part = rope_bf16.view(torch.uint8)
    if num_tokens == 0:
        return nope_part.unsqueeze(1), rope_part.unsqueeze(1)

    nope_q = nope_part[:, :512].view(torch.int8)
    nope_s = nope_part[:, 512:].view(torch.float32)
    block_m = 32 if policy == "dsa" else 1
    grid = (triton.cdiv(num_tokens, block_m), 4 + (k_rope.shape[1] > 0))
    _quantize_k_cache_int8_kernel[grid](
        nope_q,
        nope_s,
        rope_bf16,
        k_nope,
        k_rope,
        nope_q.stride(0),
        nope_s.stride(0),
        rope_bf16.stride(0),
        k_nope.stride(0),
        k_rope.stride(0),
        num_tokens,
        IS_HIP=_is_hip,
        DSA_POLICY=policy == "dsa",
        GROUP_SIZE=128,
        BLOCK_M=block_m,
    )
    return nope_part.unsqueeze(1), rope_part.unsqueeze(1)


@triton.jit
def _quantize_k_cache_int8_kernel(
    output_nope_q_ptr,
    output_nope_s_ptr,
    output_rope_ptr,
    k_nope_ptr,
    k_rope_ptr,
    output_nope_q_stride_0: int,
    output_nope_s_stride_0: int,
    output_rope_stride_0: int,
    k_nope_stride_0: int,
    k_rope_stride_0: int,
    num_tokens,
    IS_HIP: tl.constexpr,
    DSA_POLICY: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    if DSA_POLICY:
        token_id = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    else:
        # Retain Kimi's scalar reduction/division, including its FP32 rounding.
        # A singleton row tensor changes scale bits on MACA at tie boundaries.
        token_id = tl.program_id(0)
    group_id = tl.program_id(1)
    offs = tl.arange(0, GROUP_SIZE)
    if group_id < 4:
        dim_offs = group_id * GROUP_SIZE + offs
        if DSA_POLICY:
            values = tl.load(
                k_nope_ptr + token_id[:, None] * k_nope_stride_0 + dim_offs[None, :],
                mask=token_id[:, None] < num_tokens,
                other=0,
            ).to(tl.float32)
            abs_max = tl.max(tl.abs(values), axis=1)
            scale = tl.maximum(abs_max, 1.0e-4) * (1.0 / 127.0)
            quant = values / scale[:, None]
        else:
            values = tl.load(k_nope_ptr + token_id * k_nope_stride_0 + dim_offs).to(tl.float32)
            abs_max = tl.max(tl.abs(values))
            scale = tl.maximum(abs_max, 1.0e-4) / 127.0
            quant = values / scale
        if DSA_POLICY:
            quant = tl.where(quant >= 0, tl.floor(quant + 0.5), tl.ceil(quant - 0.5))
        elif IS_HIP:
            quant = libdevice.round(quant)
        else:
            quant = tl.extra.cuda.libdevice.round(quant)
        lower = -128.0 if DSA_POLICY else -127.0
        quant = tl.maximum(tl.minimum(quant, 127.0), lower).to(tl.int8)
        if DSA_POLICY:
            tl.store(
                output_nope_q_ptr
                + token_id[:, None] * output_nope_q_stride_0
                + dim_offs[None, :],
                quant,
                mask=token_id[:, None] < num_tokens,
            )
            tl.store(
                output_nope_s_ptr + token_id * output_nope_s_stride_0 + group_id,
                scale,
                mask=token_id < num_tokens,
            )
        else:
            tl.store(output_nope_q_ptr + token_id * output_nope_q_stride_0 + dim_offs, quant)
            tl.store(output_nope_s_ptr + token_id * output_nope_s_stride_0 + group_id, scale)
    else:
        if DSA_POLICY:
            rope = tl.load(
                k_rope_ptr + token_id[:, None] * k_rope_stride_0 + offs[None, :],
                mask=(token_id[:, None] < num_tokens) & (offs[None, :] < 64),
                other=0,
            )
            tl.store(
                output_rope_ptr + token_id[:, None] * output_rope_stride_0 + offs[None, :],
                rope,
                mask=(token_id[:, None] < num_tokens) & (offs[None, :] < 64),
            )
        else:
            rope = tl.load(k_rope_ptr + token_id * k_rope_stride_0 + offs, mask=offs < 64)
            tl.store(output_rope_ptr + token_id * output_rope_stride_0 + offs, rope, mask=offs < 64)


def dequantize_paged(
    cache: torch.Tensor,
    indices: torch.Tensor | None,
    *,
    out: torch.Tensor | None = None,
    num_tokens: torch.Tensor | None = None,
    scatter: bool = False,
) -> torch.Tensor:
    """Gather to compact rows, or scatter selected rows to physical-slot ``out``.

    ``indices=None`` decodes every row without allocating an identity table.

    ``num_tokens`` is device-resident for graph replay. Workspace mode keeps
    the persistent <=32-program schedule used by FlashInfer/Triton MLA.
    """
    if cache.dtype != torch.int8:
        raise TypeError("Packed INT8 MLA reader requires an int8 cache")
    row_bytes = cache.shape[-1]
    if row_bytes not in (528, 656):
        raise ValueError(f"Unsupported packed INT8 MLA row width: {row_bytes}")
    rope_dim = (row_bytes - 528) // 2
    dense = indices is None
    if cache.stride(-1) != 1 or (not dense and indices.ndim != 1):
        raise ValueError("Expected contiguous cache columns and a 1-D index table")
    if not dense and indices.dtype not in (torch.int32, torch.int64):
        raise TypeError("KV indices must be int32 or int64")
    if not dense and indices.device != cache.device:
        raise ValueError("Cache and indices must be on the same device")
    if scatter and out is None:
        raise ValueError("Physical-slot decoding requires caller-owned output")
    count = cache.numel() // cache.shape[-1] if dense else indices.numel()
    if out is None:
        out = torch.empty(
            (count, 1, 512 + rope_dim), dtype=torch.bfloat16, device=cache.device
        )
    if out.dtype != torch.bfloat16 or out.shape[-1] != 512 + rope_dim:
        raise ValueError("INT8 MLA output must have BF16 latent/RoPE rows")
    if out.device != cache.device or out.stride(-1) != 1:
        raise ValueError(
            "Output must share the cache device and have contiguous columns"
        )
    output = out.view(-1, 512 + rope_dim)
    if not scatter and output.shape[0] < count:
        raise ValueError("Compact output is smaller than the index table")
    if num_tokens is not None:
        if num_tokens.numel() != 1 or num_tokens.device != cache.device:
            raise ValueError("num_tokens must be a scalar on the cache device")
        if num_tokens.dtype not in (torch.int32, torch.int64):
            raise TypeError("num_tokens must be int32 or int64")
    if count == 0:
        return out
    layout = paged_layout(cache)
    rows = cache if layout is not None else cache.view(-1, cache.shape[-1])
    q = rows[..., :512]
    scales = rows[..., 512:528].view(torch.float32)
    rope = rows[..., 528:].view(torch.bfloat16)
    page_size = layout[0] if layout is not None else 1

    def strides(part):
        if layout is not None:
            return part.stride(0), part.stride(1)
        return 0, part.stride(0)

    qp, qr = strides(q)
    sp, sr = strides(scales)
    rp, rr = strides(rope)
    index_arg = cache if dense else indices
    grid = (min(32, count) if scatter else count, 4 + (rope_dim > 0))
    _dequantize_paged_kernel[grid](
        output, q, scales, rope, index_arg,
        num_tokens.reshape(-1) if num_tokens is not None else index_arg,
        output.stride(0), 0 if dense else indices.stride(0), qp, qr, sp, sr, rp, rr,
        cache.numel() // cache.shape[-1], output.shape[0],
        COUNT=count, PAGE_SIZE=page_size, ROPE_DIM=rope_dim,
        DYNAMIC_COUNT=num_tokens is not None, SCATTER=scatter, DENSE=dense,
    )
    return out


@triton.jit
def _dequantize_paged_kernel(
    out, q, scales, rope, indices, count_ptr,
    out_stride, index_stride, qp, qr, sp, sr, rp, rr,
    cache_rows, output_rows,
    COUNT: tl.constexpr, PAGE_SIZE: tl.constexpr, ROPE_DIM: tl.constexpr,
    DYNAMIC_COUNT: tl.constexpr, SCATTER: tl.constexpr, DENSE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    count = COUNT
    if DYNAMIC_COUNT:
        count = tl.minimum(tl.maximum(tl.load(count_ptr).to(tl.int64), 0), COUNT)
    # Compact mode also zeroes inactive graph-capacity rows. Scatter mode must
    # leave all unreferenced physical workspace slots untouched.
    limit = count if SCATTER else COUNT
    offs = tl.arange(0, 128)
    while row < limit:
        if DENSE:
            slot = row
        else:
            slot = tl.load(
                indices + row * index_stride, mask=row < count, other=-1
            ).to(tl.int64)
        valid = (row < count) & (slot >= 0) & (slot < cache_rows)
        dst = slot if SCATTER else row
        store = (dst >= 0) & (dst < output_rows)
        if group < 4:
            cols = group * 128 + offs
            qo = paged_row_offset(slot, qp, qr, PAGE_SIZE)
            so = paged_row_offset(slot, sp, sr, PAGE_SIZE)
            val = tl.load(q + qo + cols, mask=valid, other=0).to(tl.float32)
            scale = tl.load(scales + so + group, mask=valid, other=0)
            tl.store(out + dst * out_stride + cols, val * scale, mask=store)
        else:
            ro = paged_row_offset(slot, rp, rr, PAGE_SIZE)
            rope_values = tl.load(rope + ro + offs, mask=valid & (offs < ROPE_DIM), other=0)
            tl.store(
                out + dst * out_stride + 512 + offs, rope_values,
                mask=store & (offs < ROPE_DIM),
            )
        row += tl.num_programs(0)
