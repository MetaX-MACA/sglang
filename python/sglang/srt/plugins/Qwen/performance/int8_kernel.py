"""Fused per-token quantization and scale packing for masked INT8 GEMM."""

import torch
import triton
import triton.language as tl
from sglang.srt.utils import is_hip
from triton.language.extra import libdevice

_is_hip = is_hip()


@triton.jit
def _per_token_quant_int8_masked_pack(
    x_ptr,
    out_ptr,
    masked_m_ptr,
    M: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    PROGRAMS_PER_EXPERT: tl.constexpr,
    IS_HIP: tl.constexpr,
):
    expert = tl.program_id(0)
    row = tl.program_id(1)
    count = tl.load(masked_m_ptr + expert)
    cols = tl.arange(0, BLOCK)
    # Visit the received token rows for this expert.
    while row < count:
        offset = expert * M + row
        x = tl.load(x_ptr + offset * K + cols, cols < K, other=0.0).to(tl.float32)
        absmax = tl.maximum(tl.max(tl.abs(x)), 1e-10)
        scale = absmax / 127
        x_q = x * (127 / absmax)
        if IS_HIP:
            x_q = libdevice.round(x_q).to(tl.int8)
        else:
            x_q = tl.extra.cuda.libdevice.round(x_q).to(tl.int8)
        packed_row = out_ptr + offset * (K + 4)
        tl.store(packed_row + cols, x_q, cols < K)
        # Append the raw FP32 scale bytes expected by masked INT8 GEMM.
        tl.store((packed_row + K).to(tl.pointer_type(tl.float32)), scale)
        row += PROGRAMS_PER_EXPERT


def per_token_quant_int8_masked_pack(
    x: torch.Tensor, masked_m: torch.Tensor
) -> torch.Tensor:
    """Pack valid [expert, token, channel] rows as INT8 data + FP32 scale.

    ``masked_m[e]`` must be in [0, x.shape[1]]. Padding rows are left
    uninitialized; the consuming GEMM must use the same ``masked_m``.
    """
    assert x.ndim == 3 and x.is_contiguous()
    assert x.is_cuda and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
    groups, capacity, width = x.shape
    assert width > 0 and width % 4 == 0, "Packed FP32 scales must be aligned"
    assert masked_m.shape == (groups,) and masked_m.is_contiguous()
    assert masked_m.device == x.device and masked_m.dtype in (torch.int32, torch.int64)
    out = torch.empty((groups, capacity, width + 4), device=x.device, dtype=torch.int8)
    if groups == 0 or capacity == 0:
        return out
    # Bound the launch grid independently of the reserved token capacity.
    programs_per_expert = min(16, capacity)
    block = triton.next_power_of_2(width)
    _per_token_quant_int8_masked_pack[(groups, programs_per_expert)](
        x,
        out,
        masked_m,
        M=capacity,
        K=width,
        BLOCK=block,
        PROGRAMS_PER_EXPERT=programs_per_expert,
        IS_HIP=_is_hip,
        num_warps=min(max(block // 256, 1), 8),
        num_stages=1,
    )
    return out
