# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
import logging
from typing import Tuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.srt.utils import is_cuda, is_hip
from sglang.srt.utils.common import get_bool_env_var

_is_cuda = is_cuda()
_is_hip = is_hip()
_USE_SGL_KERNEL_QUANT = get_bool_env_var("USE_SGL_KERNEL_QUANT", "True")
if _USE_SGL_KERNEL_QUANT:
    from sgl_kernel import scaled_int8_quant

if _is_cuda:
    from sglang.kernels.ops.quantization.per_token_group_quant import (
        per_token_group_quant,
    )

logger = logging.getLogger(__name__)


@triton.jit
def _per_token_quant_int8(
    x_ptr,
    xq_ptr,
    scale_ptr,
    x_sum_ptr,
    stride_x,
    stride_xq,
    N,
    CAL_SUM: tl.constexpr,
    BLOCK: tl.constexpr,
    IS_HIP: tl.constexpr,
):
    # Adapted from https://github.com/InternLM/lmdeploy/blob/086481ed84b59bee3b8e4274e5fc69620040c048/lmdeploy/pytorch/kernels/cuda/w8a8_triton_kernels.py#L282
    row_id = tl.program_id(0)

    cols = tl.arange(0, BLOCK)
    mask = cols < N

    x = tl.load(x_ptr + row_id * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    absmax = tl.maximum(tl.max(tl.abs(x)), 1e-10)
    scale_x = absmax / 127
    x_q = x * (127 / absmax)
    if IS_HIP:
        # ROCm Triton dropped the CUDA `tl.extra.cuda.libdevice.*` shim
        # (`__nv_roundf`); use the backend-agnostic libdevice instead.
        x_q = libdevice.round(x_q).to(tl.int8)
    else:
        x_q = tl.extra.cuda.libdevice.round(x_q).to(tl.int8)
    if CAL_SUM:
        x_sum = tl.sum(x, axis=0)
        tl.store(x_sum_ptr + row_id, x_sum.to(x_sum_ptr.dtype.element_ty))

    tl.store(xq_ptr + row_id * stride_xq + cols, x_q, mask=mask)
    tl.store(scale_ptr + row_id, scale_x.to(scale_ptr.dtype.element_ty))


@triton.jit
def _per_token_quant_int8_multirow(
    x_ptr,
    xq_ptr,
    scale_ptr,
    x_sum_ptr,
    stride_x,
    stride_xq,
    n_rows,
    n_cols,
    CAL_SUM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_HIP: tl.constexpr,
):
    """Quantize several token rows in one program to amortize launch overhead."""
    row_start = tl.program_id(0) * BLOCK_M
    rows = row_start + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    mask = (rows[:, None] < n_rows) & (cols[None, :] < n_cols)

    x_offsets = rows[:, None] * stride_x + cols[None, :]
    x = tl.load(x_ptr + x_offsets, mask=mask, other=0.0).to(tl.float32)
    absmax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-10)
    scale_x = absmax / 127.0
    x_q = x * (127.0 / absmax[:, None])
    if IS_HIP:
        x_q = libdevice.round(x_q).to(tl.int8)
    else:
        x_q = tl.extra.cuda.libdevice.round(x_q).to(tl.int8)

    if CAL_SUM:
        x_sum = tl.sum(x, axis=1)
        tl.store(
            x_sum_ptr + rows,
            x_sum.to(x_sum_ptr.dtype.element_ty),
            mask=rows < n_rows,
        )

    xq_offsets = rows[:, None] * stride_xq + cols[None, :]
    tl.store(xq_ptr + xq_offsets, x_q, mask=mask)
    tl.store(
        scale_ptr + rows,
        scale_x.to(scale_ptr.dtype.element_ty),
        mask=rows < n_rows,
    )


def _get_per_token_quant_rows_per_program(n_rows: int, n_cols: int) -> int:
    block_n = triton.next_power_of_2(n_cols)
    # Bound the tile working set while retaining enough programs to saturate
    # the device. These limits cover the C600 prefill shapes without tuning.
    max_rows_by_work = max(1, 4096 // block_n)
    rows_by_grid = max(1, n_rows // 512)
    rows_by_grid = 1 << (rows_by_grid.bit_length() - 1)
    return min(16, max_rows_by_work, rows_by_grid)


def per_token_quant_int8(x, scale_dtype=torch.float32, cal_sum=False):
    if _USE_SGL_KERNEL_QUANT:
        x, scale, _ = scaled_int8_quant(x)
        return x, scale

    M = x.numel() // x.shape[-1]
    N = x.shape[-1]
    x_q = torch.empty_like(x, device=x.device, dtype=torch.int8)
    scales = torch.empty(x.shape[:-1] + (1,), device=x.device, dtype=scale_dtype)
    if cal_sum:
        x_sum = torch.empty(x.shape[:-1], device=x.device, dtype=x.dtype)
    else:
        x_sum = None
    BLOCK = triton.next_power_of_2(N)
    rows_per_program = _get_per_token_quant_rows_per_program(M, N)
    num_warps = min(max(BLOCK * rows_per_program // 256, 1), 8)

    assert x.is_contiguous()
    if rows_per_program > 1:
        _per_token_quant_int8_multirow[(triton.cdiv(M, rows_per_program),)](
            x,
            x_q,
            scales,
            x_sum,
            stride_x=x.stride(-2),
            stride_xq=x_q.stride(-2),
            n_rows=M,
            n_cols=N,
            CAL_SUM=cal_sum,
            BLOCK_M=rows_per_program,
            BLOCK_N=BLOCK,
            IS_HIP=_is_hip,
            num_warps=num_warps,
            num_stages=1,
        )
    else:
        _per_token_quant_int8[(M,)](
            x,
            x_q,
            scales,
            x_sum,
            stride_x=x.stride(-2),
            stride_xq=x_q.stride(-2),
            N=N,
            CAL_SUM=cal_sum,
            BLOCK=BLOCK,
            IS_HIP=_is_hip,
            num_warps=num_warps,
            num_stages=1,
        )
    if cal_sum:
        return x_q, scales, x_sum
    else:
        return x_q, scales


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


def per_token_quant_int8_pack(routed_input: torch.Tensor) -> torch.Tensor:
    """Quantize BF16 tokens to INT8 and append each raw FP32 scale.

    The BF16 result is a byte carrier.  Each row contains ``D`` INT8 values,
    four scale bytes, and padding up to the alignment required by W4A8
    MaskedGroupedGEMM.
    """
    if routed_input.dtype != torch.bfloat16:
        raise TypeError(f"routed_input must be BF16, got {routed_input.dtype}")
    if routed_input.dim() != 2:
        raise ValueError(
            "routed_input must have shape [T, D], "
            f"got {tuple(routed_input.shape)}"
        )
    if not routed_input.is_contiguous():
        raise ValueError("routed_input must be contiguous")

    hidden_size = routed_input.shape[1]
    packed_size = (hidden_size // 2 + 257) // 256 * 256
    output = torch.empty(
        (routed_input.shape[0], packed_size),
        dtype=torch.bfloat16,
        device=routed_input.device,
    )

    if routed_input.shape[0] == 0:
        return output

    from mcoplib import op as mcoplib_op

    mcoplib_op.per_token_quant_int8_pack(output, routed_input)
    return output


@triton.jit
def _per_token_group_quant_int8(
    # Pointers to inputs and output
    y_ptr,
    y_q_ptr,
    y_s_ptr,
    # Stride of input
    y_stride,
    # Columns of input
    N,
    # Avoid to divide zero
    eps,
    # Information for int8
    int8_min,
    int8_max,
    # Meta-parameters
    BLOCK: tl.constexpr,
):
    """A Triton-accelerated function to perform per-token-group quantization on a
    tensor.

    This function converts the tensor values into int8 values.
    """
    # Map the program id to the row of X and Y it should compute.
    g_id = tl.program_id(0)
    y_ptr += g_id * y_stride
    y_q_ptr += g_id * y_stride
    y_s_ptr += g_id

    cols = tl.arange(0, BLOCK)  # N <= BLOCK
    mask = cols < N

    y = tl.load(y_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    # Quant
    _absmax = tl.maximum(tl.max(tl.abs(y)), eps)
    y_s = _absmax / int8_max
    y_q = tl.clamp(y / y_s, int8_min, int8_max).to(y_q_ptr.dtype.element_ty)

    tl.store(y_q_ptr + cols, y_q, mask=mask)
    tl.store(y_s_ptr, y_s)


def per_token_group_quant_int8(
    x: torch.Tensor,
    group_size: int,
    eps: float = 1e-10,
    dtype: torch.dtype = torch.int8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Function to perform per-token-group quantization on an input tensor `x`.

    It converts the tensor values into signed int8 values and returns the
    quantized tensor along with the scaling factor used for quantization.

    Args:
        x: The input tensor with ndim >= 2.
        group_size: The group size used for quantization.
        eps: The minimum to avoid dividing zero.
        dtype: The dype of output tensor. Note that only `torch.int8` is supported for now.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: The quantized tensor and the scaling factor for quantization.
    """
    assert x.shape[-1] % group_size == 0, (
        "the last dimension of `x` cannot be divisible by `group_size`"
    )
    assert x.is_contiguous(), "`x` is not contiguous"

    iinfo = torch.iinfo(dtype)
    int8_max = iinfo.max
    int8_min = iinfo.min

    x_q = torch.empty_like(x, device=x.device, dtype=dtype)
    M = x.numel() // group_size
    N = group_size
    x_s = torch.empty(
        x.shape[:-1] + (x.shape[-1] // group_size,),
        device=x.device,
        dtype=torch.float32,
    )

    BLOCK = triton.next_power_of_2(N)
    # heuristics for number of warps
    num_warps = min(max(BLOCK // 256, 1), 8)
    num_stages = 1
    _per_token_group_quant_int8[(M,)](
        x,
        x_q,
        x_s,
        group_size,
        N,
        eps,
        int8_min=int8_min,
        int8_max=int8_max,
        BLOCK=BLOCK,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    return x_q, x_s


def sglang_per_token_group_quant_int8(
    x: torch.Tensor,
    group_size: int,
    eps: float = 1e-10,
    dtype: torch.dtype = torch.int8,
):
    assert x.shape[-1] % group_size == 0, (
        "the last dimension of `x` cannot be divisible by `group_size`"
    )
    assert x.is_contiguous(), "`x` is not contiguous"
    assert dtype == torch.int8
    # per_token_group_quant bakes the int8 constants in ([-128, 127], eps 1e-10).
    assert eps == 1e-10, (
        f"per_token_group_quant bakes the absmax floor in at 1e-10, got {eps}"
    )

    return per_token_group_quant(x, group_size=group_size, out_dtype=dtype)
