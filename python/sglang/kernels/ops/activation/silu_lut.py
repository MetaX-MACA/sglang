# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""FP16/BF16 SiLU rounding and multiply in one lookup-based Triton pass."""
from __future__ import annotations

import threading

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _silu_mul_lut_kernel(x_ptr, lut_ptr, y_ptr, total, hidden: tl.constexpr, out_stride: tl.constexpr,
                         BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offset < total
    row = offset // hidden
    col = offset % hidden
    gate = tl.load(x_ptr + row * (2 * hidden) + col, mask, other=0)
    up = tl.load(x_ptr + row * (2 * hidden) + hidden + col, mask, other=0)
    bits = gate.to(tl.uint16, bitcast=True).to(tl.int32)
    activated = tl.load(lut_ptr + bits, mask, other=0)
    result = (activated.to(tl.float32) * up.to(tl.float32)).to(y_ptr.dtype.element_ty)
    bits = result.to(tl.uint16, bitcast=True)
    # BF16 preserves operand signs. MetaX FP16 canonicalizes products with
    # a zero operand, but retains the sign when nonzero products underflow.
    act_bits = activated.to(tl.uint16, bitcast=True)
    up_bits = up.to(tl.uint16, bitcast=True)
    zero_sign = (act_bits ^ up_bits) & 0x8000
    if y_ptr.dtype.element_ty == tl.float16:
        nonzero_operands = ((act_bits & 0x7FFF) != 0) & ((up_bits & 0x7FFF) != 0)
        zero_sign = tl.where(nonzero_operands, zero_sign, 0)
    bits = tl.where((bits & 0x7FFF) == 0, zero_sign, bits).to(tl.uint16)
    tl.store(y_ptr + row * out_stride + col,
             bits.to(y_ptr.dtype.element_ty, bitcast=True), mask)


@triton.jit
def _silu_mul_lut_int64_kernel(x_ptr, lut_ptr, y_ptr, total, hidden: tl.constexpr, out_stride: tl.constexpr,
                               BLOCK: tl.constexpr):
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offset < total
    row = offset // hidden
    col = offset % hidden
    gate = tl.load(x_ptr + row * (2 * hidden) + col, mask, other=0)
    up = tl.load(x_ptr + row * (2 * hidden) + hidden + col, mask, other=0)
    bits = gate.to(tl.uint16, bitcast=True).to(tl.int32)
    activated = tl.load(lut_ptr + bits, mask, other=0)
    result = (activated.to(tl.float32) * up.to(tl.float32)).to(y_ptr.dtype.element_ty)
    bits = result.to(tl.uint16, bitcast=True)
    act_bits = activated.to(tl.uint16, bitcast=True)
    up_bits = up.to(tl.uint16, bitcast=True)
    zero_sign = (act_bits ^ up_bits) & 0x8000
    if y_ptr.dtype.element_ty == tl.float16:
        nonzero_operands = ((act_bits & 0x7FFF) != 0) & ((up_bits & 0x7FFF) != 0)
        zero_sign = tl.where(nonzero_operands, zero_sign, 0)
    bits = tl.where((bits & 0x7FFF) == 0, zero_sign, bits).to(tl.uint16)
    tl.store(y_ptr + row * out_stride + col,
             bits.to(y_ptr.dtype.element_ty, bitcast=True), mask)


def _needs_int64_indexing(rows: int, width: int, out_stride: int) -> bool:
    """Check host-side tensor metadata, including masked lanes of the last tile."""
    total = rows * width
    max_input = rows * (2 * width) - 1
    max_output = (rows - 1) * out_stride + width - 1
    max_lane = triton.cdiv(total, 8192) * 8192 - 1
    return max(max_input, max_output, max_lane) > 2**31 - 1


_luts: dict[tuple[int, torch.dtype], torch.Tensor] = {}
_lut_lock = threading.Lock()


def _get_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (index, dtype)
    with _lut_lock:
        lut = _luts.get(key)
        if lut is None:
            # First use normally occurs during eager warmup. If a caller reaches
            # graph capture first, retain the original activation for that call.
            if torch.cuda.is_current_stream_capturing():
                return None
            codes = torch.arange(65536, device=device, dtype=torch.int32).to(torch.int16)
            lut = F.silu(codes.view(dtype)).contiguous()
            # Publish only after initialization is visible to other CUDA streams.
            torch.cuda.current_stream(device).synchronize()
            _luts[key] = lut
        return lut


def fused_silu_mul(hidden: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor | None:
    """Return fused output, or None when the lookup cannot be used safely."""
    if (not hidden.is_cuda or hidden.dtype not in (torch.float16, torch.bfloat16) or
            hidden.ndim != 2 or not hidden.is_contiguous() or
            hidden.shape[1] % 2):
        return None
    lut = _get_lut(hidden.device, hidden.dtype)
    if lut is None:
        return None
    rows, two_hidden = hidden.shape
    width = two_hidden // 2
    if out is None:
        out = torch.empty((rows, width), device=hidden.device, dtype=hidden.dtype)
    elif (out.shape != (rows, width) or out.dtype != hidden.dtype or
          out.device != hidden.device or out.stride(1) != 1 or out.stride(0) < width):
        return None
    if out.numel() == 0:
        return out
    kernel = (_silu_mul_lut_int64_kernel if _needs_int64_indexing(rows, width, out.stride(0))
              else _silu_mul_lut_kernel)
    kernel[(triton.cdiv(rows * width, 8192),)](
        hidden, lut, out, rows * width, width, out.stride(0), BLOCK=8192, num_warps=8,
        enable_fp_fusion=False)
    return out
