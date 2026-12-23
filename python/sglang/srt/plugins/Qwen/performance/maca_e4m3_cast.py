"""
MC3-17873: MACA cast and fused KV division from the final Gerrit revision.

Fuse in-place BF16 division by a CUDA FP32 scalar with the MACA
E4M3 cast. Match ATen rounding and retain its writeback and version
counter behavior. Keep separate ATen division for overlapping
inputs, compilation, and unsupported operands.

Verified all BF16 bit patterns for 44 scalar values, including
special values, and 36 FA3 cases in eager and CUDA Graph execution.
"""
from functools import cache

import torch
import triton
import triton.language as tl


@triton.jit
def _cast_bf16_e4m3(
    src, dst, divisor, width, stride, DIVIDE: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    tiles_per_row = tl.cdiv(width, BLOCK)
    row = pid // tiles_per_row
    col = (pid % tiles_per_row) * BLOCK + tl.arange(0, BLOCK)
    mask = col < width
    src_offset = row * stride + col
    x = tl.load(src + src_offset, mask=mask, other=0)
    if DIVIDE:
        # TensorIterator uses BF16 for a dimensioned BF16 tensor divided by a
        # zero-dimensional FP32 tensor. Round the quotient before the FP8 cast.
        scale = tl.load(divisor).to(tl.bfloat16).to(tl.float32)
        x = tl.div_rn(x.to(tl.float32), scale).to(tl.bfloat16)
        tl.store(src + src_offset, x, mask)
    y = x.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    # The MACA instruction canonicalizes negative NaNs to positive NaNs.
    # Retain the BF16 sign for bitwise equivalence with Tensor.to.
    bits = x.to(tl.uint16, bitcast=True)
    y = tl.where(bits > 0xFF80, 0xFF, y).to(tl.uint8)
    tl.store(dst + row * width + col, y, mask)


@cache
def _supports_native_cast(device: torch.device) -> bool:
    # MACA SDKs report xcore1600 under several capability numbers.
    return torch.cuda.get_device_capability(device) in ((8, 7), (8, 8), (8, 9))


def _row_layout(x: torch.Tensor) -> tuple[int, int, int] | None:
    if x.is_contiguous():
        return 1, x.numel(), x.numel()
    width = 1
    for size, dim_stride in zip(reversed(x.shape[1:]), reversed(x.stride()[1:])):
        if size != 1 and dim_stride != width:
            return None
        width *= size
    return x.shape[0], width, x.stride(0)


def _can_fuse_div(
    x: torch.Tensor, divisor: float | torch.Tensor, layout: tuple[int, int, int]
) -> bool:
    rows, width, stride = layout
    return (
        isinstance(divisor, torch.Tensor)
        and divisor.ndim == 0
        and divisor.dtype == torch.float32
        and divisor.device == x.device
        and not divisor.is_neg()
        and x.ndim > 0
        and (rows <= 1 or stride >= width)
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and (not x.is_inference() or torch.is_inference_mode_enabled())
        and not torch._C._is_alias_of(x, divisor)
    )


def maca_bf16_to_e4m3(
    x: torch.Tensor, *, divisor: float | torch.Tensor | None = None
) -> torch.Tensor:
    """Cast BF16 tensors on MACA, optionally applying an in-place KV division."""
    layout = None
    if (
        x.dtype == torch.bfloat16
        and x.is_cuda
        and not x.is_neg()
        and x.numel() > 0
        and _supports_native_cast(x.device)
    ):
        layout = _row_layout(x)
    if layout is None:
        if divisor is not None:
            x.div_(divisor)
        return x.to(torch.float8_e4m3fn)

    if divisor is not None and not _can_fuse_div(x, divisor, layout):
        x.div_(divisor)
        divisor = None
    rows, width, stride = layout
    out = torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn)
    block = 2048
    _cast_bf16_e4m3[(rows * triton.cdiv(width, block),)](
        x,
        out.view(torch.uint8),
        divisor,
        width,
        stride,
        DIVIDE=divisor is not None,
        BLOCK=block,
    )
    if divisor is not None:
        torch.autograd.graph.increment_version(x)
    return out


def _kv_slices_overlap(k: torch.Tensor, v: torch.Tensor) -> bool:
    if not torch._C._is_alias_of(k, v):
        return False
    if k.dtype != v.dtype:
        return True
    if k.storage_offset() > v.storage_offset():
        k, v = v, k
    k_layout, v_layout = _row_layout(k), _row_layout(v)
    if k_layout is None or v_layout is None:
        return True
    k_rows, k_width, k_stride = k_layout
    v_rows, v_width, v_stride = v_layout
    offset = v.storage_offset() - k.storage_offset()
    if offset >= (k_rows - 1) * k_stride + k_width:
        return False
    # Two QKV slices can share storage but write disjoint spans of each row.
    return not (
        k_rows == v_rows
        and k_stride == v_stride
        and offset >= k_width
        and offset + v_width <= k_stride
    )


def maca_kv_to_e4m3(
    k: torch.Tensor,
    v: torch.Tensor,
    k_scale: float | torch.Tensor | None,
    v_scale: float | torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (k_scale is not None or v_scale is not None) and (
        torch.compiler.is_compiling() or _kv_slices_overlap(k, v)
    ):
        # Keep ATen's in-place ops for functionalization and overlapping inputs.
        if k_scale is not None:
            k.div_(k_scale)
        if v_scale is not None:
            v.div_(v_scale)
        k_scale = v_scale = None
    return (
        maca_bf16_to_e4m3(k, divisor=k_scale),
        maca_bf16_to_e4m3(v, divisor=v_scale),
    )
