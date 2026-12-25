import torch
import triton
import triton.language as tl
from . import warm_prefill


@triton.jit
def _rows(
    fp8,
    raw,
    rope,
    slots,
    out,
    count,
    stride,
    page: tl.constexpr,
    page_bytes: tl.constexpr,
    group: tl.constexpr,
):
    row = tl.program_id(0) * group + tl.arange(0, group)
    ix = tl.load(slots + row, row < count, other=0).to(tl.int64)
    base = (ix // page) * page_bytes
    offset = ix % page
    col = tl.arange(0, 512)
    payload = base + offset * 576
    scale_start = base + page * 576 + offset * 8
    bits = tl.load(
        raw + payload[:, None] + col[None, :],
        (row[:, None] < count) & (col[None, :] < 448),
        other=0,
    )
    value = bits.to(fp8.dtype.element_ty, bitcast=True)
    exponent = tl.load(
        raw + scale_start[:, None] + col[None, :] // 64,
        (row[:, None] < count) & (col[None, :] < 448),
        other=127,
    ).to(tl.int32)
    dest = out + row[:, None].to(tl.int64) * stride
    dequant = value.to(tl.float32) * tl.exp2((exponent - 127).to(tl.float32))
    rounded = dequant.to(tl.bfloat16).to(tl.uint16, bitcast=True)
    # The vector FP8 conversion drops the sign of zero. Scale byte 255 yields
    # infinity, for which the original kernel emits NaN on multiplication by zero.
    rounded = tl.where((bits == 128) & (exponent != 255), 0x8000, rounded).to(tl.uint16)
    tl.store(
        dest + col[None, :],
        rounded.to(tl.bfloat16, bitcast=True),
        (row[:, None] < count) & (col[None, :] < 448),
    )
    j = tl.arange(0, 64)
    tail = tl.load(
        rope + (payload[:, None] + 448) // 2 + j[None, :], row[:, None] < count, other=0
    )
    tl.store(dest + 448 + j[None, :], tail, row[:, None] < count)


def read(storage, slots, page, out, group, warps):
    raw = storage.view(torch.uint8)
    _rows[(triton.cdiv(len(slots), group),)](
        raw.view(warm_prefill.kv.fp8_dtype),
        raw,
        raw.view(torch.bfloat16),
        slots,
        out,
        len(slots),
        out.stride(0),
        page,
        raw.shape[-1],
        group,
        num_warps=warps,
    )
