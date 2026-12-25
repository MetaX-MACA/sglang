"""Device operations for eager single-request C600U Prefill."""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.dsv4 import dequant_k_cache as kv
from sglang.kernels.ops.attention.dsv4.kv_layout import DSV4KVCacheFormat, KVLayout
from sglang.srt.layers.attention.dsv4.v41_indexer.types import PrefillInputs
from sglang.srt.runtime_context import get_parallel


class SingleRequestInputs(PrefillInputs):
    """Indexer inputs for the validated single-request PCP8 shapes."""


def _single_extend(batch):
    return (
        batch.batch_size == 1
        and batch.forward_mode.is_extend_without_speculative()
        and batch.attn_cp_metadata is not None
        and get_parallel().attn_cp_size == 8
        and not torch.cuda.is_current_stream_capturing()
    )


def eligible(batch, local_rows):
    return local_rows in (800, 960, 1600) and _single_extend(batch)


def input_type(batch):
    lengths = batch.extend_seq_lens_cpu
    if (
        lengths is not None
        and len(lengths) == 1
        and lengths[0] in (6400, 7672, 7680, 12800)
        and _single_extend(batch)
    ):
        return SingleRequestInputs
    return PrefillInputs


@triton.jit
def _split_weight(weight, high, middle, low, size: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(weight + i, i < size, 0.0)
    hi = value.to(tl.bfloat16)
    residual = value - hi.to(tl.float32)
    mid = residual.to(tl.bfloat16)
    lo = (residual - mid.to(tl.float32)).to(tl.bfloat16)
    tl.store(high + i, hi, i < size)
    tl.store(middle + i, mid, i < size)
    tl.store(low + i, lo, i < size)


def split_weight(weight):
    parts = tuple(torch.empty_like(weight, dtype=torch.bfloat16) for _ in range(3))
    _split_weight[(triton.cdiv(weight.numel(), 512),)](
        weight, *parts, weight.numel(), 512, num_warps=4
    )
    return parts


@triton.jit
def _geometry(
    requests,
    request_index,
    positions,
    slots,
    starts,
    lengths,
    columns,
    rows,
    ROW_STRIDE: tl.constexpr,
    COL_STRIDE: tl.constexpr,
    POS_STRIDE: tl.constexpr,
    RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    rid = tl.load(request_index).to(tl.int64)
    token = tl.load(
        requests + rid * ROW_STRIDE + i * RATIO * COL_STRIDE, i < columns, 0
    ).to(tl.int64)
    position = tl.load(positions + i * POS_STRIDE, i < rows, 0).to(tl.int64)
    tl.store(slots + i, token // RATIO, i < columns)
    tl.store(starts + i, 0, i < rows)
    tl.store(lengths + i, ((position + 1) // RATIO).to(tl.int32), i < rows)


def geometry(requests, request_index, positions, columns, ratio):
    rows = positions.numel()
    slots = positions.new_empty((columns,), dtype=torch.int64)
    starts = positions.new_empty((rows,), dtype=torch.int32)
    lengths = torch.empty_like(starts)
    _geometry[(triton.cdiv(max(columns, rows), 128),)](
        requests,
        request_index,
        positions,
        slots,
        starts,
        lengths,
        columns,
        rows,
        *requests.stride(),
        positions.stride(0),
        ratio,
        128,
    )
    return slots, starts, lengths


@triton.jit
def _index_k(
    buffer,
    slots,
    payload,
    scales,
    count,
    PAGE: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(slots + i * SLOT_STRIDE, i < count, 0).to(tl.int64)
    page = slot // PAGE
    offset = slot % PAGE
    col = tl.arange(0, 128)
    data = tl.load(
        buffer + (page * PAGE_STRIDE + offset * 128)[:, None] + col[None, :],
        (i < count)[:, None],
        0,
    )
    tl.store(payload + i[:, None] * 128 + col[None, :], data, (i < count)[:, None])
    byte = tl.arange(0, 4)
    packed = tl.load(
        buffer
        + (page * PAGE_STRIDE + PAGE * 128 + offset * 4)[:, None]
        + byte[None, :],
        (i < count)[:, None],
        0,
    )
    tl.store(scales + i[:, None] * 4 + byte[None, :], packed, (i < count)[:, None])


def gather_index(pool, inputs, data):
    if not isinstance(inputs, SingleRequestInputs) or not data.kind.is_int8:
        return pool.get_low_ratio_index_k_fp4(inputs.layer_id, data.k_slots)
    slots = data.k_slots
    page = pool.get_index_k_page_size(inputs.compress_ratio)
    buf = pool.get_index_k_with_scale_buffer(inputs.layer_id)
    if (
        buf.ndim != 2
        or buf.element_size() != 1
        or buf.stride(1) != 1
        or buf.shape[1] < 132 * page
    ):
        return pool.get_low_ratio_index_k_fp4(inputs.layer_id, slots)
    n = slots.numel()
    payload, scales = buf.new_empty((n, 128)), buf.new_empty((n, 4))
    if n:
        block = 16 if n < 64000 else 32
        _index_k[(triton.cdiv(n, block),)](
            buf,
            slots,
            payload,
            scales,
            n,
            page,
            buf.stride(0),
            slots.stride(0),
            block,
            num_warps=4,
        )
    return payload, scales.view(torch.float32).reshape(-1)


def read_paged(storage, slots, *, page_size, out, layout):
    """Read an aligned V4 FP8 cache directly into the native BF16 workspace."""
    if (
        KVLayout.parse(layout) is KVLayout.V4
        and out.dtype == torch.bfloat16
        and out.is_contiguous()
        and slots.is_contiguous()
        and storage.is_contiguous()
        and storage.ndim == 2
        and storage.dtype in (torch.uint8, kv.fp8_dtype)
        and storage.shape[1] >= page_size * (576 + 8)
        and page_size in (128, 256)
        and out.shape == (slots.numel(), 1, 512)
    ):
        from .vector_read import read

        if slots.numel():
            read(storage, slots, page_size, out, 16, 4)
        return
    return kv.dequantize_k_cache_paged_dsv4(
        storage, slots, page_size=page_size, out=out, layout=layout
    )
