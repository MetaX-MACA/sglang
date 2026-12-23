"""QSA KV rows: signed INT8 payload, followed by one FP32 scale per 64 channels."""

import torch
import triton
import triton.language as tl

GROUP_SIZE = 64


def packed_head_dim(dim):
    if dim < GROUP_SIZE or dim & (dim - 1):
        raise ValueError(
            f"QSA INT8 head dimension must be a power of two >= {GROUP_SIZE}: {dim}"
        )
    return dim + dim // GROUP_SIZE * 4


@triton.jit
def _write_group(
    src,
    dst,
    token,
    head,
    slot,
    group,
    s0,
    s1,
    s2,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUP: tl.constexpr,
):
    channels = group * GROUP + tl.arange(0, GROUP)
    values = tl.load(src + token * s0 + head * s1 + channels * s2).to(tl.float32)
    peak = tl.max(tl.abs(values), axis=0)
    scale = tl.where(peak > 0, tl.div_rn(peak, 127.0), 1.0)
    scaled = tl.div_rn(values, scale)
    rounded = tl.where(scaled >= 0, scaled + 0.5, scaled - 0.5)
    row = dst + (slot.to(tl.int64) * HEADS + head) * WIDTH
    tl.store(row + channels, tl.maximum(-127.0, tl.minimum(127.0, rounded)).to(tl.int8))
    tl.store((row + DIM).to(tl.pointer_type(tl.float32)) + group, scale)


@triton.jit
def _scatter(
    k,
    v,
    dst_k,
    dst_v,
    loc,
    ks0,
    ks1,
    ks2,
    vs0,
    vs1,
    vs2,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUP: tl.constexpr,
):
    token, head, group = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    slot = tl.load(loc + token)
    _write_group(
        k, dst_k, token, head, slot, group, ks0, ks1, ks2, HEADS, DIM, WIDTH, GROUP
    )
    _write_group(
        v, dst_v, token, head, slot, group, vs0, vs1, vs2, HEADS, DIM, WIDTH, GROUP
    )


def scatter_int8_kv(k, v, dst_k, dst_v, loc):
    _, heads, dim = k.shape
    tokens = loc.numel()
    if tokens > k.shape[0] or tokens > v.shape[0]:
        raise ValueError("QSA INT8 write has fewer KV rows than destinations")
    if tokens:
        _scatter[(tokens, heads, dim // GROUP_SIZE)](
            k,
            v,
            dst_k,
            dst_v,
            loc,
            *k.stride(),
            *v.stride(),
            heads,
            dim,
            packed_head_dim(dim),
            GROUP_SIZE,
        )


@triton.jit
def _read_rows(
    src, row_offset, channels, valid, DIM: tl.constexpr, GROUP: tl.constexpr
):
    base = src + row_offset[:, None]
    payload = tl.load(base + channels[None, :], mask=valid[:, None], other=0)
    scales = (base + DIM).to(tl.pointer_type(tl.float32))
    scale = tl.load(scales + channels[None, :] // GROUP, mask=valid[:, None], other=0.0)
    return payload.to(tl.float32) * scale


@triton.jit
def _gather(
    k,
    v,
    slots,
    out_k,
    out_v,
    n_slots,
    pool_size,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUP: tl.constexpr,
    ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    head = tl.program_id(1)
    slot = tl.load(slots + rows, mask=rows < n_slots, other=-1).to(tl.int64)
    valid = (slot >= 0) & (slot < pool_size)
    src = (slot * HEADS + head) * WIDTH
    channels = tl.arange(0, DIM)
    dst = (rows.to(tl.int64) * HEADS + head)[:, None] * DIM + channels[None, :]
    tl.store(
        out_k + dst,
        _read_rows(k, src, channels, valid, DIM, GROUP),
        mask=(rows < n_slots)[:, None],
    )
    tl.store(
        out_v + dst,
        _read_rows(v, src, channels, valid, DIM, GROUP),
        mask=(rows < n_slots)[:, None],
    )


def gather_int8_kv(k, v, slots, dim):
    """Materialize only requested slots for the BF16 attention kernel; -1 is padding."""
    slots = slots.contiguous()
    heads = k.shape[1]
    shape = (slots.numel(), heads, dim)
    out_k = torch.empty(shape, dtype=torch.bfloat16, device=k.device)
    out_v = torch.empty_like(out_k)
    if slots.numel():
        _gather[(triton.cdiv(slots.numel(), 8), heads)](
            k,
            v,
            slots,
            out_k,
            out_v,
            slots.numel(),
            k.shape[0],
            heads,
            dim,
            packed_head_dim(dim),
            GROUP_SIZE,
            8,
        )
    return out_k, out_v
