# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""Fused pair pooling and state-ring updates for DSV4.1 ratio-2 compression."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _low_ratio_plans_kernel(
    LENS,
    OUT_LOC,
    PLAN32,
    PLAN16,
    rows,
):
    row = tl.program_id(0)
    if row >= rows:
        return

    length = tl.load(LENS + row).to(tl.int32)
    out_loc = tl.load(OUT_LOC + row)
    word = tl.arange(0, 4)

    # ratio 1: every non-padding token with a cache write is valid.
    valid1 = out_loc != 0
    base = row.to(tl.int64) * 4
    tl.store(
        PLAN32 + base + word,
        tl.where(word == 0, tl.where(valid1, length, -1), 0),
    )
    base16 = row.to(tl.int64) * 8
    halfword = tl.arange(0, 8)
    tl.store(PLAN16 + base16 + halfword, 0, mask=halfword >= 2)
    tl.store(PLAN16 + base16 + 2, row.to(tl.int16))

    # ratio 2: the token completes a pair only at an even sequence length.
    valid2 = valid1 & ((length & 1) == 0)
    base = (rows + row).to(tl.int64) * 4
    tl.store(
        PLAN32 + base + word,
        tl.where(word == 0, tl.where(valid2, length, -1), 0),
    )
    base16 = (rows + row).to(tl.int64) * 8
    tl.store(PLAN16 + base16 + halfword, 0, mask=halfword >= 2)
    tl.store(PLAN16 + base16 + 2, row.to(tl.int16))


def build_low_ratio_plans(
    seq_lens: torch.Tensor, raw_out_loc: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the ratio-1/2 int8 compressor plans in one launch.

    Each plan is ``[tokens, 16]`` uint8. INT32 word 0 holds the sequence length,
    or -1 when this token does not complete a compressed group. INT16 halfword 2
    holds the token row, exactly matching ``_make_low_ratio_plan``.
    """
    if seq_lens.ndim != 1:
        raise ValueError(f"seq_lens must be 1-D, got {tuple(seq_lens.shape)}")
    if raw_out_loc.ndim != 1:
        raise ValueError(f"raw_out_loc must be 1-D, got {tuple(raw_out_loc.shape)}")
    rows = raw_out_loc.numel()
    if rows > seq_lens.numel():
        raise ValueError(
            f"raw_out_loc has {rows} rows but seq_lens only {seq_lens.numel()}"
        )
    if rows == 0:
        empty = torch.empty((0, 16), dtype=torch.uint8, device=seq_lens.device)
        return empty, empty

    plans32 = torch.empty((2, rows, 4), dtype=torch.int32, device=seq_lens.device)
    plans16 = plans32.view(torch.int16).view(2, rows, 8)
    _low_ratio_plans_kernel[(rows,)](
        seq_lens,
        raw_out_loc,
        plans32,
        plans16,
        rows,
        num_warps=1,
    )
    plans = plans32.view(torch.uint8).view(2, rows, 16)
    return plans[0], plans[1]


@triton.jit
def _c2_decode_aux_kernel(
    POS,
    OUT_LOC,
    GROUP_POS,
    SLOTS,
    rows,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = row < rows
    pos = tl.load(POS + row, mask=mask, other=0)
    out_loc = tl.load(OUT_LOC + row, mask=mask, other=0)
    tl.store(GROUP_POS + row, pos & -2, mask=mask)
    tl.store(SLOTS + row, tl.maximum(out_loc, 0), mask=mask)


def build_c2_decode_aux(
    pos: torch.Tensor, out_loc: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the ratio-2 group position and store slot once per model step."""
    if pos.ndim != 1 or out_loc.ndim != 1:
        raise ValueError(f"pos/out_loc must be 1-D, got {pos.shape}, {out_loc.shape}")
    if pos.shape != out_loc.shape:
        raise ValueError(f"pos/out_loc shape mismatch: {pos.shape} vs {out_loc.shape}")
    rows = pos.numel()
    group_pos = torch.empty_like(pos)
    slots = torch.empty_like(out_loc)
    if rows == 0:
        return group_pos, slots

    block = 256
    _c2_decode_aux_kernel[(triton.cdiv(rows, block),)](
        pos,
        out_loc,
        group_pos,
        slots,
        rows,
        BLOCK=block,
        num_warps=4,
    )
    return group_pos, slots


@triton.jit
def _pair_pool_kernel(
    KV,
    SCORE,
    REQ,
    POS,
    PAD,
    STATE,
    OUT,
    rows,
    ring_size,
    state_rows,
    state_stride,
    kv_stride,
    score_stride,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= rows:
        return

    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    kv = tl.load(
        KV + row.to(tl.int64) * kv_stride + offs, mask=mask, other=0.0
    )
    score = tl.load(
        SCORE + row.to(tl.int64) * score_stride + offs, mask=mask, other=0.0
    )

    req = tl.load(REQ + row)
    pos = tl.load(POS + row)
    pad = tl.load(PAD + row)

    in_batch = row > 0
    if row > 0:
        prev_pad = tl.load(PAD + row - 1)
        prev_req = tl.load(REQ + row - 1)
        prev_pos = tl.load(POS + row - 1)
        in_batch = (
            (req == prev_req)
            & (pos == prev_pos + 1)
            & (~pad)
            & (~prev_pad)
        )

    if in_batch:
        partner_kv = tl.load(
            KV + (row - 1).to(tl.int64) * kv_stride + offs,
            mask=mask,
            other=0.0,
        )
        partner_score = tl.load(
            SCORE + (row - 1).to(tl.int64) * score_stride + offs,
            mask=mask,
            other=0.0,
        )
    else:
        read_pos = pos - 1
        if pad | (read_pos < 0):
            state_row = (state_rows - 1).to(tl.int64)
        else:
            state_row = (req * ring_size + read_pos % ring_size).to(tl.int64)
        state_base = state_row.to(tl.int64) * state_stride
        partner_kv = tl.load(STATE + state_base + offs, mask=mask, other=0.0)
        partner_score = tl.load(
            STATE + state_base + D + offs, mask=mask, other=0.0
        )

    # Match softmax(dim=1) over the two pair rows in fp32.
    pair_max = tl.maximum(score, partner_score)
    current_weight = tl.exp(score - pair_max)
    partner_weight = tl.exp(partner_score - pair_max)
    denom = current_weight + partner_weight
    pooled = (
        kv * current_weight + partner_kv * partner_weight
    ) / denom
    tl.store(OUT + row.to(tl.int64) * D + offs, pooled, mask=mask)


@triton.jit
def _state_write_kernel(
    KV,
    SCORE,
    REQ,
    POS,
    PAD,
    STATE,
    rows,
    ring_size,
    state_rows,
    state_stride,
    kv_stride,
    score_stride,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= rows:
        return

    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    pad = tl.load(PAD + row)
    keep = ~pad

    # Keep at most the last ring_size rows of one request. Older rows left in a
    # long chunk would alias the same ring slot after the newest one is written.
    if row + ring_size < rows:
        req = tl.load(REQ + row)
        next_req = tl.load(REQ + row + ring_size)
        next_pad = tl.load(PAD + row + ring_size)
        keep = keep & ((req != next_req) | next_pad)

    if keep:
        req = tl.load(REQ + row)
        pos = tl.load(POS + row)
        state_row = req * ring_size + pos % ring_size
        state_base = state_row.to(tl.int64) * state_stride
        kv = tl.load(
            KV + row.to(tl.int64) * kv_stride + offs, mask=mask, other=0.0
        )
        score = tl.load(
            SCORE + row.to(tl.int64) * score_stride + offs,
            mask=mask,
            other=0.0,
        )
        tl.store(STATE + state_base + offs, kv, mask=mask)
        tl.store(STATE + state_base + D + offs, score, mask=mask)

    # Invalid/padded reads address the empty sentinel row. Clear it after the
    # partner kernel has consumed it.
    if row == 0:
        sentinel = (state_rows - 1).to(tl.int64) * state_stride
        tl.store(STATE + sentinel + offs, 0.0, mask=mask)
        tl.store(STATE + sentinel + D + offs, -float("inf"), mask=mask)


def pool_pairs_with_state(
    kv: torch.Tensor,
    score: torch.Tensor,
    req: torch.Tensor,
    pos: torch.Tensor,
    pad: torch.Tensor,
    state: torch.Tensor,
    ring_size: int,
) -> torch.Tensor:
    """Pool adjacent ratio-2 rows and commit them back to the state ring.

    This is equivalent to the previous Torch sequence:

      read_pos = (pos - 1).masked_fill(pad, -1)
      carried = state[translate(req, read_pos)]
      in_batch = (req[1:] == req[:-1]) & ...
      partner = where(in_batch, roll(kv, 1), carried)
      pooled = pool_pairs(stack(...))
      state[translate(req, write_pos)] = current

    The read/pool and write are separate launches because every row must read
    the old state before any row updates it.
    """
    if kv.shape != score.shape:
        raise ValueError(f"kv/score shape mismatch: {kv.shape} vs {score.shape}")
    if kv.ndim != 2:
        raise ValueError(f"kv/score must be 2-D, got {kv.shape}")
    rows, dim = kv.shape
    if rows == 0:
        return kv.new_empty((0, dim))
    if kv.stride(1) != 1 or score.stride(1) != 1:
        raise ValueError(
            "kv/score must have a contiguous last dimension, got "
            f"{kv.stride()} and {score.stride()}"
        )
    if state.ndim != 2 or state.shape[1] != 2 * dim:
        raise ValueError(
            f"state must be [rows, {2 * dim}], got {tuple(state.shape)}"
        )
    state_rows = state.shape[0]
    if state_rows < 2:
        raise ValueError("state must contain data rows and the invalid sentinel row")

    req = req.contiguous()
    pos = pos.contiguous()
    pad = pad.contiguous()
    pooled = torch.empty((rows, dim), dtype=kv.dtype, device=kv.device)
    block_d = triton.next_power_of_2(dim)
    grid = (rows,)
    common = dict(
        rows=rows,
        ring_size=ring_size,
        state_rows=state_rows,
        state_stride=state.stride(0),
        kv_stride=kv.stride(0),
        score_stride=score.stride(0),
        D=dim,
        BLOCK_D=block_d,
        num_warps=min(8, max(1, block_d // 64)),
    )
    _pair_pool_kernel[grid](
        kv,
        score,
        req,
        pos,
        pad,
        state,
        pooled,
        **common,
    )
    _state_write_kernel[grid](
        kv,
        score,
        req,
        pos,
        pad,
        state,
        **common,
    )
    return pooled
