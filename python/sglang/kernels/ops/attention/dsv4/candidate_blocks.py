# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Candidate blocks of the two-level indexer: a source keeps whole blocks of
``block_size`` compressed positions, its newest block always, and a consumer
selects among them. Block counts, block keys, the block top-k (JIT / torch), and
the torch top-k among chosen blocks."""

from typing import Optional, Union

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

from sglang.srt.environ import envs

from .candidate_table import CANDIDATE_BLOCK_SIZE
from .topk import plan_topk_v2, topk_transform_paged_v2
from .utils import make_name


@triton.jit
def _candidate_maxima_kernel(
    SCORES,
    LENS,
    OUT,
    WIDTH: tl.constexpr,
    NBLOCKS: tl.constexpr,
    SCORE_ROW: tl.constexpr,
    LENS_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    blocks = tl.program_id(1) * TILE + tl.arange(0, TILE)
    offsets = tl.arange(0, BLOCK_SIZE)
    columns = blocks[:, None] * BLOCK_SIZE + offsets[None, :]
    length = tl.load(LENS + row * LENS_STRIDE)
    values = tl.load(
        SCORES + row.to(tl.int64) * SCORE_ROW + columns,
        mask=(columns < WIDTH) & (columns < length),
        other=-float("inf"),
    )
    maxima = tl.max(values, axis=1)
    maxima = tl.where(blocks == (length - 1) // BLOCK_SIZE, float("inf"), maxima)
    # Empty rows have no newest block (Triton // truncates negative integers).
    maxima = tl.where(length > 0, maxima, -float("inf"))
    tl.store(OUT + row.to(tl.int64) * NBLOCKS + blocks, maxima, blocks < NBLOCKS)


@triton.jit
def _publish_candidate_keep_kernel(
    INDICES,
    VALUES,
    IDS,
    KEEP,
    K: tl.constexpr,
    NBLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    idx = tl.load(INDICES + row * K + col, col < K, other=0)
    value = tl.load(VALUES + row * K + col, col < K, other=-float("inf"))
    valid = (col < K) & (value > -float("inf"))
    tl.store(IDS + row * K + col, tl.where(valid, idx, -1).to(tl.int32), col < K)
    tl.store(KEEP + row * NBLOCKS + idx, True, valid)


def select_candidate_block_mask(
    scores: torch.Tensor, lens: torch.Tensor, topk_blocks: int, block_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select blocks and publish one bool per block, without a position mask."""
    assert scores.ndim == 2 and scores.stride(1) == 1
    assert block_size > 0 and (block_size & (block_size - 1)) == 0
    rows, width = scores.shape
    nblocks = triton.cdiv(width, block_size)
    maxima = scores.new_empty((rows, nblocks))
    if rows and nblocks:
        _candidate_maxima_kernel[(rows, triton.cdiv(nblocks, 128))](
            scores,
            lens,
            maxima,
            width,
            nblocks,
            scores.stride(0),
            lens.stride(0),
            block_size,
            128,
            num_warps=4,
        )
    top = maxima.topk(min(topk_blocks, nblocks), dim=-1)
    ids = torch.empty_like(top.indices, dtype=torch.int32)
    keep = torch.zeros((rows, nblocks), dtype=torch.bool, device=scores.device)
    k = ids.shape[1]
    if rows and k:
        _publish_candidate_keep_kernel[(rows,)](
            top.indices,
            top.values,
            ids,
            keep,
            k,
            nblocks,
            triton.next_power_of_2(k),
            num_warps=4,
        )
    return ids, keep


@triton.jit
def _mask_candidate_scores_kernel(
    SCORES,
    KEEP,
    LENS,
    WIDTH: tl.constexpr,
    SCORE_ROW: tl.constexpr,
    KEEP_ROW: tl.constexpr,
    LENS_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    length = tl.load(LENS + row * LENS_STRIDE)
    active = (col < WIDTH) & (col < length)
    keep = tl.load(KEEP + row * KEEP_ROW + col // BLOCK_SIZE, active, other=True)
    # Retained logits are never read or rewritten. The native top-k ignores
    # positions beyond length, so those also need no writes.
    tl.store(SCORES + row * SCORE_ROW + col, -float("inf"), active & ~keep)


def mask_candidate_scores_(
    scores: torch.Tensor, keep: torch.Tensor, lens: torch.Tensor, block_size: int
) -> None:
    """Mask excluded blocks in place, with no score reads or full-sized copy."""
    rows, width = scores.shape
    assert scores.stride(1) == keep.stride(1) == 1
    assert keep.shape[0] == rows and keep.shape[1] >= triton.cdiv(width, block_size)
    if rows and width:
        _mask_candidate_scores_kernel[(rows, triton.cdiv(width, 1024))](
            scores,
            keep,
            lens,
            width,
            scores.stride(0),
            keep.stride(0),
            lens.stride(0),
            block_size,
            1024,
            num_warps=4,
        )


@triton.jit
def _candidate_row_lens_kernel(
    LENS,
    NBLOCKS,
    VALID,
    ROWS,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    rows = tl.program_id(0) * TILE + tl.arange(0, TILE)
    mask = rows < ROWS
    if USE_PDL:
        tl.extra.cuda.gdc_wait()  # LENS is the previous kernel's output
    length = tl.load(LENS + rows, mask, 0).to(tl.int32)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    nblocks = (length + (BLOCK - 1)) // BLOCK
    kept = tl.minimum(nblocks, TOPK)
    # the kept blocks laid out back to back, the newest one possibly partial
    valid = BLOCK * (kept - 1) + (length - 1) % BLOCK + 1
    valid = tl.where(length > 0, valid, 0)
    tl.store(NBLOCKS + rows, nblocks, mask)
    tl.store(VALID + rows, valid, mask)


def candidate_row_lens(
    seq_lens: torch.Tensor, topk_blocks: int, block_size: int = 8
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per row: its number of blocks ``ceil(seq_len / block_size)`` and the
    length of its sparse logits row once the ``min(topk_blocks, blocks)`` kept
    blocks are laid out back to back (the newest block possibly partial):
    ``block_size * (kept - 1) + (seq_len - 1) % block_size + 1``. Both int32
    ``[rows]``; a zero-length row gets 0 for both."""
    assert seq_lens.dim() == 1 and seq_lens.is_contiguous()
    rows = seq_lens.numel()
    nblocks = torch.empty(rows, dtype=torch.int32, device=seq_lens.device)
    valid = torch.empty_like(nblocks)
    tile = 256
    use_pdl = is_arch_support_pdl()
    pdl_kwargs = {"launch_pdl": True} if use_pdl else {}
    _candidate_row_lens_kernel[(triton.cdiv(rows, tile),)](
        seq_lens,
        nblocks,
        valid,
        rows,
        topk_blocks,
        block_size,
        tile,
        use_pdl,
        num_warps=4,
        **pdl_kwargs,
    )
    return nblocks, valid


@cache_once
def _jit_block_amax_module():
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        make_name("block_amax"),
        *args,
        cuda_files=["deepseek_v4/block_amax.cuh"],
        cuda_wrappers=[("amax8_varlen", f"BlockAmaxKernel<{args}>::amax8_varlen")],
    )


def amax8_varlen(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    topk: int = 0,
    *,
    max_seqlen: int = 0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Level-one keys of the two-level indexer: ``out[b, i]`` is the max of
    ``scores[b, 8 i : 8 i + 8]`` for ``i < ceil(seq_lens[b] / 8)``, the last of
    them ``+inf`` (the newest block is always selected), nothing written past
    that count. Rows with at most ``topk`` blocks are skipped (every block is
    selected anyway); ``topk=0`` never skips. ``out`` is allocated as
    ``[rows, ceil(max_seqlen / 8)]`` when not given, ``max_seqlen`` defaulting to
    the width of ``scores``; every ``seq_lens[b]`` must fit in ``8 * out.shape[1]``.
    fp32 only for now; ``scores`` rows must be 32-byte aligned (stride a multiple
    of 8). Returns ``out``.
    """
    if out is None:
        num_tokens, max_len = scores.shape
        if max_seqlen == 0:
            max_seqlen = max_len
        out = scores.new_empty(num_tokens, (max_seqlen + 7) // 8)
    _jit_block_amax_module().amax8_varlen(scores, seq_lens, out, topk)
    return out


def amax_topk_blocks(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    nblocks: torch.Tensor,
    topk_blocks: int,
    max_seq_len: Optional[int] = None,
) -> torch.Tensor:
    """Per row the ``topk_blocks`` blocks of 8 positions with the largest block
    maximum among its first ``seq_lens[b]`` positions, the newest block always
    included: block ids in no particular order, ``-1`` past the row's count.
    ``nblocks`` is ``ceil(seq_lens / 8)`` as int32."""
    rows = logits.shape[0]
    block = CANDIDATE_BLOCK_SIZE
    if max_seq_len is None:
        max_seq_len = logits.shape[1]
    # NOTE: plan cannot be the previous kernel of topk_transform_paged_v2
    plan = plan_topk_v2(nblocks)
    # block maxima, the newest block +inf; the top-k reads each row up to nblocks
    # only, so nothing past a row's keys is initialised (v2 needs stride % 4 == 0)
    keys = logits.new_empty(rows, -(-max_seq_len // (4 * block)) * 4)
    amax8_varlen(logits, seq_lens, out=keys)
    blocks = torch.empty(rows, topk_blocks, dtype=torch.int32, device=logits.device)
    topk_transform_paged_v2(keys, nblocks, None, blocks, 1, plan)
    return blocks


@triton.jit
def _block_ids_maxima(
    X, LENS, OUT,
    WIDTH, NB,
    XR, XC, OR,
    SCALAR_LENS: tl.constexpr, LENGTH,
    BS: tl.constexpr, REDUCE: tl.constexpr, TILE: tl.constexpr,
):
    row = tl.program_id(0)
    b = tl.program_id(1) * TILE + tl.arange(0, TILE)
    off = tl.arange(0, REDUCE)
    col = b[:, None] * BS + off[None, :]
    if SCALAR_LENS:
        length = LENGTH
    else:
        length = tl.load(LENS + row)
    v = tl.load(X + row * XR + col * XC,
                (b[:, None] < NB) & (off[None, :] < BS)
                & (col < WIDTH) & (col < length), -float("inf"))
    v = tl.where(v == v, v, -float("inf"))
    maximum = tl.max(v, 1)
    maximum = tl.where((length > 0) & (b == (length - 1) // BS),
                       float("inf"), maximum)
    tl.store(OUT + row * OR + b, maximum, b < NB)


@triton.jit
def _block_ids_store(I, V, OUT, IR, VR,
                     K, NB, TILE: tl.constexpr):
    row = tl.program_id(0)
    j = tl.program_id(1) * TILE + tl.arange(0, TILE)
    idx = tl.load(I + row * IR + j, j < K, -1)
    value = tl.load(V + row * VR + j, j < K, -float("inf"))
    valid = (idx >= 0) & (idx < NB) & (value > -float("inf"))
    tl.store(OUT + row * K + j, tl.where(valid, idx, -1), j < K)


def select_candidate_block_ids(
    logits: torch.Tensor,
    compress_lens: Union[torch.Tensor, int],
    topk_blocks: int,
    block_size: int,
) -> torch.Tensor:
    """Fused block maxima/mask, installed DeepSelect, fused int32 output."""
    if not envs.MX_ENABLE_FUSE_CANDIDATE_BLOCKS.get():
        return _select_candidate_block_ids_torch(
            logits, compress_lens, topk_blocks, block_size,
        )
    import deep_select

    rows, width = logits.shape
    nb = triton.cdiv(width, block_size)
    k = min(topk_blocks, nb)
    out = torch.empty((rows, k), device=logits.device, dtype=torch.int32)
    if rows == 0 or k == 0:
        return out
    scalar = isinstance(compress_lens, int)
    lens = logits if scalar else compress_lens.reshape(-1).contiguous()
    if not scalar:
        if lens.numel() == 1:
            lens = lens.expand(rows).contiguous()
        elif lens.numel() != rows:
            raise ValueError("compress_lens must contain one length per row")
    alignment = deep_select.get_stride_requirement()[0]
    stride = triton.cdiv(nb * logits.element_size(), alignment) * alignment
    keys = torch.empty((rows, stride // logits.element_size()),
                       device=logits.device, dtype=logits.dtype)[:, :nb]
    _block_ids_maxima[(rows, triton.cdiv(nb, 32))](
        logits, lens, keys, width, nb, *logits.stride(), keys.stride(0),
        scalar, compress_lens if scalar else 0,
        block_size, triton.next_power_of_2(block_size), 32,
    )
    if k <= 4096:
        values, indices = deep_select.topk(
            keys, k, indices_type=torch.int32,
            sorted_index=False, return_value=True,
        )
    else:
        values, indices = keys.topk(k, dim=-1, sorted=False)
    _block_ids_store[(rows, triton.cdiv(k, 256))](
        indices, values, out, indices.stride(0), values.stride(0), k, nb, 256,
    )
    return out


def _select_candidate_block_ids_torch(
    logits: torch.Tensor,
    compress_lens: Union[torch.Tensor, int],
    topk_blocks: int,
    block_size: int,
) -> torch.Tensor:
    """Per row the ids of the ``topk_blocks`` blocks with the largest score, the
    block of position ``compress_lens - 1`` always kept: int32
    ``[rows, min(topk_blocks, blocks)]``, unordered, ``-1`` past the finite blocks.
    ``logits`` must be ``-inf`` past each row's causal length."""
    width = logits.size(-1)
    padding = -width % block_size
    scores = F.pad(logits, (0, padding), value=-torch.inf) if padding else logits
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(
        torch.arange(num_blocks, device=logits.device) == last, torch.inf
    )
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    return top.indices.to(torch.int32).masked_fill_(~(top.values > -torch.inf), -1)


@triton.jit
def _gather_candidate_scores(
    SCORES, LENS, BLOCKS, OUT,
    SR, SC, LS,
    BR, BC, OR,
    WIDTH, N, BS: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    j = tl.program_id(1) * TILE + tl.arange(0, TILE)
    block = tl.load(BLOCKS + row * BR + (j // BS) * BC, j < N * BS, -1)
    pos = block * BS + j % BS
    length = tl.load(LENS + row * LS)
    valid = (j < N * BS) & (block >= 0) & (pos < WIDTH) & (pos < length)
    value = tl.load(SCORES + row * SR + pos * SC, valid, -float("inf"))
    # Filter NaNs in registers; no extra launch or global-memory pass.
    value = tl.where(value == value, value, -float("inf"))
    tl.store(OUT + row * OR + j, value, j < N * BS)


@triton.jit
def _map_candidate_indices(
    INDICES, VALUES, BLOCKS, OUT,
    IR, VR, BR, BC,
    K, KEFF, BS: tl.constexpr,
    N, TILE: tl.constexpr,
):
    row = tl.program_id(0)
    j = tl.program_id(1) * TILE + tl.arange(0, TILE)
    idx = tl.load(INDICES + row * IR + j, j < KEFF, 0)
    value = tl.load(VALUES + row * VR + j, j < KEFF, -float("inf"))
    valid = (j < KEFF) & (idx >= 0) & (idx < N * BS)
    valid &= (value == value) & (value != -float("inf"))
    safe_idx = tl.where(valid, idx, 0)
    block = tl.load(BLOCKS + row * BR + (safe_idx // BS) * BC, valid, -1)
    pos = block.to(tl.int64) * BS + idx % BS
    pos = tl.where(valid & (block >= 0), pos, -1)
    tl.store(OUT + row * K + j, pos, j < K)


def topk_among_blocks(
    scores: torch.Tensor,
    lens: torch.Tensor,
    blocks: torch.Tensor,
    k: int,
    block_size: int,
) -> torch.Tensor:
    """Select positions using fused gather/mapping when enabled."""
    rows, width = scores.shape
    n = blocks.shape[1]
    if not envs.MX_ENABLE_FUSE_CANDIDATE_BLOCKS.get():
        return _topk_among_blocks_torch(scores, lens, blocks, k, block_size)
    if rows == 0 or width == 0 or n == 0 or k == 0:
        return torch.full((rows, k), -1, dtype=torch.int64, device=scores.device)
    # Align row strides for DeepSelect without increasing the logical width.
    candidate_width = n * block_size
    import deep_select

    alignment = deep_select.get_stride_requirement()[0] // scores.element_size()
    stride = triton.cdiv(candidate_width, alignment) * alignment
    flat = torch.empty((rows, stride), dtype=scores.dtype, device=scores.device)
    flat = flat[:, :candidate_width]
    _gather_candidate_scores[(rows, triton.cdiv(candidate_width, 256))](
        scores, lens, blocks, flat,
        *scores.stride(), lens.stride(0), *blocks.stride(), flat.stride(0),
        width, n, block_size, 256,
    )
    keff = min(k, candidate_width)
    if keff <= 4096:
        values, indices = deep_select.topk(
            flat, keff, indices_type=torch.int32,
            sorted_index=False, return_value=True,
        )
    else:
        values, indices = flat.topk(keff, dim=-1, sorted=False)
    out = torch.empty((rows, k), dtype=torch.int64, device=scores.device)
    _map_candidate_indices[(rows, triton.cdiv(k, 256))](
        indices, values, blocks, out,
        indices.stride(0), values.stride(0), *blocks.stride(),
        k, keff, block_size, n, 256,
    )
    return out


def _topk_among_blocks_torch(
    scores: torch.Tensor,
    lens: torch.Tensor,
    blocks: torch.Tensor,
    k: int,
    block_size: int,
) -> torch.Tensor:
    """Top-``k`` of each row of ``scores`` ``[rows, width]`` within its ``blocks``
    ``[rows, n]`` (``-1`` padded) and its causal ``lens``: int64 ``[rows, k]``
    positions, unordered, ``-1`` where fewer than ``k`` candidates are finite."""
    rows, width = scores.shape
    n = blocks.shape[1]
    if width == 0 or n == 0:
        return torch.full((rows, k), -1, dtype=torch.int64, device=scores.device)
    if width % block_size:
        # the DeepGEMM callers slice their tile block-aligned, so this is a no-op there
        scores = F.pad(scores, (0, -width % block_size), value=-torch.inf)
    num_blocks = scores.shape[1] // block_size
    by_block = scores.unflatten(1, (num_blocks, block_size))
    blocks64 = blocks.to(torch.int64)
    ids = blocks64.clamp(0, num_blocks - 1)
    # [rows, n, block_size], the only scratch of the row count's size
    candidates = by_block.gather(1, ids[:, :, None].expand(rows, n, block_size))
    # column j of block b is position b * block_size + j, kept if j < lens - b * block_size
    offsets = torch.arange(block_size, device=scores.device, dtype=lens.dtype)
    room = lens[:, None] - blocks64 * block_size
    drop = (offsets[None, None, :] >= room[:, :, None]) | (blocks64 < 0)[:, :, None]
    candidates.masked_fill_(drop, -torch.inf)
    flat = candidates.flatten(1)
    top = flat.topk(min(k, flat.shape[1]), dim=-1, sorted=False)
    block_of_pick = top.indices // block_size
    picked = blocks64.gather(1, block_of_pick) * block_size + (
        top.indices - block_of_pick * block_size
    )
    picked = picked.masked_fill(top.values == -torch.inf, -1)
    if picked.shape[1] < k:
        picked = F.pad(picked, (0, k - picked.shape[1]), value=-1)
    return picked
