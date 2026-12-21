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

from .candidate_table import CANDIDATE_BLOCK_SIZE
from .topk import plan_topk_v2, topk_transform_paged_v2
from .utils import make_name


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
def _jit_block_amax_module(in_dtype: torch.dtype, out_dtype: torch.dtype):
    args = make_cpp_args(is_arch_support_pdl(), in_dtype, out_dtype)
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
    ``scores`` and ``out`` are each fp32 or bf16 (``out`` defaults to fp32), the
    rows of ``scores`` aligned to a block of 8 (stride a multiple of 8). Returns
    ``out``.
    """
    if out is None:
        num_tokens, max_len = scores.shape
        if max_seqlen == 0:
            max_seqlen = max_len
        out = scores.new_empty(num_tokens, (max_seqlen + 7) // 8, dtype=torch.float32)
    module = _jit_block_amax_module(scores.dtype, out.dtype)
    module.amax8_varlen(scores, seq_lens, out, topk)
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
    keys = logits.new_empty(
        rows, -(-max_seq_len // (4 * block)) * 4, dtype=torch.float32
    )
    amax8_varlen(logits, seq_lens, out=keys)
    blocks = torch.empty(rows, topk_blocks, dtype=torch.int32, device=logits.device)
    topk_transform_paged_v2(keys, nblocks, None, blocks, 1, plan)
    return blocks


def candidate_block_mask(
    blocks: torch.Tensor, width: int, block_size: int
) -> torch.Tensor:
    """Materialize a source's block IDs once for Hopper paged-score consumers."""
    num_blocks = (width + block_size - 1) // block_size
    keep = torch.zeros(
        (*blocks.shape[:-1], num_blocks + 1), dtype=torch.bool, device=blocks.device
    )
    keep.scatter_(-1, blocks.to(torch.int64).masked_fill(blocks < 0, num_blocks), True)
    return keep[..., :num_blocks].repeat_interleave(block_size, dim=-1)[..., :width]


def select_candidate_block_ids(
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
def _block_amax_causal_kernel(
    LOGITS,
    LENS,
    OUT,
    width,
    num_blocks,
    logits_s0,
    logits_s1,
    out_s0,
    BLOCK_SIZE: tl.constexpr,
    BLK_TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    bi = tl.program_id(1) * BLK_TILE + tl.arange(0, BLK_TILE)
    b_mask = bi < num_blocks
    row_len = tl.load(LENS + row).to(tl.int64)
    nblocks = (row_len + (BLOCK_SIZE - 1)) // BLOCK_SIZE
    offs = tl.arange(0, BLOCK_SIZE)
    pos = bi[:, None].to(tl.int64) * BLOCK_SIZE + offs[None, :]
    valid = b_mask[:, None] & (pos < row_len) & (pos < width)
    vals = tl.load(
        LOGITS + row * logits_s0 + pos * logits_s1,
        mask=valid,
        other=-float("inf"),
    ).to(tl.float32)
    bmax = tl.max(vals, axis=1)
    is_last = (nblocks > 0) & (bi.to(tl.int64) == (nblocks - 1))
    bmax = tl.where(
        is_last,
        float("inf"),
        tl.where(bi.to(tl.int64) < nblocks, bmax, -float("inf")),
    )
    tl.store(OUT + row * out_s0 + bi, bmax, mask=b_mask)


def block_amax_causal(
    logits: torch.Tensor,
    lens: torch.Tensor,
    block_size: int = CANDIDATE_BLOCK_SIZE,
) -> torch.Tensor:
    """Causal block-wise max over ``logits`` ``[rows, width]`` for ``lens`` ``[rows]``.

    The newest block ``ceil(lens[r] / block_size) - 1`` is forced to ``+inf`` so
    it is always kept; blocks at or past ``ceil(lens[r] / block_size)`` are ``-inf``.
    """
    rows, width = logits.shape
    num_blocks = (width + block_size - 1) // block_size
    out = torch.empty((rows, num_blocks), dtype=torch.float32, device=logits.device)
    if rows == 0 or num_blocks == 0:
        return out
    blk_tile = 32
    _block_amax_causal_kernel[(rows, triton.cdiv(num_blocks, blk_tile))](
        logits,
        lens,
        out,
        width,
        num_blocks,
        logits.stride(0),
        logits.stride(1),
        out.stride(0),
        BLOCK_SIZE=block_size,
        BLK_TILE=blk_tile,
        num_warps=4,
    )
    return out


@triton.jit
def _gather_candidate_block_scores_kernel(
    SCORES,
    LENS,
    BLOCKS,
    OUT,
    width,
    n_blocks,
    scores_s0,
    scores_s1,
    blocks_s0,
    blocks_s1,
    BLOCK_SIZE: tl.constexpr,
    BLK_TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    bi = tl.program_id(1) * BLK_TILE + tl.arange(0, BLK_TILE)
    b_mask = bi < n_blocks
    blk = tl.load(
        BLOCKS + row * blocks_s0 + bi * blocks_s1, mask=b_mask, other=-1
    ).to(tl.int64)
    row_len = tl.load(LENS + row).to(tl.int64)
    offs = tl.arange(0, BLOCK_SIZE)
    pos = blk[:, None] * BLOCK_SIZE + offs[None, :]
    valid = b_mask[:, None] & (blk[:, None] >= 0) & (pos < row_len) & (pos < width)
    vals = tl.load(
        SCORES + row * scores_s0 + pos * scores_s1,
        mask=valid,
        other=-float("inf"),
    )
    out_col = bi[:, None].to(tl.int64) * BLOCK_SIZE + offs[None, :]
    tl.store(
        OUT + row * (n_blocks * BLOCK_SIZE) + out_col,
        vals,
        mask=b_mask[:, None],
    )


@triton.jit
def _remap_candidate_topk_kernel(
    TOP_IDX,
    TOP_VAL,
    BLOCKS,
    STARTS,
    OUT,
    k_picked,
    k_out,
    blocks_s0,
    blocks_s1,
    out_s0,
    BLOCK_SIZE: tl.constexpr,
    HAS_STARTS: tl.constexpr,
    K_TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * K_TILE + tl.arange(0, K_TILE)
    in_k = col < k_out
    in_picked = col < k_picked
    idx = tl.load(TOP_IDX + row * k_picked + col, mask=in_picked, other=0).to(tl.int64)
    val = tl.load(
        TOP_VAL + row * k_picked + col, mask=in_picked, other=-float("inf")
    ).to(tl.float32)
    blk_i = idx // BLOCK_SIZE
    blk_off = idx - blk_i * BLOCK_SIZE
    blk = tl.load(
        BLOCKS + row * blocks_s0 + blk_i * blocks_s1, mask=in_picked, other=-1
    ).to(tl.int64)
    pos = blk * BLOCK_SIZE + blk_off
    start = tl.load(STARTS + row).to(tl.int64) if HAS_STARTS else 0
    valid = in_picked & (val > -float("inf")) & (blk >= 0)
    res = tl.where(valid, pos + start, -1)
    tl.store(OUT + row * out_s0 + col, res, mask=in_k)


def topk_among_blocks(
    scores: torch.Tensor,
    lens: torch.Tensor,
    blocks: torch.Tensor,
    k: int,
    block_size: int,
    *,
    starts: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Top-``k`` of each row of ``scores`` ``[rows, width]`` within its ``blocks``
    ``[rows, n]`` (``-1`` padded) and its causal ``lens``: int64 ``[rows, k]``
    positions (or ``out`` with ``+ starts`` when provided), unordered, ``-1`` where
    fewer than ``k`` candidates are finite."""
    rows, width = scores.shape
    n = blocks.shape[1]
    if width == 0 or n == 0 or rows == 0:
        if out is not None:
            out.fill_(-1)
            return out
        return torch.full((rows, k), -1, dtype=torch.int64, device=scores.device)
    if (
        scores.is_cuda
        and block_size > 0
        and (block_size & (block_size - 1)) == 0
        and (out is None or out.stride(1) == 1)
    ):
        candidates = torch.empty(
            (rows, n * block_size), dtype=scores.dtype, device=scores.device
        )
        blk_tile = 32
        _gather_candidate_block_scores_kernel[(rows, triton.cdiv(n, blk_tile))](
            scores,
            lens,
            blocks,
            candidates,
            width,
            n,
            scores.stride(0),
            scores.stride(1),
            blocks.stride(0),
            blocks.stride(1),
            BLOCK_SIZE=block_size,
            BLK_TILE=blk_tile,
            num_warps=4,
        )
        k_picked = min(k, candidates.shape[1])
        top = candidates.topk(k_picked, dim=-1, sorted=False)
        dst = (
            out
            if out is not None
            else torch.empty((rows, k), dtype=torch.int64, device=scores.device)
        )
        k_tile = 256
        _remap_candidate_topk_kernel[(rows, triton.cdiv(k, k_tile))](
            top.indices,
            top.values,
            blocks,
            starts if starts is not None else lens,
            dst,
            k_picked,
            k,
            blocks.stride(0),
            blocks.stride(1),
            dst.stride(0),
            BLOCK_SIZE=block_size,
            HAS_STARTS=starts is not None,
            K_TILE=k_tile,
            num_warps=4,
        )
        return dst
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
    picked = candidate_topk(candidates.flatten(1), blocks64, k, block_size)
    if starts is not None:
        picked = torch.where(picked >= 0, picked + starts[:, None], -1)
    if out is not None:
        out.copy_(picked)
        return out
    return picked


def candidate_topk(
    scores: torch.Tensor,
    blocks: torch.Tensor,
    k: int,
    block_size: int = CANDIDATE_BLOCK_SIZE,
) -> torch.Tensor:
    """Top-k masked candidate-column scores as request-local positions, -1 padded."""
    if scores.shape[1] == 0:
        return torch.full(
            (scores.shape[0], k), -1, dtype=torch.int64, device=scores.device
        )
    top = scores.topk(min(k, scores.shape[1]), dim=-1, sorted=False)
    block_of_pick = top.indices // block_size
    picked = blocks.to(torch.int64).gather(1, block_of_pick) * block_size + (
        top.indices - block_of_pick * block_size
    )
    picked = picked.masked_fill(top.values == -torch.inf, -1)
    if picked.shape[1] < k:
        picked = F.pad(picked, (0, k - picked.shape[1]), value=-1)
    return picked
