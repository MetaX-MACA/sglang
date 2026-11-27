"""Graph-safe kernels for DSV4 DCP candidate sharding and output merging."""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.dcp_kernels import compact_dcp_sparse_indices_kernel


@triton.jit
def _merge_prepare(O, LSES, WEIGHTED, GLOBAL, B: tl.constexpr, H: tl.constexpr,
                   D: tl.constexpr, OS0: tl.constexpr, OS1: tl.constexpr,
                   OS2: tl.constexpr, WORLD: tl.constexpr, RANK: tl.constexpr,
                   BW: tl.constexpr, BD: tl.constexpr):
    row, head = tl.program_id(0), tl.program_id(1)
    ranks = tl.arange(0, BW)
    lse = tl.load(LSES + ranks * B * H + row * H + head,
                  ranks < WORLD, other=-float('inf')).to(tl.float32)
    lse = tl.where(tl.abs(lse) < float('inf'), lse, -float('inf'))
    maximum = tl.max(lse, 0)
    safe_max = tl.where(maximum == -float('inf'), 0., maximum)
    total = tl.sum(tl.exp(lse - safe_max), 0)
    global_lse = safe_max + tl.log(total)
    local_lse = tl.sum(tl.where(ranks == RANK, lse, 0.), 0)
    scale = tl.where(total > 0, tl.exp(local_lse - global_lse), 0.)
    d = tl.arange(0, BD)
    value = tl.load(O + row * OS0 + head * OS1 + d * OS2, d < D, other=0).to(tl.float32)
    value = tl.where(tl.abs(value) < float('inf'), value, 0.)
    tl.store(WEIGHTED + (head * B + row) * D + d, value * scale, d < D)
    if (head >= RANK * (H // WORLD)) & (head < (RANK + 1) * (H // WORLD)):
        tl.store(GLOBAL + row * (H // WORLD) + head - RANK * (H // WORLD), global_lse)


def prepare_dcp_merge(out, gathered_lse, rank):
    world, batch, heads = gathered_lse.shape
    assert out.shape[:2] == (batch, heads) and heads % world == 0
    weighted = torch.empty((heads, batch, out.shape[-1]), dtype=torch.float32, device=out.device)
    global_lse = torch.empty((batch, heads // world), dtype=torch.float32, device=out.device)
    if batch:
        _merge_prepare[(batch, heads)](
            out, gathered_lse, weighted, global_lse, batch, heads, out.shape[-1],
            *out.stride(), world, rank, triton.next_power_of_2(world),
            triton.next_power_of_2(out.shape[-1]))
    return weighted, global_lse


@triton.jit
def _merge_finish(O, LSE, SINK, RESULT, B: tl.constexpr, H: tl.constexpr,
                  D: tl.constexpr, HAS_SINK: tl.constexpr, BD: tl.constexpr):
    row, head = tl.program_id(0), tl.program_id(1)
    scale = 1.
    if HAS_SINK:
        lse = tl.load(LSE + row * H + head)
        sink = tl.load(SINK + head).to(tl.float32)
        maximum = tl.maximum(lse, sink)
        # Stable sink normalization, including a completely empty attention row.
        safe_max = tl.where(maximum == -float('inf'), 0., maximum)
        a, b = tl.exp(lse - safe_max), tl.exp(sink - safe_max)
        scale = tl.where(a + b > 0, a / (a + b), 0.)
    d = tl.arange(0, BD)
    value = tl.load(O + (head * B + row) * D + d, d < D, other=0)
    tl.store(RESULT + (row * H + head) * D + d, value * scale, d < D)


def finish_dcp_merge(out_head_major, global_lse, sink, dtype):
    heads, batch, dim = out_head_major.shape
    result = torch.empty((batch, heads, dim), dtype=dtype, device=out_head_major.device)
    if batch:
        _merge_finish[(batch, heads)](
            out_head_major, global_lse, sink if sink is not None else global_lse,
            result, batch, heads, dim, sink is not None, triton.next_power_of_2(dim))
    return result


@triton.jit
def _compact_pair(S, SL, SO, SOL, E, EL, EO, EOL,
                  SS: tl.constexpr, ES: tl.constexpr, SW: tl.constexpr,
                  EW: tl.constexpr, SDCP: tl.constexpr, EDCP: tl.constexpr,
                  RANK: tl.constexpr, SB: tl.constexpr, EB: tl.constexpr):
    if tl.program_id(1) == 0:
        compact_dcp_sparse_indices_kernel(S, SL, SO, SOL, SS, SW, SDCP, RANK, SW, SB)
    else:
        compact_dcp_sparse_indices_kernel(E, EL, EO, EOL, ES, EW, EDCP, RANK, EW, EB)


def compact_dcp_sparse_pair(swa, swa_lengths, extra, extra_lengths,
                            swa_shards, extra_shards, rank):
    rows, sw = swa.shape
    ew = extra.shape[1]
    assert extra.shape[0] == rows and sw > 0 and ew > 0
    for indices, lengths in ((swa, swa_lengths), (extra, extra_lengths)):
        assert indices.dtype == torch.int32 and indices.stride(1) == 1
        assert lengths.dtype == torch.int32 and lengths.is_contiguous()
        assert lengths.numel() == rows and lengths.device == indices.device
    so, eo = torch.empty_like(swa, memory_format=torch.contiguous_format), torch.empty_like(extra, memory_format=torch.contiguous_format)
    sol, eol = torch.empty_like(swa_lengths), torch.empty_like(extra_lengths)
    if rows:
        _compact_pair[(rows, 2)](
            swa, swa_lengths, so, sol, extra, extra_lengths, eo, eol,
            swa.stride(0), extra.stride(0), sw, ew, swa_shards, extra_shards,
            rank, triton.next_power_of_2(sw), triton.next_power_of_2(ew),
            num_warps=8 if max(sw, ew) >= 2048 else 4)
    return so, sol, eo, eol


@triton.jit
def _localize_slots(IN, OUT, N: tl.constexpr, WORLD: tl.constexpr,
                    RANK: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(IN + offset, offset < N, other=-1)
    positive = tl.maximum(value, 0)
    local = (value >= 0) & (positive % WORLD == RANK)
    result = tl.where(local, positive // WORLD, -1)
    tl.store(OUT + offset, result, offset < N)


def localize_dsv4_slots(indices, world, rank):
    """Token-interleaved KV write slots; preserve signed dtype and -1 sentinel."""
    assert indices.is_contiguous() and indices.dtype in (torch.int32, torch.int64)
    assert world > 0 and 0 <= rank < world
    if world == 1:
        return indices
    result = torch.empty_like(indices)
    if indices.numel():
        _localize_slots[(triton.cdiv(indices.numel(), 256),)](
            indices, result, indices.numel(), world, rank, 256)
    return result
