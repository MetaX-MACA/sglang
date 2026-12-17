# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""The index logits of the DeepSeek V4.1 ratio-1/2 index layers, by the layout of
the index K they read: the flattened K of a prefill chunk (tile by tile under a
memory budget), the paged pool, or the published blocks of a sparse table."""

from __future__ import annotations

import functools
from typing import Iterator, Optional, Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.quantization.fp4_to_fp8 import widen_fp4_to_fp8
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsv4.index_cache_kind import dsv4_index_cache_kind
from sglang.srt.layers.attention.mqa_logits_utils import (
    mqa_logits_row_bytes,
    mqa_logits_rows_per_chunk,
)
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils import is_maca
from sglang.srt.utils.common import ceil_align

from .candidate_table import CANDIDATE_BLOCK_SIZE


def _is_sm100() -> bool:
    return current_arch().is_sm(10)


@functools.cache
def index_logits_dtype() -> torch.dtype:
    """bf16 on SM100, where the reference kernels score in bf16; fp32 elsewhere.
    SGLANG_OPT_DSV41_BF16_INDEX_LOGITS, when set, overrides the choice."""
    forced = envs.SGLANG_OPT_DSV41_BF16_INDEX_LOGITS.get()
    bf16 = _is_sm100() if forced is None else forced
    return torch.bfloat16 if bf16 else torch.float32


@functools.cache
def index_weights_dtype() -> torch.dtype:
    """DeepGEMM reduces in the head weights' dtype and takes bf16 weights only on
    SM100 with bf16 logits."""
    if index_logits_dtype() == torch.bfloat16 and _is_sm100():
        return torch.bfloat16
    return torch.float32


def deep_gemm_paged_varlen() -> bool:
    """Whether paged DeepGEMM logits take the current API: SM100 with bf16 weights
    and logits, query rows as varlen tokens grouped by request ``indices``."""
    return index_weights_dtype() == torch.bfloat16


def maca_fp4_mqa_backend() -> str:
    """The native MACA FP4 scorer requires the xcore1600 conversion builtin."""
    from deep_gemm._common import support_cvt_fp4

    return "maca_c" if support_cvt_fp4() else "triton"


# Width alignment of the flat logits: covers block-wise reads of up to 64 columns, and 128 B of bf16, which
# DeepSelect reads past a row's end (DeepGEMM pads the stride but its tensor's storage ends at the last row)
FLAT_LOGITS_WIDTH_ALIGN = 64


def flat_index_logits_row_alignment(heads: int) -> int:
    """Query rows per 128-head-row MMA tile of the flat score kernel."""
    return 128 // heads


def flat_index_logits_rows_per_tile(
    rows: int,
    width: int,
    *,
    heads: int,
    budget_bytes: int,
) -> int:
    """Rows per logits tile within ``budget_bytes``, at the kernel's row alignment.
    Tiles are sized as fp32 logits whatever the logits dtype: bf16 tiles then fill
    half the budget, which leaves room for the per-row selection scratch that
    grows with the tile."""
    row_alignment = flat_index_logits_row_alignment(heads)
    rows_per_chunk = mqa_logits_rows_per_chunk(
        num_rows=ceil_align(rows, row_alignment),
        row_bytes=mqa_logits_row_bytes(width),
        budget_bytes=budget_bytes,
    )
    if rows_per_chunk is None:
        return rows
    rows_per_tile = max(row_alignment, rows_per_chunk // row_alignment * row_alignment)
    # DeepGEMM strides the row blocks over one CTA per SM; past one wave, round the
    # tile down to whole waves so no tile ends in a partial wave.
    if torch.version.cuda is not None:
        rows_per_wave = row_alignment * current_arch().num_sms
        if rows_per_tile > rows_per_wave:
            rows_per_tile = rows_per_tile // rows_per_wave * rows_per_wave
    return rows_per_tile


def flat_index_logits_widen_to_fp8() -> bool:
    """Whether the flat logits run DeepGEMM's fp8 kernel on the operands widened
    to e4m3: Hopper, which has no fp4 MMA for ``fp8_fp4_mqa_logits``."""
    return get_platform().is_sm90


def _flat_index_logits_tiles_fp8(
    q, kv, weights, starts, lengths, width, rows_per_tile
) -> Iterator[tuple[slice, torch.Tensor]]:
    """fp32 logits tiles of the widened operands, with the query scale folded
    into the head weights. K is widened once for all the tiles."""
    from deep_gemm import fp8_mqa_logits

    k = widen_fp4_to_fp8(*kv)
    for offset in range(0, q[0].shape[0], rows_per_tile):
        tile = slice(offset, offset + rows_per_tile)
        q_fp8, q_scale = widen_fp4_to_fp8(q[0][tile], q[1][tile])
        tile_starts = starts[tile]
        yield (
            slice(offset, offset + q_fp8.shape[0]),
            fp8_mqa_logits(
                q_fp8,
                k,
                weights[tile] * q_scale,
                tile_starts,
                tile_starts + lengths[tile],
                clean_logits=False,
                max_seqlen_k=width,
            ),
        )


def flat_index_logits_tiles(
    *,
    q: tuple[torch.Tensor, torch.Tensor] | torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    context_lengths: list[int],
    budget_bytes: int,
) -> Iterator[tuple[slice, torch.Tensor]]:
    """``(rows, logits)`` per row tile, each tile within ``budget_bytes``:
    ``logits[i, j]`` scores query row ``rows.start + i`` against ``kv[starts + j]``,
    garbage past the row's ``lengths``; the width is ``max(context_lengths)``
    aligned to ``FLAT_LOGITS_WIDTH_ALIGN``."""

    kind = dsv4_index_cache_kind()
    if kind.is_fp4:
        from deep_gemm import fp8_fp4_mqa_logits
        rows, heads = q[0].shape[0], q[0].shape[1]
    else:
        from deep_gemm import int8_mqa_logits
        rows, heads = q.shape[0], q.shape[1]
    width = ceil_align(max(context_lengths, default=0), FLAT_LOGITS_WIDTH_ALIGN)
    if rows == 0 or width == 0:
        return
    rows_per_chunk = flat_index_logits_rows_per_tile(
        rows, width, heads=heads, budget_bytes=budget_bytes
    )
    if flat_index_logits_widen_to_fp8():
        yield from _flat_index_logits_tiles_fp8(
            q, kv, weights, starts, lengths, width, rows_per_chunk
        )
        return
    from deep_gemm import fp8_fp4_mqa_logits

    weights = weights.to(index_weights_dtype())
    if is_maca():
        logits_args = ()
        logits_kwargs = {
            "max_seqlen_k": width,
            "clean_logits": False,
            "backend": maca_fp4_mqa_backend(),
            "logits_dtype": index_logits_dtype(),
        }
    elif weights.dtype == torch.bfloat16:
        logits_args, logits_kwargs = (width,), {}
    else:
        logits_args = (False, width)
        logits_kwargs = {"logits_dtype": index_logits_dtype()}
    for offset in range(0, rows, rows_per_chunk):
        tile = slice(offset, min(offset + rows_per_chunk, rows))
        tile_starts = starts[tile]
        if kind.is_fp4:
            yield (
                tile,
                fp8_fp4_mqa_logits(
                    q=(q[0][tile], q[1][tile]),
                    kv=kv,
                    weights=weights[tile],
                    cu_seq_len_k_start=tile_starts,
                    cu_seq_len_k_end=tile_starts + lengths[tile],
                    *logits_args,
                    **logits_kwargs,
                ),
            )
        elif kind.is_int8 and is_maca():
            yield (
                tile,
                int8_mqa_logits(
                    q[tile],
                    kv,
                    weights[tile],
                    tile_starts,
                    tile_starts + lengths[tile],
                    clean_logits=False,
                    max_seqlen_k=width,
                )
            )


def deep_gemm_fp4_paged_mqa_logits(
    q: Tuple[torch.Tensor, torch.Tensor] | torch.Tensor,
    k_cache: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    deep_gemm_metadata,
    max_seq_len: int,
    indices: Optional[torch.Tensor] = None,
    next_n: Optional[int] = None,
) -> torch.Tensor:
    """DeepGEMM paged fp4 logits; no hadamard, the reference does not apply one.
    
    With ``indices`` (the request of each query row, see
    :func:`deep_gemm_paged_varlen`) the rows are varlen tokens with per-row
    ``seq_lens`` / ``page_table`` and ``deep_gemm_metadata`` was built with the
    same ``indices``; without, the 0.2.3-style call."""
    from deep_gemm import fp8_fp4_paged_mqa_logits
    from deep_gemm import int8_paged_mqa_logits

    sl = seq_lens.to(torch.int32)
    if sl.dim() == 1:
        sl = sl.unsqueeze(-1)
    kind = dsv4_index_cache_kind()
    maca = is_maca()
    backend = maca_fp4_mqa_backend() if maca else None
    if next_n is None:
        next_n = q[0].shape[1] if kind.is_fp4 else 1
    flatten_verify_group = maca and indices is None and next_n > 2
    if flatten_verify_group:
        # MACA DeepGEMM supports next_n <= 2. Flatten long DSPARK verify groups
        # into independent queries, retaining request-major order and each
        # token's own causal length.
        if kind.is_fp4:
            q = tuple(t.flatten(0, 1).unsqueeze(1) for t in q)
        else:
            assert q.dim() == 4 and q.shape[1] == next_n, (
                f"int8 q {tuple(q.shape)} is not [requests, {next_n}, heads, dim]"
            )
            q = q.flatten(0, 1).unsqueeze(1)
        sl = sl.reshape(-1, 1).contiguous()
        page_table = page_table.repeat_interleave(next_n, dim=0)
    if kind.is_int8 and q.dim() == 3:
        q = q.unsqueeze(1)
        if sl.dim() == 1:
            sl = sl.unsqueeze(-1)
    rebuild_int8_schedule = (
        maca and kind.is_int8 and q.ndim == 4 and q.shape[1] == 1 and q.shape[0] > 1
    )
    if rebuild_int8_schedule or (flatten_verify_group and backend == "triton"):
        # The worker cursors must cover the actual query rows. A request-level
        # schedule can leave rows of an expanded DSPARK verify group unscored.
        from deep_gemm import get_num_sms, get_paged_mqa_logits_metadata

        deep_gemm_metadata = get_paged_mqa_logits_metadata(
            sl, k_cache.shape[1], get_num_sms()
        )
    # deep_gemm FP4 paged MQA requires contiguous block_table; DSPARK verify
    # and some slicing paths hand us non-contiguous views.  (eager path: safe copy)
    page_table = page_table.contiguous()
    args = (
        q,
        k_cache,
        weights.to(index_weights_dtype()),
        sl,
        page_table,
        deep_gemm_metadata,
        max_seq_len,
    )
    if maca:
        options = {"backend": backend, "logits_dtype": index_logits_dtype()}
        if kind.is_fp4:
            if indices is not None:
                options["indices"] = indices
            return fp8_fp4_paged_mqa_logits(*args, **options)
        elif kind.is_int8:
            return int8_paged_mqa_logits(*args)

    if indices is not None:
        return fp8_fp4_paged_mqa_logits(*args, indices=indices)
    return fp8_fp4_paged_mqa_logits(*args, False, logits_dtype=index_logits_dtype())


def sparse_logits(
    q: torch.Tensor,
    q_sf: Optional[torch.Tensor],
    k_cache: torch.Tensor,
    weights: torch.Tensor,
    schedule: torch.Tensor,
    topk_blocks: int,
    context_lens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """bf16 logits ``[rows, topk_blocks * 8]`` of the published blocks: ``q_fp4``
    ``[rows, 1, heads, 64]`` int8 with ``q_sf`` ``[rows, 1, heads]`` int32 (packed
    ue8m0), ``k_cache`` ``[pages, page_size, 1, 68]`` uint8 whose page stride is
    a multiple of 512 bytes, ``weights`` ``[rows, heads]`` bf16, ``schedule`` the
    ``build_sparse_indexer_schedule`` of the ``topk_blocks`` published blocks."""
    import deep_gemm

    if dsv4_index_cache_kind().is_int8 and is_maca():
        return deep_gemm.int8_paged_sparse_mqa_logits(
            q,
            k_cache,
            weights,
            None,
            context_lens,
            None,
            CANDIDATE_BLOCK_SIZE,
            metadata=schedule,
        )
    
    return deep_gemm.fp8_fp4_paged_sparse_mqa_logits(
        (q, q_sf),
        k_cache,
        weights.to(torch.bfloat16),
        schedule,
        topk_blocks,
        CANDIDATE_BLOCK_SIZE,
    )
