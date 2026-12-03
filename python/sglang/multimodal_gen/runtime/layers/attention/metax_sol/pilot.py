# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""128-token Sol threshold routing into compact C600-U sparse rows.

The threshold follows the diagonal-variance route in the referenced
ComfyUI implementation. This is keep-or-drop sparsification; the paper's
skipped-block contribution correction is not part of this planner.
"""
from __future__ import annotations

import math
import torch
import triton
import triton.language as tl


BLOCK = 128


@triton.jit
def _compact_rows(scores, thresholds, indices, counts,
                  nblocks: tl.constexpr, sink_blocks: tl.constexpr,
                  dense_sink_rows: tl.constexpr, row_stride: tl.constexpr,
                  tile: tl.constexpr):
    row = tl.program_id(0)
    query_block = row % nblocks
    key_block = tl.arange(0, tile)
    score = tl.load(scores + row * nblocks + key_block,
                    mask=key_block < nblocks, other=-float("inf"))
    threshold = tl.load(thresholds + row)
    local = tl.abs(key_block - query_block) <= 1
    selected = (score > threshold) | local | (key_block < sink_blocks)
    if dense_sink_rows:
        selected = selected | (query_block < sink_blocks)
    selected = selected & (key_block < nblocks)
    rank = tl.cumsum(selected.to(tl.int32), axis=0)
    tl.store(indices + row * row_stride + rank - 1, key_block, mask=selected)
    tl.store(counts + row, tl.sum(selected.to(tl.int32), axis=0))


def pilot_scores_and_threshold(q_pool: torch.Tensor, k_pool: torch.Tensor,
                               tau: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Sol's block pilot scores and diagonal-variance threshold."""
    if q_pool.shape != k_pool.shape or q_pool.ndim != 3 or q_pool.shape[-1] != 128:
        raise ValueError("Q/K block means must share shape [heads, blocks, 128]")
    if q_pool.dtype != torch.float32 or k_pool.dtype != torch.float32:
        raise TypeError("Q/K block means must be FP32")
    if not q_pool.is_cuda or not k_pool.is_cuda:
        raise ValueError("Q/K block means must be CUDA/MACA tensors")
    if not math.isfinite(tau):
        raise ValueError("tau must be finite")
    mean_k = k_pool.mean(dim=1, keepdim=True)
    var_k = k_pool.var(dim=1, unbiased=False, keepdim=True)
    mean_term = torch.matmul(q_pool, mean_k.transpose(-1, -2)).squeeze(-1)
    var_term = torch.matmul(q_pool.square(), var_k.transpose(-1, -2)).squeeze(-1)
    threshold = mean_term + float(tau) * torch.sqrt(var_term.clamp_min(0.0) + 1e-6)
    scores = torch.matmul(q_pool, k_pool.transpose(-1, -2)).contiguous()
    return scores, threshold.contiguous()


def compact_rows(scores: torch.Tensor, thresholds: torch.Tensor, *,
                 sink_blocks: int = 0,
                 dense_sink_rows: bool = False,
                 row_stride: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Return INT32 ``[H,N,stride]`` compact indices and ``[H,N]`` counts.

    Only ``indices[..., :counts]`` are initialized and consumed. The full-N
    stride avoids synchronizing to discover the maximum selected row width.
    """
    if scores.ndim != 3 or scores.shape[1] != scores.shape[2]:
        raise ValueError("scores must be [heads, blocks, blocks]")
    heads, blocks, _ = scores.shape
    if blocks <= 0:
        raise ValueError("block count must be positive")
    if thresholds.shape != (heads, blocks):
        raise ValueError("thresholds must be [heads, blocks]")
    if scores.dtype != torch.float32 or thresholds.dtype != torch.float32:
        raise TypeError("scores and thresholds must be FP32")
    if not scores.is_cuda or not thresholds.is_cuda:
        raise ValueError("scores and thresholds must be CUDA/MACA tensors")
    if not scores.is_contiguous() or not thresholds.is_contiguous():
        raise ValueError("scores and thresholds must be contiguous")
    if not 0 <= sink_blocks <= blocks:
        raise ValueError("sink_blocks must be in [0, blocks]")
    stride = blocks if row_stride is None else int(row_stride)
    if stride < blocks:
        raise ValueError("row_stride must cover every key block")
    indices = torch.empty((heads, blocks, stride), dtype=torch.int32,
                          device=scores.device)
    counts = torch.empty((heads, blocks), dtype=torch.int32, device=scores.device)
    tile = triton.next_power_of_2(blocks)
    _compact_rows[(heads * blocks,)](
        scores, thresholds, indices, counts,
        nblocks=blocks, sink_blocks=sink_blocks,
        dense_sink_rows=bool(dense_sink_rows), row_stride=stride, tile=tile,
        num_warps=4 if tile <= 512 else 8)
    return indices, counts


def plan(q_pool: torch.Tensor, k_pool: torch.Tensor, *, tau: float = 1.0,
         sink_blocks: int = 0, dense_sink_rows: bool = False
         ) -> tuple[torch.Tensor, torch.Tensor]:
    scores, thresholds = pilot_scores_and_threshold(q_pool, k_pool, tau)
    return compact_rows(scores, thresholds, sink_blocks=sink_blocks,
                        dense_sink_rows=dense_sink_rows)
