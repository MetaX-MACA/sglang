# SPDX-License-Identifier: Apache-2.0
"""Reuse each compressed K tile across a request's verification rows.

Like SGLang PR #46631, fold four heads per row into one 16-column GEMM.
MACA uses 64 CTAs per request and zero-pads unused query columns.
https://github.com/sgl-project/sglang/pull/46631
"""

import math

import tilelang
import torch
from tilelang import language as T


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
    }
)
def _score_verify(rows, page_size, min_scored_len):
    # Keep 64 CTAs per request. Grid sweeps on C588 and C600-U found no
    # consistent gain from switching grids by batch size or context length.
    # Each CTA strides over tiles, so longer contexts use the same grid.
    ctas = 64
    batch = T.dynamic("batch")
    pages = T.dynamic("pages")
    page_capacity = T.dynamic("page_capacity")
    width = T.dynamic("width")
    subpages = 64 // page_size

    @T.prim_func
    def kernel(
        Q: T.Tensor([batch, 16, 128], T.bfloat16),
        K: T.Tensor([pages, page_size, 1, 128], T.bfloat16),
        Table: T.Tensor([batch, rows, page_capacity], T.int32),
        Lengths: T.Tensor([batch, rows], T.int32),
        Out: T.Tensor([batch, rows, width], T.float32),
        Scale: T.float32,
    ):
        with T.Kernel(batch, ctas, threads=128) as (b, cta):
            q = T.alloc_shared([16, 128], T.bfloat16)
            k = T.alloc_shared([64, 128], T.bfloat16)
            products = T.alloc_fragment([64, 16], T.float32)
            staged = T.alloc_shared([64, 16], T.float32)
            # Each request's rows have a common page prefix and nondecreasing
            # lengths. Read K through the last row, then mask each output below.
            length = T.min(
                Lengths[b, rows - 1], T.min(width, page_capacity * page_size)
            )
            tiles = T.ceildiv(length, 64)
            # The native fast TopK selects every key in short rows without
            # reading any scores. The last row bounds the whole chain.
            if length > min_scored_len and cta < tiles:
                T.copy(Q[b, :, :], q)
                for tile in T.serial(cta, tiles, ctas):
                    for p in range(subpages):
                        page_idx = tile * subpages + p
                        if page_idx * page_size < length:
                            T.copy(
                                K[Table[b, rows - 1, page_idx], :, 0, :],
                                k[p * page_size : (p + 1) * page_size, :],
                            )
                    T.gemm(
                        k,
                        q,
                        products,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullCol,
                    )
                    for key, h in T.Parallel(64, 16):
                        products[key, h] = T.max(products[key, h], 0.0)
                    # Keep the head sum left-associated. Reordering FP32
                    # additions can change which blocks make the TopK boundary.
                    T.copy(products, staged)
                    for key, step in T.Parallel(64, 4):
                        pos = tile * 64 + key
                        if step < rows:
                            row_length = Lengths[b, step]
                            if row_length > min_scored_len and pos < row_length:
                                h0 = staged[key, step * 4]
                                h1 = staged[key, step * 4 + 1]
                                h2 = staged[key, step * 4 + 2]
                                h3 = staged[key, step * 4 + 3]
                                Out[b, step, pos] = (((h0 + h1) + h2) + h3) / Scale

    return kernel


def verify_scores(
    q, cache, page_table, lengths, width, rows, *, score_scale=None, min_scored_len=0
):
    """Match the native MQA score layout and its short-row contract."""
    batch = q.shape[0] // rows
    # Remove decode head padding before folding consecutive rows into the GEMM.
    packed_q = q[:, :4].contiguous().view(batch, rows * 4, 128)
    padding = 16 - packed_q.shape[1]
    if padding:
        packed_q = torch.nn.functional.pad(packed_q, (0, 0, 0, padding))
    scores = torch.empty((batch, rows, width), device=q.device, dtype=torch.float32)
    if not min_scored_len:
        scores.fill_(-math.inf)
    _score_verify(rows, cache.shape[1], min_scored_len)(
        packed_q,
        cache,
        page_table.view(batch, rows, -1),
        lengths.view(batch, rows),
        scores,
        float(score_scale or math.sqrt(128)),
    )
    return scores.view(batch * rows, width)
