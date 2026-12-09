# SPDX-License-Identifier: Apache-2.0
"""Use 64 CTAs per query row for TileLang QSA MQA decode on MACA."""

from sglang.srt.layers.attention.qsa.mqa import T, tilelang
from sglang.srt.plugins.hook_registry import HookType


def _fixed_grid_decode(heads: int, head_dim: int, page_size: int):
    ctas_per_row = 64
    tile_size = 64  # Key positions per GEMM tile.
    assert tile_size % page_size == 0, page_size
    pages_per_tile = tile_size // page_size
    batch = T.dynamic("batch")
    pages = T.dynamic("pages")
    max_pages = T.dynamic("max_pages")
    width = T.dynamic("width")

    @T.prim_func
    def kernel(
        Q: T.Tensor([batch, 1, heads, head_dim], T.bfloat16),
        KCache: T.Tensor([pages, page_size, 1, head_dim], T.bfloat16),
        PageTable: T.Tensor([batch, max_pages], T.int32),
        ContextLens: T.Tensor([batch], T.int32),
        Logits: T.Tensor([batch, width], T.float32),
        Scale: T.float32,
    ):
        with T.Kernel(batch, ctas_per_row, threads=128) as (row, cta):
            q_shared = T.alloc_shared([heads, head_dim], T.bfloat16)
            k_shared = T.alloc_shared([tile_size, head_dim], T.bfloat16)
            scores = T.alloc_fragment([tile_size, heads], T.float32)
            reduced = T.alloc_fragment([tile_size], T.float32)
            length = T.min(ContextLens[row], T.min(width, max_pages * page_size))
            tile_count = T.ceildiv(length, tile_size)

            if cta < tile_count:
                T.copy(Q[row, 0, :, :], q_shared)
                for tile in T.serial(cta, tile_count, ctas_per_row):
                    for offset in range(pages_per_tile):
                        page = tile * pages_per_tile + offset
                        if page * page_size < length:
                            T.copy(
                                KCache[PageTable[row, page], :, 0, :],
                                k_shared[
                                    offset * page_size : (offset + 1) * page_size, :
                                ],
                            )
                    T.gemm(
                        k_shared,
                        q_shared,
                        scores,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullCol,
                    )
                    for key, head in T.Parallel(tile_size, heads):
                        scores[key, head] = T.max(scores[key, head], 0.0)
                    T.reduce_sum(scores, reduced, dim=1, clear=True)
                    for key in T.Parallel(tile_size):
                        position = tile * tile_size + key
                        if position < length:
                            Logits[row, position] = reduced[key] / Scale

    return kernel


def hooks():
    fixed_grid = tilelang.jit(
        _fixed_grid_decode,
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        },
    )

    def build_decode_kernel(
        heads: int,
        head_dim: int,
        page_size: int = 64,
        groups_per_cta: int = 1,
        num_stages: int = 3,
        threads: int = 128,
    ):
        # Accept upstream tuning arguments for API compatibility. The fixed-grid
        # schedule only specializes on heads, head_dim and page_size.
        return fixed_grid(heads, head_dim, page_size)

    return (
        (
            "sglang.srt.layers.attention.qsa.mqa._tilelang_qsa_mqa_decode_kernel",
            build_decode_kernel,
            HookType.REPLACE,
        ),
    )
