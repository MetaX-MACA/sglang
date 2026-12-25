"""Build private MACA specializations against S1's unmodified JIT headers."""

from pathlib import Path

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    is_maca_runtime,
    load_jit,
    make_cpp_args,
)
from sglang.srt.environ import envs


@cache_once
def paged_module(original, deterministic=False, bf16_scores=False):
    if (
        deterministic
        or bf16_scores
        or not is_maca_runtime()
        or envs.SGLANG_TOPK_V2_MODE.get() != 1
    ):
        return original(deterministic, bf16_scores)
    args = make_cpp_args(False)
    kernel = f"TopKKernel<{args}>"
    wrappers = [
        ("topk_" + name, f"{kernel}::{name}")
        for name in (
            "transform_paged",
            "transform_ragged",
            "transform_packed",
            "transform_candidates",
            "transform_candidates_paged",
            "plan",
            "transform_kpool",
            "transform_kpool_ragged",
        )
    ]
    return load_jit(
        "ds41_c600u_indexer_paged",
        *args,
        "mode1",
        extra_cuda_cflags=["-DSGL_TOPK_MODE=1"],
        cuda_files=[
            "deepseek_v4/topk_v2.cuh",
            str(Path(__file__).with_name("paged.cuh").resolve()),
        ],
        cuda_wrappers=wrappers,
    )


@cache_once
def bf16_module(original):
    if (
        not is_maca_runtime()
        or envs.SGLANG_TOPK_V2_MODE.get() != 1
        or is_arch_support_pdl()
    ):
        return original()
    args = make_cpp_args(False)
    return load_jit(
        "ds41_c600u_indexer_bf16",
        *args,
        cuda_files=[
            "deepseek_v4/topk_bf16_small.cuh",
            str(Path(__file__).with_name("sparse_bf16.cuh").resolve()),
        ],
        cuda_wrappers=[("topk_transform", f"TopKBF16Kernel<{args}>::transform")],
    )
