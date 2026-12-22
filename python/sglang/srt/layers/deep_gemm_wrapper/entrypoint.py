# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
import inspect
import logging
from contextlib import contextmanager
from functools import lru_cache
from typing import Any, Optional, Tuple, Union

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.deep_gemm_wrapper import compile_utils
from sglang.srt.layers.deep_gemm_wrapper.configurer import (  # noqa: F401
    DEEPGEMM_BLACKWELL,
    DEEPGEMM_NEED_TMA_ALIGNED_SCALES,
    DEEPGEMM_SCALE_UE8M0,
    ENABLE_JIT_DEEPGEMM,
)
from sglang.srt.utils.device import is_maca

logger = logging.getLogger(__name__)

if ENABLE_JIT_DEEPGEMM:
    import deep_gemm

    if DEEPGEMM_NEED_TMA_ALIGNED_SCALES:
        from deep_gemm.utils.layout import (
            get_mn_major_tma_aligned_tensor as _get_mn_major_tma_aligned_tensor,
        )

    def get_mn_major_tma_aligned_tensor(sf: torch.Tensor) -> torch.Tensor:
        """Return the scale layout required by the active DeepGEMM backend."""
        if not DEEPGEMM_NEED_TMA_ALIGNED_SCALES:
            # Non-TMA paths consume the native scale layout.
            return sf

        out = _get_mn_major_tma_aligned_tensor(sf)
        if out.data_ptr() == sf.data_ptr():
            # Some versions return a non-owning alias. Preserve the input
            # tensor so its storage remains alive for the GEMM.
            assert out.shape == sf.shape and out.stride() == sf.stride()
            return sf
        return out


_SANITY_CHECK = envs.SGLANG_DEEPGEMM_SANITY_CHECK.get()

# MetaX DeepGEMM accepts a backend override; the upstream API does not.
_deep_gemm_backend_kwargs = {}
if is_maca():
    import importlib

    try:
        importlib.import_module("mctlassEx")
    except ImportError:
        _deep_gemm_backend_kwargs = {"backend": "torch_bf16"}
    else:
        _deep_gemm_backend_kwargs = {"backend": "mctlassEx"}


def get_paged_mqa_logits_metadata(
    context_lens: torch.Tensor,
    block_kv: int,
    num_sms: int,
    indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    import deep_gemm

    # Pin worker density where supported; legacy APIs keep their defaults.
    kwargs = {}
    if (
        is_maca()
        and "workers_per_sm"
        in inspect.signature(deep_gemm.get_paged_mqa_logits_metadata).parameters
    ):
        kwargs["workers_per_sm"] = 8
    if indices is not None:
        return deep_gemm.get_paged_mqa_logits_metadata(
            context_lens, block_kv, num_sms, indices, **kwargs
        )
    return deep_gemm.get_paged_mqa_logits_metadata(
        context_lens, block_kv, num_sms, **kwargs
    )


# TODO maybe rename these functions
def grouped_gemm_nt_f8f8bf16_masked(
    lhs: Tuple[torch.Tensor, torch.Tensor],
    rhs: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
    overlap_args: Optional[Any] = None,
    max_block_n: int = 256,
    recipe_a: Optional[Tuple[int, int]] = None,
    recipe_b: Optional[Tuple[int, int]] = None,
):
    num_groups, _, k = lhs[0].shape
    _, n, _ = rhs[0].shape
    kernel_type = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_F8F8BF16_MASKED

    _sanity_check_input(lhs)
    _sanity_check_input(rhs)

    lhs = _ensure_cuda(lhs)
    rhs = _ensure_cuda(rhs)

    with compile_utils.deep_gemm_execution_hook(
        expected_m, n, k, num_groups, kernel_type
    ):
        with configure_deep_gemm_num_sms(
            overlap_args.num_sms if overlap_args is not None else None
        ):
            fp4_kwargs = {}
            if recipe_a is not None:
                fp4_kwargs["recipe_a"] = recipe_a
            if recipe_b is not None:
                fp4_kwargs["recipe_b"] = recipe_b

            return deep_gemm.fp8_m_grouped_gemm_nt_masked(
                lhs,
                rhs,
                out,
                masked_m,
                expected_m,
                **_deep_gemm_backend_kwargs,
                **fp4_kwargs,
                **(
                    dict(
                        enable_overlap=True,
                        max_block_n=max_block_n,
                        signal=overlap_args.signal,
                    )
                    if overlap_args is not None
                    else {}
                ),
            )


# Fuse the group-GEMM down-projection epilogue with DeepEP combine. This is
# the C600UL group-GEMM down-projection + combine SBO path; it is intentionally
# separate from the newer single-batch-overlap implementation.
_SBO_MASK_COMBINE_OP = {}


def get_sbo_mask_combine_op(
    ep_group, num_max_tokens: int, num_topk: int, n: int, k: int
):
    key = (id(ep_group), num_max_tokens, num_topk, n, k)
    op = _SBO_MASK_COMBINE_OP.get(key)
    if op is None:
        try:
            from mctlassEx import MaskedGroupedGEMMCombine
        except ImportError as e:
            raise RuntimeError(
                "mctlassEx does not provide MaskedGroupedGEMMCombine; "
                f"cannot enable SGLANG_ENABLE_SBO_MASK_COMBINE: {e}"
            )
        op = MaskedGroupedGEMMCombine(ep_group, num_max_tokens, num_topk, n, k)
        _SBO_MASK_COMBINE_OP[key] = op
    return op


def grouped_gemm_nt_f8f8bf16_masked_combine(
    lhs: Tuple[torch.Tensor, torch.Tensor],
    rhs: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    masked_m: torch.Tensor,
    packed_recv_src_info: torch.Tensor,
    packed_recv_layout_range: torch.Tensor,
    topk_weights: torch.Tensor,
    ep_group,
    expected_m: int = 0,
    num_max_tokens: Optional[int] = None,
):
    num_groups, max_recv, k = lhs[0].shape
    _, n, _ = rhs[0].shape
    num_tokens = out.shape[0]
    num_topk = topk_weights.shape[-1]
    if num_max_tokens is None or num_max_tokens < num_tokens:
        num_max_tokens = num_tokens
    num_max_tokens = max(num_max_tokens, 1)
    op = get_sbo_mask_combine_op(ep_group, num_max_tokens, num_topk, n, k)
    return op(
        [max_recv, n, k],
        lhs[0],
        rhs[0],
        out,
        masked_m,
        packed_recv_src_info,
        packed_recv_layout_range,
        topk_weights,
        num_tokens=num_tokens,
        scale_a=lhs[1],
        scale_b=rhs[1],
        n_group=num_groups,
        is_blockwise=True,
        use_fp8=True,
        is_scale_a_1d=True,
        is_scale_b_1d=False,
        scale_a_layout="m-major",
        scale_b_layout="n-major",
    )


def grouped_gemm_nt_fp4bf16_masked(
    lhs: Tuple[torch.Tensor, torch.Tensor],
    rhs: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
):

    _sanity_check_input(lhs)
    _sanity_check_input(rhs)

    return deep_gemm.m_grouped_gemm_bf16_fp4_bf16_nt_masked(
        lhs,
        rhs,
        out,
        masked_m,
        expected_m,
    )


def grouped_gemm_nt_fp4fp8_masked(
    lhs: Tuple[torch.Tensor, torch.Tensor],
    rhs: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
) -> None:
    from deep_gemm import m_grouped_gemm_fp8_fp4_bf16_nt_masked

    return m_grouped_gemm_fp8_fp4_bf16_nt_masked(
        lhs, rhs, out, masked_m, expected_m, backend="mctlassEx"
    )


def grouped_gemm_nt_int8int8bf16_masked(
    lhs: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    rhs: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
    overlap_args: Optional[Any] = None,
    max_block_n: int = 128,
    clamp_limit: Optional[float] = None,
):
    # A Tensor is a BF16 byte carrier containing INT8 rows and FP32 scales.
    # Tuple inputs carry values and per-token scales in separate allocations.
    if not isinstance(lhs, tuple):
        lhs = (lhs.view(torch.int8), None)

    if clamp_limit is not None:
        import mctlassEx

        lhs_data, lhs_scales = lhs
        rhs_data, rhs_scales = rhs

        @lru_cache(maxsize=1)
        def get_mctlass_op():
            return mctlassEx.mctlassExHandleWrapper()

        get_mctlass_op().mctlass_masked_group_gemm(
            lhs_data,
            rhs_data,
            out,
            lhs_scales,
            rhs_scales,
            masked_m,
            torch.cuda.current_stream().cuda_stream,
        )
        return None

    if overlap_args is None:
        return deep_gemm.m_grouped_gemm_int8_int8_bf16_nt_masked(
            lhs, rhs, out, masked_m, expected_m
        )

    from mctlassEx import MaskedGroupedGEMM

    num_groups, m, _ = lhs[0].shape
    _, n, k = rhs[0].shape
    MaskedGroupedGEMM()(
        [m, n, k],
        lhs[0],
        rhs[0],
        out,
        masked_m,
        A_packed=True,
        B_packed=False,
        scale_b=rhs[1],
        signal=overlap_args.signal,
        single_batch_overlap=True,
        num_blocks=overlap_args.num_sms,
    )
    kernel_m = 128
    threshold = (n + max_block_n - 1) // max_block_n
    return kernel_m, threshold


def _ensure_cuda(
    pair: Tuple[torch.Tensor, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    return (
        pair[0].cuda() if not pair[0].is_cuda else pair[0],
        pair[1].cuda() if not pair[1].is_cuda else pair[1],
    )


def grouped_gemm_nt_bf16_masked(
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
):
    num_groups, _, k = a.shape
    _, n, _ = b.shape
    kernel_type = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_BF16_MASKED

    with compile_utils.deep_gemm_execution_hook(
        expected_m, n, k, num_groups, kernel_type
    ):
        return deep_gemm.m_grouped_bf16_gemm_nt_masked(
            a,
            b,
            d,
            masked_m,
            expected_m,
        )


def grouped_gemm_nt_f8f8bf16_contig(
    lhs: Tuple[torch.Tensor, torch.Tensor],
    rhs: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    m_indices: torch.Tensor,
    recipe_a: Optional[Tuple[int, int]] = None,
    recipe_b: Optional[Tuple[int, int]] = None,
):
    m, k = lhs[0].shape
    num_groups, n, _ = rhs[0].shape
    kernel_type = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_F8F8BF16_CONTIG

    if m == 0:
        return

    _sanity_check_input(lhs)
    _sanity_check_input(rhs)

    fp4_kwargs = {}
    if recipe_a is not None:
        fp4_kwargs["recipe_a"] = recipe_a
    if recipe_b is not None:
        fp4_kwargs["recipe_b"] = recipe_b

    with compile_utils.deep_gemm_execution_hook(m, n, k, num_groups, kernel_type):
        deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
            lhs, rhs, out, m_indices, **_deep_gemm_backend_kwargs, **fp4_kwargs
        )


def grouped_gemm_nt_bf16_contig(
    a: torch.Tensor, b: torch.Tensor, d: torch.Tensor, m_indices: torch.Tensor
):
    m, k = a.shape
    num_groups, n, _ = b.shape
    kernel_type = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_BF16_CONTIG

    with compile_utils.deep_gemm_execution_hook(m, n, k, num_groups, kernel_type):
        deep_gemm.m_grouped_bf16_gemm_nt_contiguous(a, b, d, m_indices)


def get_contiguous_layout_alignment(expected_m: int, num_groups: int) -> int:
    alignment = deep_gemm.get_mk_alignment_for_contiguous_layout()
    if isinstance(alignment, tuple):
        alignment = alignment[0]

    theoretical_alignment = getattr(
        deep_gemm, "get_theoretical_mk_alignment_for_contiguous_layout", None
    )
    if theoretical_alignment is None:
        return alignment

    per_group_m = (expected_m + num_groups - 1) // num_groups
    try:
        try:
            candidate = theoretical_alignment(per_group_m)
        except TypeError:
            candidate = theoretical_alignment(
                expected_m=expected_m, num_groups=num_groups
            )
    except Exception:
        return alignment
    return candidate if 0 < candidate <= alignment else alignment


@contextmanager
def contiguous_layout_alignment_scope(alignment: Optional[int]):
    if alignment is None:
        yield
        return

    getter = getattr(deep_gemm, "get_mk_alignment_for_contiguous_layout", None)
    setter = getattr(deep_gemm, "set_mk_alignment_for_contiguous_layout", None)
    if getter is None or setter is None:
        yield
        return

    previous = getter()
    if isinstance(previous, tuple):
        previous = previous[0]
    setter(alignment)
    try:
        yield
    finally:
        setter(previous)


def gemm_nt_f8f8bf16(
    lhs: Tuple[torch.Tensor, torch.Tensor],
    rhs: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    recipe: Optional[Tuple[int, int, int]] = None,
):
    m, k = lhs[0].shape
    n, _ = rhs[0].shape
    num_groups = 1
    kernel_type = (
        compile_utils.DeepGemmKernelType.GEMM_NT_F8F8BF16_BLOCK32
        if recipe == (1, 32, 32)
        else compile_utils.DeepGemmKernelType.GEMM_NT_F8F8BF16
    )

    _sanity_check_input(lhs)
    _sanity_check_input(rhs)

    with compile_utils.deep_gemm_execution_hook(m, n, k, num_groups, kernel_type):
        deep_gemm.fp8_gemm_nt(
            lhs,
            rhs,
            out,
            **({"recipe": recipe} if recipe is not None else {}),
            **_deep_gemm_backend_kwargs,
        )


def gemm_nt_mxfp8_f8f8bf16(
    lhs: Tuple[torch.Tensor, torch.Tensor],
    rhs: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
):
    m, k = lhs[0].shape
    n, _ = rhs[0].shape
    num_groups = 1
    kernel_type = compile_utils.DeepGemmKernelType.GEMM_NT_F8F8BF16

    _sanity_check_input(lhs)
    _sanity_check_input(rhs)

    disable_cast = lhs[1].dtype == torch.int and rhs[1].dtype == torch.int

    with compile_utils.deep_gemm_execution_hook(m, n, k, num_groups, kernel_type):
        deep_gemm.fp8_fp4_gemm_nt(
            lhs,
            rhs,
            out,
            recipe_a=(1, 32),
            recipe_b=(1, 32),
            disable_ue8m0_cast=disable_cast,
        )


def gemm_nt_bf16bf16f32(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    out: torch.Tensor,
):
    m, k = lhs.shape
    n, _ = rhs.shape
    num_groups = 1
    kernel_type = compile_utils.DeepGemmKernelType.GEMM_NT_BF16BF16F32

    with compile_utils.deep_gemm_execution_hook(m, n, k, num_groups, kernel_type):
        deep_gemm.bf16_gemm_nt(lhs, rhs, out)


def tf32_hc_prenorm_gemm(
    x: torch.Tensor,
    fn: torch.Tensor,
    out: torch.Tensor,
    sqrsum: torch.Tensor,
    num_splits: Optional[int],
):
    if x.shape[0] == 0:
        return

    # MHC prenorm can be enabled independently of the JIT GEMM wrapper.
    import deep_gemm

    deep_gemm.tf32_hc_prenorm_gemm(x, fn, out, sqrsum, num_splits=num_splits)


def tf32_hc_prenorm_gemm_dual(
    x: torch.Tensor,
    fn: torch.Tensor,
    fn2: torch.Tensor,
    out: torch.Tensor,
    out2: torch.Tensor,
    sqrsum: torch.Tensor,
    num_splits: Optional[int],
):
    if x.shape[0] == 0:
        return
    deep_gemm.tf32_hc_prenorm_gemm_dual(
        x, fn, fn2, out, out2, sqrsum, num_splits=num_splits
    )


def update_deep_gemm_config(gpu_id: int):
    # deep_gemm.set_pdl can initialize CUDA state, so run it only after the
    # scheduler/TP worker has been forked and assigned a GPU.
    if envs.SGLANG_DEEPGEMM_PDL.get() and hasattr(deep_gemm, "set_pdl"):
        deep_gemm.set_pdl(True)

    compile_utils.update_deep_gemm_config(gpu_id)


@contextmanager
def configure_deep_gemm_num_sms(num_sms):
    if num_sms is None or not ENABLE_JIT_DEEPGEMM:
        yield
    else:
        original_num_sms = deep_gemm.get_num_sms()
        deep_gemm.set_num_sms(num_sms)
        try:
            yield
        finally:
            deep_gemm.set_num_sms(original_num_sms)


def _sanity_check_input(x_fp8: Tuple[torch.Tensor, torch.Tensor]):
    if not _SANITY_CHECK:
        return

    x, x_scale = x_fp8

    if x_scale.dtype == torch.int:
        return
    if not DEEPGEMM_SCALE_UE8M0:
        return

    from sglang.srt.layers.quantization.fp8_utils import ceil_to_ue8m0

    x_scale_ceil = ceil_to_ue8m0(x_scale)
    assert torch.all(x_scale == x_scale_ceil), f"{x_scale=} {x_scale_ceil=}"
