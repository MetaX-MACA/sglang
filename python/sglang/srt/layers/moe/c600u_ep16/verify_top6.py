from typing import Optional, Tuple
import math
import torch
import triton
import mcoplib.triton_sglang_moe_fused_gate as _vendor


def gate_int64(
    scores: torch.Tensor,
    bias: Optional[torch.Tensor],
    topk: int,
    scoring_func: str = "sigmoid",
    num_fused_shared_experts: int = 0,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    apply_routed_scaling_factor_on_output: bool = False,
    moe_softcapping: float = 0.0,
    num_expert_group: int = 1,
    topk_group: int = 1,
    *,
    bias_alt: Optional[torch.Tensor] = None,
    input_ids: Optional[torch.Tensor] = None,
    bias_alt_token_id: Optional[int] = None,
    num_token_non_padded: Optional[torch.Tensor] = None,
    renormalize_epsilon: float = 0.0,
    packed_out: Optional[torch.Tensor] = None,
    sqrtsoftplus_log1p: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """FP32 standalone router with stable expert IDs and optional fused outputs.

    Supports SGLang 0.5.21 call signatures without the native CUDA JIT loader.
    NaN ranking and NaN group sums map to -1e30 (sqrtsoftplus_log1p maps
    expert NaNs to +inf). Exact reduction order targets Torch 2.10/MACA 3.8;
    native SGLang integration and other backend versions require validation.
    """
    if not _vendor._HAS_LIBDEVICE:
        raise RuntimeError(
            "The exact MACA router requires triton.language.extra.libdevice"
        )
    scoring_func_int = _vendor._SCORING_FUNC_MAP.get(scoring_func.lower())
    assert scoring_func_int is not None, (
        f"Unknown scoring_func '{scoring_func}', must be one of {list(_vendor._SCORING_FUNC_MAP.keys())}"
    )
    assert scores.dtype in (
        torch.float32,
        torch.float16,
        torch.bfloat16,
    ), "scores must be float32/float16/bfloat16"
    assert scores.ndim == 2, "scores must be 2D"
    if bias is None:
        assert scoring_func.lower() == "softmax", (
            "bias is required for non-softmax routing"
        )
    else:
        assert bias.dtype in (
            torch.float32,
            torch.float16,
            torch.bfloat16,
        ), "bias must be float32/float16/bfloat16"
        assert bias.ndim == 1, "bias must be 1D"
        assert scores.size(1) == bias.size(0), (
            "scores and bias must have same num_experts"
        )
    assert scores.is_cuda, "scores must be a CUDA/MACA tensor"
    assert scores.size(1) > 0, "num_experts must be positive"
    assert isinstance(topk, int) and not isinstance(topk, bool), (
        "topk must be an integer"
    )
    assert isinstance(num_fused_shared_experts, int) and num_fused_shared_experts >= 0
    assert topk > num_fused_shared_experts, "topk must be > num_fused_shared_experts"
    assert topk - num_fused_shared_experts <= scores.size(1), (
        "routed topk exceeds num_experts"
    )
    assert isinstance(num_expert_group, int) and num_expert_group >= 1
    assert isinstance(topk_group, int) and 1 <= topk_group <= num_expert_group
    assert scores.size(1) % num_expert_group == 0
    if num_expert_group > 1:
        assert scores.size(1) // num_expert_group >= 2, (
            "groups need at least two experts"
        )
        assert topk - num_fused_shared_experts <= topk_group * (
            scores.size(1) // num_expert_group
        )
    if bias is not None:
        assert bias.device == scores.device, "bias must be on the scores device"
    assert math.isfinite(moe_softcapping) and moe_softcapping >= 0
    assert math.isfinite(renormalize_epsilon) and renormalize_epsilon >= 0
    if routed_scaling_factor is None:
        routed_scaling_factor = 1.0
    assert math.isfinite(routed_scaling_factor)
    if num_fused_shared_experts:
        assert routed_scaling_factor > 0, (
            "shared expert normalization needs positive scale"
        )
    if bias_alt is not None:
        assert input_ids is not None, "bias_alt requires input_ids"
        assert bias_alt.device == scores.device and bias_alt.ndim == 1
        assert bias_alt.dtype in (torch.float32, torch.float16, torch.bfloat16)
    if input_ids is not None:
        assert input_ids.device == scores.device and input_ids.dtype in (
            torch.int32,
            torch.int64,
        )
        assert isinstance(bias_alt_token_id, int)
    if num_token_non_padded is not None:
        assert num_token_non_padded.device == scores.device
        assert num_token_non_padded.numel() == 1 and num_token_non_padded.dtype in (
            torch.int32,
            torch.int64,
        )
    if input_ids is not None:
        assert bias_alt is not None and bias_alt_token_id is not None
        assert bias is not None and bias_alt.shape == bias.shape
        assert input_ids.shape == (scores.size(0),)
    if packed_out is not None:
        assert packed_out.device == scores.device, (
            "packed_out must be on the scores device"
        )
        assert packed_out.dtype == torch.int32, "packed_out must be int32"
        assert scores.size(1) + num_fused_shared_experts <= 65536, (
            "packed expert IDs must fit in 16 bits"
        )
        assert packed_out.shape == (scores.size(0), topk), (
            "packed_out must be [M, topk]"
        )
        # A contiguous destination excludes overlapping writes and broadcast views.
        assert packed_out.is_contiguous(), "packed_out must be contiguous"
    if routed_scaling_factor is None:
        routed_scaling_factor = 1.0

    # K3 radix-select fast path (guarded for standalone / MACA builds)
    if (
        _vendor._HAS_RADIX
        and scoring_func.lower() == "sigmoid"
        and num_fused_shared_experts == 0
        and num_expert_group <= 1
        and moe_softcapping == 0.0
        and input_ids is None
        and num_token_non_padded is None
        and renormalize_epsilon == 0.0
        and packed_out is None
        and bias is not None
        and bias.stride(0) == 1
    ):
        radix_args = (
            scores,
            bias,
            topk,
            renormalize,
            routed_scaling_factor,
            apply_routed_scaling_factor_on_output,
        )
        # Keep disabled on C600-U/MACA if native radix kernel is not desired:
        if False and _vendor.moe_route_radix.covered(scores, bias, topk):
            return _vendor.moe_route_radix.route_radix(*radix_args, sorted=False)

    # The scoring contract is FP32. Separating conversion avoids excessive
    # private-memory allocation in the MACA fused BF16 softmax lowering.
    if scoring_func_int == 2 and scores.dtype != torch.float32:
        scores = scores.float()

    M, N = scores.shape
    K = topk
    K_routed = topk - num_fused_shared_experts
    if num_expert_group > 1:
        assert N % num_expert_group == 0, "num_experts must be divisible by group count"
        assert 1 <= topk_group <= num_expert_group, "invalid topk_group"
    experts_per_group = N // num_expert_group
    BLOCK_G = triton.next_power_of_2(num_expert_group)

    weights = torch.empty((M, K), dtype=torch.float32, device=scores.device)
    indices = torch.empty((M, K), dtype=torch.int64, device=scores.device)
    if M == 0:
        return weights, indices

    sum_vector, sum_width, _sum_height = _vendor._selected_sum_config(M, K_routed)

    BLOCK_N = triton.next_power_of_2(N)  # 256 -> 256, 384 -> 512
    BLOCK_K = triton.next_power_of_2(K)  # 6 -> 8, 8 -> 8
    use_bitonic = False
    log_n = BLOCK_N.bit_length() - 1  # exact: BLOCK_N is a power of two

    # Autotuned grid over BLOCK_M
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]),)
    use_pdl = False
    if use_pdl and scoring_func_int == 1 and N == 384 and K == 6 and M <= 8:
        arch = _vendor.get_jit_cuda_arch()
        if arch is not None:
            use_pdl = (arch.major, arch.minor) != (10, 3)
    extra = {"launch_pdl": True} if use_pdl else {}

    _unused_i32 = _vendor._dummy_i32(scores.device)
    _vendor._router_triton_kernel[grid](
        scores,
        bias if bias is not None else scores,
        bias_alt if bias_alt is not None else _unused_i32,
        input_ids if input_ids is not None else _unused_i32,
        num_token_non_padded if num_token_non_padded is not None else _unused_i32,
        weights,
        indices,
        packed_out if packed_out is not None else _unused_i32,
        M,
        float(routed_scaling_factor),
        1.0 / float(routed_scaling_factor) if num_fused_shared_experts else 1.0,
        float(moe_softcapping),
        1.0 / float(moe_softcapping) if moe_softcapping else 1.0,
        N=N,
        K=K,
        K_ROUTED=K_routed,
        SUM_VECTOR=sum_vector,
        SUM_WIDTH=sum_width,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        N_GROUP=num_expert_group,
        TOPK_GROUP=topk_group,
        EXPERTS_PER_GROUP=experts_per_group,
        BLOCK_G=BLOCK_G,
        SCORING_FUNC=scoring_func_int,
        SQRTSOFTPLUS_LOG1P=bool(sqrtsoftplus_log1p),
        USE_LIBDEVICE=_vendor._HAS_LIBDEVICE,
        HAS_SOFTCAP=bool(moe_softcapping != 0.0),
        RENORMALIZE=bool(renormalize),
        APPLY_SCALE=bool(apply_routed_scaling_factor_on_output),
        HAS_BIAS=bias is not None,
        HAS_TOKEN_BIAS=input_ids is not None,
        BIAS_ALT_TOKEN_ID=bias_alt_token_id if bias_alt_token_id is not None else 0,
        HAS_PADDING=num_token_non_padded is not None,
        HAS_PACKED=packed_out is not None,
        RENORMALIZE_EPSILON=float(renormalize_epsilon),
        USE_PDL=use_pdl,
        USE_BITONIC=use_bitonic,
        LOGN=log_n,
        stride_bias=bias.stride(0) if bias is not None else 0,
        stride_bias_alt=bias_alt.stride(0) if bias_alt is not None else 0,
        stride_input_ids=input_ids.stride(0) if input_ids is not None else 0,
        stride_sm=scores.stride(0),
        stride_sn=scores.stride(1),
        stride_wm=weights.stride(0),
        stride_wk=weights.stride(1),
        stride_im=indices.stride(0),
        stride_ik=indices.stride(1),
        stride_pm=packed_out.stride(0) if packed_out is not None else 0,
        stride_pk=packed_out.stride(1) if packed_out is not None else 0,
        enable_fp_fusion=False,
        **extra,
    )
    return weights, indices


def verify_routes(
    model_layer, activations, logits, forward_batch, location, kwargs, bucket
):
    selector = model_layer.topk
    cfg = getattr(selector, "topk_config", None)
    nvalid = forward_batch.moe_num_token_non_padded()
    direct_ids = bucket in (6, 12) or activations.shape[0] in (32, 128)
    if (
        not direct_ids
        or cfg is None
        or kwargs
        or location is not None
        or cfg.scoring_func != "sqrtsoftplus"
        or cfg.top_k != 6
        or cfg.custom_routing_function is not None
        or cfg.num_shared_topk_slots
        or getattr(selector, "enable_waterfill", False)
    ):
        return selector(
            activations,
            logits,
            num_token_non_padded=nvalid,
            expert_location_dispatch_info=location,
            **kwargs,
        )
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    weights, ids = gate_int64(
        logits,
        cfg.correction_bias_for_dtype(logits.dtype),
        topk=6,
        scoring_func=cfg.scoring_func,
        renormalize=cfg.renormalize,
        routed_scaling_factor=cfg.routed_scaling_factor,
        apply_routed_scaling_factor_on_output=cfg.apply_routed_scaling_factor_on_output,
        sqrtsoftplus_log1p=cfg.sqrtsoftplus_log1p,
        num_token_non_padded=nvalid,
    )
    return StandardTopKOutput(weights, ids, logits)
