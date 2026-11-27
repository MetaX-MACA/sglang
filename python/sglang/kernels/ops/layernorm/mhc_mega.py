# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""MACA adapter for DeepGEMM's fused Mega-mHC pre/post boundary.

The MACA-C backend performs the post update, Sinkhorn mixing for the next
hyper-connection, RMSNorm, and optional per-token INT8 quantization in one
launch. The W4A8 path consumes the INT8 row directly; other consumers receive
the BF16 normalized row.
"""

from functools import cache
from inspect import signature

import torch


@cache
def _glm_kernel_parameters():
    try:
        from deep_gemm import mega_mhc

        params = signature(mega_mhc).parameters
        backend = params.get("backend")
        if backend is not None and backend.default == "maca_c":
            return params
    except (ImportError, TypeError, ValueError):
        pass
    return {}


def mhc_mega_boundary(
    x,
    residual,
    pre,
    post,
    comb,
    fn,
    scale,
    base,
    norm,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    fused_quant=False,
    packed_quant=False,
    packed_size=None,
    norm_weight=None,
):
    # GLM uses normal mode, without the shifted pre-mix carried by DSV4.
    normal_mode = pre is None
    native_pack = True
    if normal_mode:
        params = _glm_kernel_parameters()
        if not params or (
            fused_quant and not {"y_int8", "y_int8_scale"}.issubset(params)
        ):
            return None
        native_pack = "y_quant_pack" in params
    import deep_gemm

    rows, hidden = x.shape
    hc = residual.shape[1]
    if hc != 4 or hidden % 512 != 0:
        raise NotImplementedError(
            "MACA Mega-mHC requires hc_mult=4 and hidden divisible by 512, "
            f"got hc_mult={hc}, hidden={hidden}"
        )

    x = x.contiguous()
    residual = residual.contiguous()
    if pre is not None:
        pre = pre.contiguous()
    post = post.contiguous()
    comb = comb.contiguous()
    fn = fn.contiguous()
    scale = scale.contiguous()
    base = base.contiguous()
    if norm_weight is None:
        norm_weight = norm.weight
    norm_weight = norm_weight.contiguous()
    if norm_weight.dtype != torch.bfloat16:
        norm_weight = norm_weight.bfloat16()

    updated = torch.empty_like(residual)
    normalized = torch.empty_like(x)
    next_post = torch.empty((rows, hc, 1), device=x.device, dtype=torch.float32)
    next_pre = None if normal_mode else torch.empty_like(next_post)
    next_comb = torch.empty_like(comb)

    if fused_quant or packed_quant:
        y_int8 = torch.empty(
            (rows, hidden), device=x.device, dtype=torch.int8
        )
        y_int8_scale = torch.empty(
            (rows,), device=x.device, dtype=torch.float32
        )
    else:
        y_int8 = None
        y_int8_scale = None

    packed = None
    if packed_quant:
        if packed_size is None or packed_size * 2 < hidden + 4:
            raise ValueError(
                "packed_quant requires a DeepEP packed size covering "
                f"{hidden} INT8 bytes plus one FP32 scale, got {packed_size} "
                "BF16 elements"
            )
        if (packed_size * 2) % 16:
            raise ValueError(
                "packed_quant requires a 16-byte aligned DeepEP row pitch, "
                f"got {packed_size * 2} bytes"
            )
        # MACA-C writes the dispatch row directly: INT8 values, the FP32
        # per-token scale and padding to the caller-provided row pitch.
        packed = torch.empty(
            (rows, packed_size), device=x.device, dtype=torch.bfloat16
        )

    optional_outputs = {}
    if not normal_mode or fused_quant:
        optional_outputs.update(y_int8=y_int8, y_int8_scale=y_int8_scale)
    if native_pack:
        optional_outputs["y_quant_pack"] = packed
    deep_gemm.mega_mhc(
        x=x,
        residual=residual,
        shifted_prev_mix=pre.unsqueeze(-1) if pre is not None else None,
        post_mix=post.unsqueeze(-1),
        comb_res_mix=comb,
        fn=fn,
        mix_scales=scale,
        mix_bases=base,
        hc_mult=hc,
        hc_norm_eps=rms_eps,
        hc_pre_eps=hc_eps,
        hc_post_scale=2.0,
        sinkhorn_eps=hc_eps,
        num_sinkhorn_iters=sinkhorn_iters,
        rmsnorm_weight=norm_weight,
        rmsnorm_eps=norm.variance_epsilon,
        rmsnorm_scale=1.0,
        new_residual=updated,
        new_prev_mix=next_pre,
        new_post_mix=next_post,
        new_comb_res_mix=next_comb,
        y_bf16=normalized,
        **optional_outputs,
    )

    if normal_mode and fused_quant:
        y_int8_scale = y_int8_scale.view(rows, 1)
        if packed is not None and not native_pack:
            packed_bytes = packed.view(torch.uint8)
            packed_bytes[:, :hidden].copy_(y_int8.view(torch.uint8))
            packed_bytes[:, hidden : hidden + 4].copy_(y_int8_scale.view(torch.uint8))
            packed_bytes[:, hidden + 4 :].zero_()
    if packed_quant:
        # This is the tuple consumed by the existing DSV4 DeepEP MoE path:
        # packed transport storage, BF16 router/shared input, INT8 expert input.
        layer_input = (packed, normalized, (y_int8, y_int8_scale))
    elif fused_quant:
        layer_input = (y_int8, y_int8_scale, normalized)
    else:
        layer_input = normalized
    return (
        updated,
        layer_input,
        next_pre.squeeze(-1) if next_pre is not None else None,
        next_post.squeeze(-1),
        next_comb,
    )
