"""SGLang DSv4.1 prefill integration of Mega mHC.

Credit: DeepSeek's DeepGEMM project provides the fused Mega mHC kernel.
https://github.com/deepseek-ai/DeepGEMM
"""

from functools import cache
from inspect import signature

import torch

from sglang.srt.utils import is_maca


@cache
def _glm_kernel_parameters():
    try:
        from deep_gemm import mega_mhc

        params = signature(mega_mhc).parameters
        backend = params.get("backend")
        if (
            backend is not None
            and backend.default == "maca_c"
            and {"shifted_prev_mix", "new_prev_mix", "y_bf16"}.issubset(params)
        ):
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
    weight,
    rms_eps,
    hc_eps,
    norm_eps,
    sinkhorn_iters,
    y_fp8=None,
    y_gemm_sf=None,
    moe_input=None,
):
    """Update the residual, collapse with carried pre, and compute next stats.

    The collapse uses ``pre`` from the preceding sublayer, not the new pre
    produced from the updated residual. Preserve this DSv4.1 shifted ordering.
    Used by the opt-in SM10x prefill path. Before CUDA graph capture, warm up
    on the capture stream to initialize DeepGEMM's per-stream barriers.
    ``y_fp8`` / ``y_gemm_sf`` also receive the normed rows as a DeepGEMM MXFP8 pair.
    """
    import deep_gemm

    rows, hidden = x.shape
    hc = residual.shape[1]
    updated = torch.empty_like(residual)
    normalized = torch.empty_like(x)
    next_pre = torch.empty((rows, hc, 1), device=x.device, dtype=torch.float32)
    next_post = torch.empty_like(next_pre)
    next_comb = torch.empty_like(comb)
    y_routed_sf = y_shared_sf = None
    shared_sf_block_m = 0
    if moe_input is not None:
        assert y_fp8 is None
        y_fp8, y_routed_sf, y_shared_sf, shared_sf_block_m = moe_input
    deep_gemm.mega_mhc(
        x=x,
        residual=residual,
        shifted_prev_mix=pre.unsqueeze(-1),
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
        rmsnorm_weight=weight,
        rmsnorm_eps=norm_eps,
        rmsnorm_scale=1.0,
        new_residual=updated,
        new_prev_mix=next_pre,
        new_post_mix=next_post,
        new_comb_res_mix=next_comb,
        y_bf16=normalized,
        y_fp8=y_fp8,
        y_gemm_sf=y_gemm_sf,
        y_routed_sf=y_routed_sf,
        y_shared_sf=y_shared_sf,
        shared_sf_block_m=shared_sf_block_m,
    )
    return updated, normalized, (next_pre.squeeze(-1), next_post.squeeze(-1), next_comb)


def mhc_mega_boundary_maca(
    x,
    residual,
    pre,
    post,
    comb,
    fn,
    scale,
    base,
    norm_weight,
    rms_eps,
    hc_eps,
    norm_eps,
    sinkhorn_iters,
    *,
    fused_quant=False,
    packed_quant=False,
    packed_size=None,
    c600u_fp8=False,
):
    """MACA adapter for DeepGEMM's fused Mega-mHC pre/post boundary.

    Runs the post update, Sinkhorn mixing for the next hyper-connection,
    RMSNorm, optional per-token INT8 quantization, and optional direct DeepEP
    packed-row emission (``y_quant_pack``) in one ``maca_c`` launch.
    GLM supplies no shifted pre-mix. Decline before launching if the
    installed backend lacks its normal-mode or requested output interface.
    """
    normal_mode = pre is None
    native_pack = True
    if normal_mode:
        if not is_maca() or (packed_quant and not fused_quant):
            return None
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
    if not normal_mode:
        pre = pre.contiguous()
    post = post.contiguous()
    comb = comb.contiguous()
    fn = fn.contiguous()
    scale = scale.contiguous()
    base = base.contiguous()
    norm_weight = norm_weight.contiguous()
    if norm_weight.dtype != torch.bfloat16:
        norm_weight = norm_weight.bfloat16()

    updated = torch.empty_like(residual)
    normalized = torch.empty_like(x)
    next_post = torch.empty((rows, hc, 1), device=x.device, dtype=torch.float32)
    next_pre = None if normal_mode else torch.empty_like(next_post)
    next_comb = torch.empty_like(comb)

    if fused_quant or packed_quant:
        y_int8 = torch.empty((rows, hidden), device=x.device, dtype=torch.int8)
        y_int8_scale = torch.empty((rows,), device=x.device, dtype=torch.float32)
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
        packed = torch.empty((rows, packed_size), device=x.device, dtype=torch.bfloat16)

    optional_outputs = {}
    if not normal_mode or fused_quant:
        optional_outputs.update(y_int8=y_int8, y_int8_scale=y_int8_scale)
    if native_pack:
        optional_outputs["y_quant_pack"] = packed

    if c600u_fp8:
        from sglang.srt.layers.moe.c600u_ep16.mhc_input import allocate

        handoff = allocate(normalized)
        optional_outputs.update(y_fp8=handoff.values, y_gemm_sf=handoff.words)
        # Preserve the v1 layer-boundary Tensor contract. The consumer can use
        # these buffers only while it has this exact row layout.
        normalized._c600u_fp8 = (handoff.values, handoff.words)
    deep_gemm.mega_mhc(
        x=x,
        residual=residual,
        shifted_prev_mix=None if normal_mode else pre.unsqueeze(-1),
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
        rmsnorm_eps=norm_eps,
        rmsnorm_scale=1.0,
        new_residual=updated,
        new_prev_mix=next_pre,
        new_post_mix=next_post,
        new_comb_res_mix=next_comb,
        y_bf16=normalized,
        backend="maca_c",
        **optional_outputs,
    )
    if normal_mode and packed_quant and not native_pack:
        # DeepEP rows consist of H INT8 values, one FP32 scale and padding.
        row_bytes = packed.view(torch.uint8)
        row_bytes[:, :hidden].copy_(y_int8.view(torch.uint8))
        scale_bytes = y_int8_scale.view(rows, 1).view(torch.uint8)
        row_bytes[:, hidden : hidden + 4].copy_(scale_bytes)
        row_bytes[:, hidden + 4 :].zero_()
    return (
        updated,
        normalized,
        y_int8,
        y_int8_scale,
        packed,
        (
            None if normal_mode else next_pre.squeeze(-1),
            next_post.squeeze(-1),
            next_comb,
        ),
    )
