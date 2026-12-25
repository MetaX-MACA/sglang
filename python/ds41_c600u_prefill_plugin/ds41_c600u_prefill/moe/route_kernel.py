"""C600U tiling of the framework's original 384-expert, top-6 scoring kernel."""

import triton
import triton.language as tl
import torch
from sglang.kernels.ops.moe.moe_fused_gate import _router_triton_kernel, _dummy_i32
from sglang.srt.layers.moe.topk import _RENORMALIZE_SUM_EPSILON


@triton.jit(do_not_specialize=["rows"])
def _route(
    S,
    B,
    V,
    IDS,
    W,
    I,
    rows,
    IMAGE: tl.constexpr,
    EPS: tl.constexpr,
    STRIDE: tl.constexpr,
):
    _router_triton_kernel(
        S,
        B,
        V,
        IDS,
        None,
        W,
        I,
        None,
        rows,
        1.5,
        0.0,
        384,
        6,
        6,
        1,
        512,
        8,
        1,
        1,
        384,
        1,
        1,
        True,
        False,
        True,
        False,
        True,
        True,
        IMAGE,
        False,
        False,
        EPS,
        False,
        1,
        1,
        1,
        384,
        1,
        STRIDE,
        1,
        STRIDE,
        1,
        0,
        0,
    )


def exact(mlp, scores, ids, packed):
    rows = len(scores)
    if packed:
        data = torch.empty((rows, 12), dtype=torch.int32, device=scores.device)
        w, i = data[:, :6].view(torch.float32), data[:, 6:]
    else:
        data = torch.empty((2, rows, 6), dtype=torch.int32, device=scores.device)
        w, i = data[0].view(torch.float32), data[1]
    _route[(rows,)](
        scores,
        mlp.gate.e_score_correction_bias,
        mlp.gate.e_score_correction_bias_vl,
        ids,
        w,
        i,
        rows,
        mlp.config.image_token_id,
        _RENORMALIZE_SUM_EPSILON,
        12 if packed else 6,
        num_warps=1,
    )
    return data, w, i


def select(mlp, scores, ids, weights, experts, tile, warps):
    rows = scores.shape[0]
    bias = mlp.gate.e_score_correction_bias
    alternate = mlp.gate.e_score_correction_bias_vl
    _router_triton_kernel[(triton.cdiv(rows, tile),)](
        scores,
        bias,
        alternate,
        ids,
        None,
        weights,
        experts,
        _dummy_i32(scores.device),
        rows,
        1.5,
        0.0,
        N=384,
        K=6,
        K_ROUTED=6,
        BLOCK_M=tile,
        BLOCK_N=512,
        BLOCK_K=8,
        N_GROUP=1,
        TOPK_GROUP=1,
        EXPERTS_PER_GROUP=384,
        BLOCK_G=1,
        SCORING_FUNC=1,
        SQRTSOFTPLUS_LOG1P=True,
        HAS_SOFTCAP=False,
        RENORMALIZE=True,
        APPLY_SCALE=False,
        HAS_BIAS=True,
        HAS_TOKEN_BIAS=True,
        BIAS_ALT_TOKEN_ID=mlp.config.image_token_id,
        HAS_PADDING=False,
        HAS_PACKED=False,
        RENORMALIZE_EPSILON=_RENORMALIZE_SUM_EPSILON,
        USE_PDL=False,
        stride_bias=bias.stride(0),
        stride_bias_alt=alternate.stride(0),
        stride_input_ids=ids.stride(0),
        stride_sm=scores.stride(0),
        stride_sn=scores.stride(1),
        stride_wm=weights.stride(0),
        stride_wk=weights.stride(1),
        stride_im=experts.stride(0),
        stride_ik=experts.stride(1),
        stride_pm=0,
        stride_pk=0,
        num_warps=warps,
    )
