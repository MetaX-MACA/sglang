"""Exact tie-ordered 384-to-6 sqrtsoftplus routing for the C600U text/VL gate."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from sglang.srt.layers.moe.topk import _RENORMALIZE_SUM_EPSILON


@triton.jit
def _select(
    S,
    B,
    V,
    IDS,
    W,
    I,
    IMAGE: tl.constexpr,
    EPS: tl.constexpr,
    WS: tl.constexpr,
    IS: tl.constexpr,
    SORT: tl.constexpr,
    NORMALIZE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, 512)
    k = tl.arange(0, 8)
    x = tl.load(S + row * 384 + col, col < 384, other=0.0)
    use_alt = tl.load(IDS + row) == IMAGE
    bias = tl.load(tl.where(use_alt, V + col, B + col), col < 384, other=0.0)
    scores = libdevice.sqrt(tl.where(x > 20.0, x, libdevice.log1p(libdevice.exp(x))))
    s = scores + bias
    s = tl.where(s == s, s, float("inf"))
    # Canonicalize signed zero and order floating-point bits numerically.
    raw = tl.where(s == 0.0, 0.0, s).to(tl.uint32, bitcast=True)
    ordered = tl.where((raw & 0x80000000) != 0, ~raw, raw ^ 0x80000000)
    keys = (ordered.to(tl.uint64) << 32) | (512 - col).to(tl.uint64)
    keys = tl.where(col < 384, keys, 0).to(tl.uint64)
    if SORT:
        best = tl.topk(keys, 8)
        indices = 512 - (best & 1023).to(tl.int32)
    else:
        indices = tl.full((8,), 0, tl.int32)
        for slot in tl.static_range(6):
            best = tl.max(keys, 0)
            who = 512 - (best & 1023).to(tl.int32)
            indices = tl.where(k == slot, who, indices)
            keys = tl.where(col == who, 0, keys).to(tl.uint64)
    values = tl.where(k < 6, tl.gather(scores, indices, axis=0), 0.0)
    if NORMALIZE:
        # Match the released one-warp MACA reduction order for six winners.
        # Resorting these six positive terms changes FP32 router weights.
        first = tl.full((1,), 0, tl.float32)
        for slot in tl.static_range(4):
            first += tl.gather(values, tl.full((1,), slot, tl.int32), axis=0)
        last = tl.gather(values, tl.full((1,), 4, tl.int32), axis=0) + tl.gather(
            values, tl.full((1,), 5, tl.int32), axis=0
        )
        values = tl.div_rn(values, (first + last) + EPS)
    tl.store(W + row * WS + k, values, k < 6)
    tl.store(I + row * IS + k, indices, k < 6)


def run(mlp, scores, ids, weights, experts, warps=1, sort=False, normalize=True):
    _select[(scores.shape[0],)](
        scores,
        mlp.gate.e_score_correction_bias,
        mlp.gate.e_score_correction_bias_vl,
        ids,
        weights,
        experts,
        mlp.config.image_token_id,
        _RENORMALIZE_SUM_EPSILON,
        weights.stride(0),
        experts.stride(0),
        sort,
        normalize,
        num_warps=warps,
    )
