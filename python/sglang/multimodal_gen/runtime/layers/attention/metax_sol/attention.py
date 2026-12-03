# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""K8 / response16 SOL attention with configurable local protection SOL attention for MiniMax-H3."""
from functools import lru_cache
import importlib.util
import math
import logging
from pathlib import Path
from types import SimpleNamespace

import torch
import triton
from .balance_stats import token_balance
from .quantize import _quantize_and_pool
from .pilot import pilot_scores_and_threshold, compact_rows
from .outlier_stats import prepare as prepare_outliers
from .sampled_probe import prepare as prepare_sampled
from .dual_quality import response_refine
from .routing import _all_swaps, _compact_bounds
from .fused_stats import prepare as prepare_stats
from .quant_i8 import prepare as quant_dense
from .adaptive_proxy import evaluate as evaluate_proxy
from .fused_final import apply as blend

RESPONSE_WEIGHT = 1e-3
LOCAL_K_RADIUS = 16


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(None)
def native():
    logging.getLogger(__name__).debug('SOL effective SOL_ALL_SWAP_RESPONSE_WEIGHT=%.9g', RESPONSE_WEIGHT)
    logging.getLogger(__name__).debug('SOL effective SOL_LOCAL_K_RADIUS=%d window_blocks=%d', LOCAL_K_RADIUS, 2*LOCAL_K_RADIUS+1)
    logging.getLogger(__name__).debug('SOL effective memory_optimized=true policy=release_consumed_temporaries')
    module = load('sglang_sol_online.sol_attn_fp8', 'online.so')
    return SimpleNamespace(**dict(vars(module)), ear_fused_proxy=True,
                           ear_adaptive_grouped=False, experiment_risk_max=False)


@lru_cache(None)
def selected_kernel():
    return load('sglang_sol_selected.sol_attn_fp8', 'sol_attn_fp8.so')


def run_exact(module, *args):
    try:
        return module.run(*args)
    except RuntimeError as error:
        if 'out of memory' not in str(error).lower():
            raise
        logging.getLogger(__name__).warning('Native SOL workspace OOM: release unused PyTorch cache and retry once')
        torch.cuda.empty_cache()
        return module.run(*args)


@torch.no_grad()
def attention(q, k, v, *, real_tokens, tau=-0.37):
    if not math.isfinite(tau):
        raise ValueError('sparse_tau must be finite')
    tokens, heads, dim = q.shape
    if q.shape != k.shape or q.shape != v.shape or dim != 128 or tokens % 128:
        raise ValueError('SOL requires matching padded BF16 [T,H,128] Q/K/V')
    blocks = tokens // 128
    log2_scale = 128**-0.5 * math.log2(math.e)
    backend = native()
    mean_k, balance, q_mean = token_balance(q, k)
    q8, qs, _, k8, ks, k_pool, v8, vs = _quantize_and_pool(
        q, k, v, log2_scale, mean_k=mean_k, balance=balance,
        block_q_mean=q_mean, center_q=True)
    del q8, k8, _  # Selected exact attention requantizes Q/K as INT8.
    centroid, route_radius, vmax, outliers, extra = prepare_outliers(
        k, v, mean_k, vs, real_tokens, candidate_count=4)
    vscale = vs.amax(-1).contiguous()
    backend.run_quant_v_head(v.data_ptr(), v8.data_ptr(), vs.data_ptr(), vscale.data_ptr(),
                            tokens, heads, v.stride(1), v.stride(0))
    pilot, threshold = pilot_scores_and_threshold(q_mean, k_pool, tau)
    indices, counts = compact_rows(pilot, threshold)
    positions = torch.arange(blocks, device=q.device)
    selected = ((pilot > threshold.unsqueeze(-1)) |
                ((positions[:, None]-positions[None, :]).abs() <= 1)).contiguous()
    if real_tokens < tokens:
        from .tail_exact import promote
        promote(selected, indices, counts)
    score = pilot * balance[:, None, None] * log2_scale
    delta, probe, sampled, _, _, peak = prepare_sampled(
        q, k, q_mean, mean_k, qs, ks, score, real_tokens,
        samples=8, peaks=3, route_radius=route_radius, route_power=2.,
        return_context=True, vmax_indices=vmax, vmax_replace=False)
    peak = (None, peak[1])  # Response screening uses only extrema indices.
    del _  # Sampled key GEMM input has already been consumed.
    response_refine(q, k, q_mean, mean_k, centroid, route_radius, probe[0], extra, peak,
                    RESPONSE_WEIGHT)
    del extra, route_radius, vmax, outliers
    swaps = torch.empty((heads, blocks), device=q.device, dtype=torch.int32)
    _all_swaps[(heads*blocks,)](probe[0], selected, swaps, blocks,
                               triton.next_power_of_2(blocks), real_tokens < tokens,
                               num_warps=4)
    minimum = torch.empty((heads, blocks), device=q.device, dtype=torch.float32)
    offset = torch.empty_like(minimum)
    tile = triton.next_power_of_2(blocks)
    _compact_bounds[(heads*blocks,)](selected, probe[1], probe[2], indices, counts,
        minimum, offset, blocks, tile, Radius=LOCAL_K_RADIUS, num_warps=4 if tile <= 512 else 8)
    log_mass = probe[3]
    del probe, swaps, positions, pilot, threshold
    state, vmean, coarse = prepare_stats(q, k, v, selected, delta, qs, ks, mean_k,
        real_tokens, bounds=(minimum, offset), sampled=sampled, log_mass=log_mass,
        samples=8, kmean=k_pool*balance[:, None, None], score=score,
        centroid=centroid)
    del sampled, log_mass, score, centroid, peak, qs, ks, minimum, offset
    exact = torch.empty_like(q)
    exact_lse = torch.empty((heads, tokens), device=q.device, dtype=torch.float32)
    dense_q, dense_k, dense_qs, dense_ks = quant_dense(q, k, mean_k)
    run_exact(selected_kernel(), 46,
        dense_q.data_ptr(), dense_k.data_ptr(), v8.data_ptr(),
        dense_qs.data_ptr(), dense_ks.data_ptr(), vs.data_ptr(),
        indices.data_ptr(), counts.data_ptr(), delta.data_ptr(),
        exact.data_ptr(), exact_lse.data_ptr(), tokens, tokens, heads, blocks,
        exact.stride(1), exact.stride(0), state[-1].data_ptr(), real_tokens)
    proxy, proxy_lse = evaluate_proxy(q, q_mean, k_pool*balance[:, None, None],
                                     vmean, selected, state, coarse, exact_lse,
                                     backend, 1/8)
    return blend(q, q_mean, proxy, proxy_lse, state, coarse, exact, exact_lse)
