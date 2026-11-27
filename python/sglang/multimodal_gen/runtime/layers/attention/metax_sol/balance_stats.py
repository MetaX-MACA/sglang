# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Token-axis K mean and clipped reciprocal Q/K prequantization balance."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _partial(Q, K, PQ2, PK, PK2, PQMEAN, T: tl.constexpr, N: tl.constexpr,
             QST: tl.constexpr, QSH: tl.constexpr, QSD: tl.constexpr,
             KST: tl.constexpr, KSH: tl.constexpr, KSD: tl.constexpr):
    chunk = tl.program_id(0)
    head = tl.program_id(1)
    token = chunk * 128 + tl.arange(0, 128)
    dim = tl.arange(0, 128)
    q = tl.load(Q + token[:, None] * QST + head * QSH + dim[None, :] * QSD,
                token[:, None] < T, other=0).to(tl.float32)
    k = tl.load(K + token[:, None] * KST + head * KSH + dim[None, :] * KSD,
                token[:, None] < T, other=0).to(tl.float32)
    offset = (head * N + chunk) * 128 + dim
    tl.store(PQ2 + offset, tl.sum(q * q, axis=0))
    tl.store(PQMEAN + offset, tl.sum(q, axis=0) * (1.0 / 128.0))
    tl.store(PK + offset, tl.sum(k, axis=0))
    tl.store(PK2 + offset, tl.sum(k * k, axis=0))


@triton.jit
def _reduce_partial(PQ2, PK, PK2, RQ2, RK1, RK2,
                    N: tl.constexpr, GROUPS: tl.constexpr):
    """Reduce 32 token chunks at a time to bound per-thread private storage."""
    head = tl.program_id(0)
    group = tl.program_id(1)
    chunk = group * 32 + tl.arange(0, 32)
    dim = tl.arange(0, 128)
    offset = (head * N + chunk[:, None]) * 128 + dim[None, :]
    valid = chunk[:, None] < N
    out = (head * GROUPS + group) * 128 + dim
    tl.store(RQ2 + out, tl.sum(tl.load(PQ2 + offset, valid, other=0), axis=0))
    tl.store(RK1 + out, tl.sum(tl.load(PK + offset, valid, other=0), axis=0))
    tl.store(RK2 + out, tl.sum(tl.load(PK2 + offset, valid, other=0), axis=0))


@triton.jit
def _finish(PQ2, PK, PK2, Mean, Balance, T: tl.constexpr, N: tl.constexpr,
            NP: tl.constexpr):
    head = tl.program_id(0)
    chunk = tl.arange(0, NP)
    dim = tl.arange(0, 128)
    offset = (head * N + chunk[:, None]) * 128 + dim[None, :]
    valid = chunk[:, None] < N
    q2 = tl.load(PQ2 + offset, valid, other=0)
    k1 = tl.load(PK + offset, valid, other=0)
    k2 = tl.load(PK2 + offset, valid, other=0)
    mean = tl.sum(k1, axis=0) / T
    q2_rms = tl.sum(tl.sum(q2, axis=0), axis=0) / (T * 128)
    k2_rms = tl.sum(tl.sum(k2, axis=0), axis=0) / (T * 128)
    centered_k2 = tl.maximum(k2_rms - tl.sum(mean * mean, axis=0) / 128, 0.0)
    scale = tl.sqrt(tl.sqrt(centered_k2 / tl.maximum(q2_rms, 1.0e-24)))
    tl.store(Mean + head * 128 + dim, mean)
    tl.store(Balance + head, tl.minimum(2.0, tl.maximum(0.5, scale)))


def token_balance(q: torch.Tensor, k: torch.Tensor):
    """Return K token mean, per-head balance, and Q block means."""
    tokens, heads, dim = q.shape
    if dim != 128 or k.shape != q.shape or tokens <= 0:
        raise ValueError("Q/K must share nonempty [tokens, heads, 128] shape")
    chunks = triton.cdiv(tokens, 128)
    partials = [torch.empty((heads, chunks, dim), device=q.device,
                            dtype=torch.float32) for _ in range(4)]
    mean = torch.empty((heads, dim), device=q.device, dtype=torch.float32)
    scale = torch.empty((heads,), device=q.device, dtype=torch.float32)
    _partial[(chunks, heads)](
        q, k, *partials, tokens, chunks,
        *q.stride(), *k.stride(), num_warps=4)
    # A 15 s REF2VA segment has about 1,548 chunks. Loading all chunks in
    # one Triton program spills beyond the 4 KiB/thread MACA private limit.
    if chunks > 32:
        groups = triton.cdiv(chunks, 32)
        reduced = [torch.empty((heads, groups, dim), device=q.device,
                               dtype=torch.float32) for _ in range(3)]
        _reduce_partial[(heads, groups)](
            *partials[:3], *reduced, chunks, groups, num_warps=8)
        finish_inputs = reduced
        finish_chunks = groups
    else:
        finish_inputs = partials[:3]
        finish_chunks = chunks
    _finish[(heads,)](*finish_inputs, mean, scale, tokens, finish_chunks,
                       triton.next_power_of_2(finish_chunks), num_warps=8)
    return mean, scale, partials[3]
