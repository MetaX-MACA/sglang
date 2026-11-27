# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""Optional MiniMax-H3 Q/K Norm+RoPE producer in Ulysses send layout."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

@triton.jit
def _epilogue(y,Rows,Dim,QW,KW,Rope,Kind,H:tl.constexpr,T:tl.constexpr,EPS:tl.constexpr):
    if Kind<2:
        w=tl.load(tl.where(Kind==0,QW,KW)+Dim)
        r=tl.rsqrt(tl.sum(y*y,1)/128.+EPS)
        z=((y*r[:,None])*w[None,:]).to(tl.bfloat16).to(tl.float32)
        partner=tl.where(Dim<48,Dim+48,tl.where(Dim<96,Dim-48,Dim))
        swapped=tl.gather(z,tl.broadcast_to(partner[None,:],z.shape),1)
        c=tl.load(Rope+Rows[:,None]*96+(Dim[None,:]%48),(Rows[:,None]<T)&(Dim[None,:]<96),other=1).to(tl.float32)
        s=tl.load(Rope+Rows[:,None]*96+48+(Dim[None,:]%48),(Rows[:,None]<T)&(Dim[None,:]<96),other=0).to(tl.float32)
        a=(z*c).to(tl.bfloat16).to(tl.float32)
        b=(swapped*s).to(tl.bfloat16).to(tl.float32)
        y=tl.where(Dim[None,:]<96,a+tl.where(Dim[None,:]<48,-b,b),z)
    return y


@triton.jit
def _norm_pack_kernel(Y, QW, KW, Rope, Pos, Out,
                      T: tl.constexpr, H: tl.constexpr, WORLD: tl.constexpr,
                      RT: tl.constexpr, EPS: tl.constexpr, BM: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    dim = tl.arange(0, 128)
    ph = tl.program_id(1)
    head = ph % H
    kind = ph // H
    y = tl.load(Y + rows[:, None] * (3 * H * 128) + ph * 128 + dim[None, :],
                rows[:, None] < T, other=0).to(tl.float32)
    position = tl.load(Pos + rows, rows < T, other=0)
    y = _epilogue(y, position, dim, QW, KW, Rope, kind, H, RT, EPS)
    local_heads: tl.constexpr = H // WORLD
    destination = head // local_heads
    local_head = head % local_heads
    out_slot = ((destination * T + rows[:, None]) * local_heads + local_head) * 384
    tl.store(Out + out_slot + kind * 128 + dim[None, :], y, rows[:, None] < T)


def norm_pack(qkv: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor,
              rope: torch.Tensor, positions: torch.Tensor, eps: float,
              world_size: int) -> torch.Tensor:
    """Return BF16 [destination, local_row, local_head, Q|K|V]."""
    rows, triples, heads, dim = qkv.shape
    if (triples != 3 or dim != 128 or heads % world_size or
            qkv.dtype != torch.bfloat16 or not qkv.is_contiguous() or
            rope.dtype != torch.bfloat16 or rope.shape[-1] != 96 or
            not rope.is_contiguous() or positions.numel() != rows or
            not positions.is_contiguous()):
        raise ValueError('unsupported H3 fused Norm+Ulysses pack shape/layout')
    output = torch.empty((world_size, rows, heads // world_size, 384),
                         device=qkv.device, dtype=qkv.dtype)
    _norm_pack_kernel[(triton.cdiv(rows, 32), 3 * heads)](
        qkv, qw, kw, rope, positions, output,
        rows, heads, world_size, rope.shape[0], eps, 32,
        num_warps=4, enable_fp_fusion=False)
    return output
