# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""Blockwise signed INT8 Q/K quantization; no tensor layout copies."""
import math
import torch,triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
@triton.jit
def _quant(X,Mean,Y,S,T:tl.constexpr,H:tl.constexpr,ST:tl.constexpr,SH:tl.constexpr,
           CENTER:tl.constexpr,SCALE:tl.constexpr):
    b=tl.program_id(0);h=tl.program_id(1);r=tl.arange(0,128);d=tl.arange(0,128)
    x=tl.load(X+(b*128+r[:,None])*ST+h*SH+d[None,:]).to(tl.float32)
    if CENTER:x-=tl.load(Mean+h*128+d)[None,:]
    maximum=tl.max(tl.max(tl.abs(x),1),0)
    scale=tl.maximum(maximum/127.,1e-8)
    y=libdevice.nearbyint(x/scale).to(tl.int8)
    tl.store(Y+(h*T+b*128+r[:,None])*128+d[None,:],y)
    tl.store(S+h*(T//128)+b,scale*SCALE)
def prepare(q,k,mean):
    t,h,_=q.shape
    q8=torch.empty((h,t,128),device=q.device,dtype=torch.int8);k8=torch.empty_like(q8)
    qs=torch.empty((h,t//128),device=q.device,dtype=torch.float32);ks=torch.empty_like(qs)
    _quant[(t//128,h)](q,mean,q8,qs,t,h,q.stride(0),q.stride(1),False,128**-.5*math.log2(math.e),num_warps=4)
    _quant[(t//128,h)](k,mean,k8,ks,t,h,k.stride(0),k.stride(1),True,1.,num_warps=4)
    return q8,k8,qs,ks
