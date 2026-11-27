# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""Copy strided Q/K/V and generate the B tail.

Ulysses splits [T,H,384] into Q/K/V views with head stride 384,
whereas a local projection has head stride 128. Honor every input stride.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def _prepare(Q,K,V,OQ,OK,OV,N:tl.constexpr,P:tl.constexpr,H:tl.constexpr,
             QS:tl.constexpr,QH:tl.constexpr,QD:tl.constexpr,
             KS:tl.constexpr,KH:tl.constexpr,KD:tl.constexpr,
             VS:tl.constexpr,VH:tl.constexpr,VD:tl.constexpr,BL:tl.constexpr):
    i=tl.program_id(0)*BL+tl.arange(0,BL)
    t=i//(H*128);h=(i//128)%H;d=i%128
    src=tl.where(t<N,t,N-1-((t-N)*97)%min(N,4096))
    q=tl.load(Q+t*QS+h*QH+d*QD,(i<P*H*128)&(t<N),other=0)
    k=tl.load(K+src*KS+h*KH+d*KD,i<P*H*128,other=0)
    v=tl.load(V+src*VS+h*VH+d*VD,i<P*H*128,other=0)
    tl.store(OQ+i,q,i<P*H*128);tl.store(OK+i,k,i<P*H*128);tl.store(OV+i,v,i<P*H*128)

def prepare(q,k,v):
    if q.ndim!=3 or q.shape!=k.shape or q.shape!=v.shape or q.shape[-1]!=128 or q.shape[0]==0:
        raise ValueError("prepare requires matching nonempty [T,H,128] Q/K/V")
    n,h,d=q.shape;p=triton.cdiv(n,128)*128
    outputs=[torch.empty((p,h,d),device=q.device,dtype=q.dtype) for _ in range(3)]
    _prepare[(triton.cdiv(p*h*d,1024),)](q,k,v,*outputs,n,p,h,*q.stride(),*k.stride(),*v.stride(),1024,num_warps=4)
    return outputs
