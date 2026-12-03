# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
import triton
import triton.language as tl

@triton.jit
def _centroids(K,V,Mean,F,T:tl.constexpr,H:tl.constexpr,B:tl.constexpr,BP:tl.constexpr,Real:tl.constexpr,
               KST:tl.constexpr,KSH:tl.constexpr,VST:tl.constexpr,VSH:tl.constexpr):
    j=tl.program_id(0);h=tl.program_id(1);r=tl.arange(0,128);d=tl.arange(0,128)
    token=j*128+r;valid=(token<Real)&(j<B)
    k=tl.load(K+token[:,None]*KST+h*KSH+d[None,:],valid[:,None],other=0.).to(tl.float32)
    v=tl.load(V+token[:,None]*VST+h*VSH+d[None,:],valid[:,None],other=0.).to(tl.float32)
    mean=tl.load(Mean+h*128+d)
    k=(k-mean[None,:]).to(tl.bfloat16).to(tl.float32)
    n=tl.maximum(tl.sum(valid.to(tl.float32),0),1.)
    km=tl.sum(tl.where(valid[:,None],k,0.),0)/n;vm=tl.sum(v,0)/n
    tl.store(F+(h*BP+j)*256+d,km);tl.store(F+(h*BP+j)*256+128+d,vm)


@triton.jit
def _samples(K,V,Mean,Centroid,F,T:tl.constexpr,H:tl.constexpr,B:tl.constexpr,BP:tl.constexpr,TK:tl.constexpr,R:tl.constexpr,
             Real:tl.constexpr,KST:tl.constexpr,KSH:tl.constexpr,VST:tl.constexpr,VSH:tl.constexpr):
    s=tl.program_id(0)*32+tl.arange(0,32);h=tl.program_id(1);d=tl.arange(0,128)
    j=s//R;phase=(j*37+h*17)%(128//R);token=j*128+(s%R)*(128//R)+phase
    valid=(s<B*R)&(token<Real)
    k=tl.load(K+token[:,None]*KST+h*KSH+d[None,:],valid[:,None],other=0.).to(tl.float32)
    v=tl.load(V+token[:,None]*VST+h*VSH+d[None,:],valid[:,None],other=0.).to(tl.float32)
    mean=tl.load(Mean+h*128+d)
    k=(k-mean[None,:]).to(tl.bfloat16).to(tl.float32)
    km=tl.load(Centroid+(h*BP+j[:,None])*256+d[None,:],j[:,None]<B,other=0.)
    vm=tl.load(Centroid+(h*BP+j[:,None])*256+128+d[None,:],j[:,None]<B,other=0.)
    off=(h*TK+s[:,None]).to(tl.int64)*256+d[None,:]
    tl.store(F+off,tl.where(valid[:,None],k-km,0.),s[:,None]<TK)
    tl.store(F+off+128,tl.where(valid[:,None],v-vm,0.),s[:,None]<TK)


