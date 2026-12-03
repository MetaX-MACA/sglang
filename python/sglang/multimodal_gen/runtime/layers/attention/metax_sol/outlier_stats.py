# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""One K/V load: centroids, V absolute-MAX token, runner-up and concentration."""
import torch,triton
import triton.language as tl

@triton.jit
def _scan(K,V,Mean,VS,C,Radius,Indices,Stats,Candidates,Deltas,NC:tl.constexpr,Real:tl.constexpr,B:tl.constexpr,BP:tl.constexpr,
          KST:tl.constexpr,KSH:tl.constexpr,VST:tl.constexpr,VSH:tl.constexpr):
    j=tl.program_id(0);h=tl.program_id(1);r=tl.arange(0,128);d=tl.arange(0,128)
    token=j*128+r;valid=(token<Real)&(j<B)
    k=tl.load(K+token[:,None]*KST+h*KSH+d[None,:],valid[:,None],other=0.).to(tl.float32)
    v=tl.load(V+token[:,None]*VST+h*VSH+d[None,:],valid[:,None],other=0.).to(tl.float32)
    mean=tl.load(Mean+h*128+d)
    k=(k-mean[None,:]).to(tl.bfloat16).to(tl.float32)
    n=tl.maximum(tl.sum(valid.to(tl.float32),0),1.)
    km=tl.sum(tl.where(valid[:,None],k,0.),0)/n;vm=tl.sum(v,0)/n
    tl.store(C+(h*BP+j)*256+d,km);tl.store(C+(h*BP+j)*256+128+d,vm)
    rowmax=tl.max(tl.abs(v),1)
    index=tl.argmax(tl.where(valid,rowmax,-float('inf')),0)
    m1=tl.max(rowmax,0);m2=tl.max(tl.where(valid&(r!=index),rowmax,0.),0)
    # Raw absolute-MAX identity is retained even if centered/norm ranks differ.
    star=tl.load(V+(j*128+index)*VST+h*VSH+d,j<B,other=0.).to(tl.float32)
    residual=tl.where(valid[:,None],v-vm[None,:],0.)
    energy=tl.sum(tl.sum(residual*residual,1),0)
    star_energy=tl.sum((star-vm)*(star-vm),0)
    concentration=star_energy/tl.maximum(energy,1e-20)
    delta=tl.max(tl.abs(star-vm),0)
    if NC:
        available=tl.where(valid,rowmax,-float('inf'))
        for slot in tl.static_range(NC):
            pos=tl.argmax(available,0)
            candidate=tl.load(V+(j*128+pos)*VST+h*VSH+d,j<B,other=0.).to(tl.float32)
            deviation=tl.max(tl.abs(candidate-vm),0)
            tl.store(Candidates+(h*B+j)*NC+slot,pos,j<B)
            tl.store(Deltas+(h*B+j)*NC+slot,deviation,j<B)
            available=tl.where(r==pos,-float('inf'),available)
    radius=448.*tl.load(VS+h*B+j,j<B,other=0.)+tl.max(tl.abs(vm),0)
    tl.store(Radius+h*B+j,radius,j<B);tl.store(Indices+h*B+j,index,j<B)
    for s in tl.static_range(6):
        value=m1 if s==0 else m2 if s==1 else concentration if s==2 else delta if s==3 else tl.sum(tl.sum(tl.abs(v),1),0)/(n*128.) if s==4 else tl.sqrt(energy/(n*128.))
        tl.store(Stats+(h*B+j)*6+s,value,j<B)

def prepare(k,v,mean,vs,real,candidate_count=0):
    t,h,_=k.shape;b=t//128;bp=triton.cdiv(b,256)*256
    c=torch.empty((h,bp,256),device=k.device,dtype=torch.float32)
    radius=torch.empty((h,b),device=k.device,dtype=torch.float32)
    indices=torch.empty((h,b),device=k.device,dtype=torch.int32)
    stats=torch.empty((h,b,6),device=k.device,dtype=torch.float32)
    candidates=torch.empty((h,b,candidate_count),device=k.device,dtype=torch.int32) if candidate_count else indices
    deltas=torch.empty((h,b,candidate_count),device=k.device,dtype=torch.float32) if candidate_count else stats
    _scan[(bp,h)](k,v,mean,vs,c,radius,indices,stats,candidates,deltas,candidate_count,real,b,bp,k.stride(0),k.stride(1),v.stride(0),v.stride(1),num_warps=4)
    result=(c,radius,indices,stats)
    return (*result,(candidates,deltas)) if candidate_count else result
