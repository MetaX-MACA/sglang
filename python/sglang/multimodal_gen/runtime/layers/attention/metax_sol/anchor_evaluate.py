# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""Compressed native proxy with optional first-order mass correction."""
from functools import lru_cache
from pathlib import Path
import importlib.util,math
import torch,triton
import triton.language as tl
from sglang.multimodal_gen.runtime.layers.attention.metax_sol.quantize import _quantize_and_pool

@lru_cache(None)
def load():
    spec=importlib.util.spec_from_file_location('sglang_sol_anchor.anchor_proxy',Path(__file__).with_name('anchor_proxy.so'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

@triton.jit
def _queries(Q,A,T:tl.constexpr,H:tl.constexpr,AT:tl.constexpr,R:tl.constexpr,ST:tl.constexpr,SH:tl.constexpr):
    g=tl.program_id(0)*32+tl.arange(0,32);h=tl.program_id(1)
    r=tl.arange(0,R);d=tl.arange(0,128)
    token=g[:,None,None]*R+r[None,:,None]
    value=tl.load(Q+token*ST+h*SH+d[None,None,:],token<T,other=0.).to(tl.float32)
    mean=tl.sum(value,1)/R
    tl.store(A+(g[:,None]*H+h)*128+d[None,:],mean,g[:,None]<AT)

@triton.jit
def _expand(Q,A,AO,AL,Stats,Norm,O,L,T:tl.constexpr,H:tl.constexpr,R:tl.constexpr,AT:tl.constexpr,
            ST:tl.constexpr,SH:tl.constexpr,SCALE:tl.constexpr,LINEAR:tl.constexpr):
    token=tl.program_id(0)*64+tl.arange(0,64);h=tl.program_id(1);d=tl.arange(0,128)
    group=token//R
    value=tl.load(AO+(group[:,None]*H+h)*128+d[None,:],token[:,None]<T,other=0.)
    lse=tl.load(AL+h*AT+group,token<T,other=-float('inf'))
    if LINEAR:
        q=tl.load(Q+token[:,None]*ST+h*SH+d[None,:],token[:,None]<T,other=0.).to(tl.float32)
        anchor=tl.load(A+(group[:,None]*H+h)*128+d[None,:],token[:,None]<T,other=0.).to(tl.float32)
        row=h*(T//128)+token//128
        norm=tl.maximum(tl.load(Norm+row,token<T,other=1.),1e-30)
        km=tl.load(Stats+row[:,None]*256+d[None,:],token[:,None]<T,other=0.)/norm[:,None]
        lse+=tl.sum((q-anchor)*km,1)*SCALE
    tl.store(O+(token[:,None]*H+h)*128+d[None,:],value,token[:,None]<T)
    tl.store(L+h*T+token,lse,token<T)

@torch.no_grad()
def evaluate(q,kmean,vmean,selected,native,groups,state,linear,return_aux=False,expand=True):
    t,h,_=q.shape;b=t//128;r=128//groups;at=triton.cdiv(b*groups,128)*128
    anchors=torch.empty((at,h,128),device=q.device,dtype=torch.bfloat16)
    _queries[(triton.cdiv(at,32),h)](q,anchors,t,h,at,r,q.stride(0),q.stride(1),num_warps=4)
    aq=torch.empty((h,at,128),device=q.device,dtype=torch.float8_e4m3fn)
    aqs=torch.empty((h,at//128),device=q.device,dtype=torch.float32)
    scale=128**-.5*math.log2(math.e)
    native.run_quant_q_only(anchors.data_ptr(),aq.data_ptr(),aqs.data_ptr(),0,at,h,anchors.stride(1),anchors.stride(0),scale)
    pt=triton.cdiv(b,128)*128
    pk=torch.nn.functional.pad(kmean.permute(1,0,2).to(torch.bfloat16),(0,0,0,0,0,pt-b)).contiguous()
    pv=torch.nn.functional.pad(vmean.to(torch.bfloat16),(0,0,0,0,0,pt-b)).contiguous()
    _,_,_,k8,ks,_,v8,vs=_quantize_and_pool(pk,pk,pv,1.)
    aout=torch.empty_like(anchors);alse=torch.empty((h,at),device=q.device,dtype=torch.float32)
    run=load().run
    run(groups,aq.data_ptr(),k8.data_ptr(),v8.data_ptr(),aqs.data_ptr(),ks.data_ptr(),vs.data_ptr(),
        selected.data_ptr(),aout.data_ptr(),alse.data_ptr(),at,pt,b,h,aout.stride(1),aout.stride(0),0)
    if not expand:return aout,alse,dict(anchors=anchors,at=at,k8=k8,ks=ks,v8=v8,vs=vs,pt=pt)
    out=torch.empty((t,h,128),device=q.device,dtype=torch.bfloat16)
    lse=torch.empty((h,t),device=q.device,dtype=torch.float32)
    _expand[(triton.cdiv(t,64),h)](q,anchors,aout,alse,state[0],state[1],out,lse,
        t,h,r,at,q.stride(0),q.stride(1),scale,linear,num_warps=4)
    if return_aux:return out,lse,dict(anchors=anchors,at=at,k8=k8,ks=ks,v8=v8,vs=vs,pt=pt)
    return out,lse
