# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""Refine full-Q proxies where skipped-mass sensitivity predicts most error."""
from functools import lru_cache
from pathlib import Path
import importlib.util,math
import torch,triton
import triton.language as tl
from .anchor_evaluate import evaluate as anchor_evaluate

@lru_cache(None)
def load():
    spec=importlib.util.spec_from_file_location('sglang_sol_select.select_proxy',Path(__file__).with_name('select_proxy.so'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module



@triton.jit
def _expand_risk(Q,QM,A,OldLSE,ExactLSE,Stats,Norm,LSE,BStats,BNorm,BLSE,KVar,Risk,AO,O,L,
          T:tl.constexpr,H:tl.constexpr,B:tl.constexpr,AT:tl.constexpr,R:tl.constexpr,
          ST:tl.constexpr,SH:tl.constexpr,GROUPED:tl.constexpr,MAX_RISK:tl.constexpr):
    block=tl.program_id(0);h=tl.program_id(1);r=tl.arange(0,128);d=tl.arange(0,128)
    token=block*128+r;row=h*B+block
    q=tl.load(Q+token[:,None]*ST+h*SH+d[None,:]).to(tl.float32)
    qm=tl.load(QM+row*128+d).to(tl.float32)
    anchor=tl.load(A+((token//R)[:,None]*H+h)*128+d[None,:]).to(tl.float32)
    dq=q-qm[None,:]
    norm=tl.maximum(tl.load(Norm+row),1e-30);bnorm=tl.maximum(tl.load(BNorm+row),1e-30)
    mk=tl.load(Stats+row*256+d)/norm;bk=tl.load(BStats+row*256+d)/bnorm
    lc=tl.load(LSE+row)+tl.sum(dq*mk[None,:],1)*0.127517430824-7.
    lt=tl.load(BLSE+row)+tl.sum(dq*bk[None,:],1)*0.127517430824
    lb=tl.load(OldLSE+h*AT+token//R)
    lb+=tl.sum((q-anchor)*mk[None,:],1)*0.127517430824
    le=tl.load(ExactLSE+h*T+token)
    value=tl.load(AO+((token//R)[:,None]*H+h)*128+d[None,:])
    tl.store(O+((token[:,None])*H+h)*128+d[None,:],value)
    tl.store(L+h*T+token,lb)
    final=tl.maximum(lc,lb)
    rho=tl.where(final>-float('inf'),tl.exp2(lc-final),0.)
    tau=tl.where(final>-float('inf'),tl.exp2(tl.minimum(lt,lb)-final),0.)
    skip=tl.where(final>-float('inf'),1./(1.+tl.exp2(le-final-7.)),0.)
    coeff=skip*(1.-rho+tau)
    var=tl.load(KVar+h*128+d)
    error=tl.sum((q-anchor)*(q-anchor)*var[None,:],1)
    if GROUPED:
        risk=tl.sum(tl.reshape(coeff*coeff*error,(8,16)),1)/16.
        tl.store(Risk+row*8+tl.arange(0,8),risk)
    else:
        risk=tl.max(coeff*coeff*error,0) if MAX_RISK else tl.sum(coeff*coeff*error,0)/128.
        tl.store(Risk+row,risk)

@triton.jit
def _gather(Q,Indices,A,T:tl.constexpr,H:tl.constexpr,M:tl.constexpr,ST:tl.constexpr,SH:tl.constexpr,GR:tl.constexpr):
    slot=tl.program_id(0);h=tl.program_id(1);r=tl.arange(0,GR);d=tl.arange(0,128)
    block=tl.load(Indices+h*M+slot)
    q=tl.load(Q+(block*GR+r[:,None])*ST+h*SH+d[None,:])
    tl.store(A+((slot*GR+r[:,None])*H+h)*128+d[None,:],q)

@triton.jit
def _scatter(AO,AL,Indices,O,L,T:tl.constexpr,H:tl.constexpr,M:tl.constexpr,GR:tl.constexpr):
    slot=tl.program_id(0);h=tl.program_id(1);r=tl.arange(0,GR);d=tl.arange(0,128)
    block=tl.load(Indices+h*M+slot)
    value=tl.load(AO+((slot*GR+r[:,None])*H+h)*128+d[None,:])
    lse=tl.load(AL+h*(M*GR)+slot*GR+r)
    tl.store(O+((block*GR+r[:,None])*H+h)*128+d[None,:],value)
    tl.store(L+h*T+block*GR+r,lse)

@torch.no_grad()
def evaluate(q,qmean,kmean,vmean,selected,state,coarse,exact_lse,native,fraction):
    t,h,_=q.shape;b=t//128
    m=max(1,math.ceil(b*fraction))
    proxy,lse,aux=anchor_evaluate(q,kmean,vmean,selected,native,16,state,True,return_aux=True,expand=False)
    risk=torch.empty((h,b),device=q.device,dtype=torch.float32)
    variance=kmean.square().mean(1).contiguous()
    ao=proxy;proxy=torch.empty((t,h,128),device=q.device,dtype=q.dtype)
    full_lse=torch.empty((h,t),device=q.device,dtype=torch.float32)
    _expand_risk[(b,h)](q,qmean,aux['anchors'],lse,exact_lse,*state[:3],*coarse,variance,risk,
        ao,proxy,full_lse,t,h,b,aux['at'],8,q.stride(0),q.stride(1),False,False,num_warps=4)
    lse=full_lse
    indices=risk.topk(m,dim=-1,sorted=False).indices.int()
    aq=torch.empty((m*128,h,128),device=q.device,dtype=torch.bfloat16)
    _gather[(m,h)](q,indices,aq,t,h,m,q.stride(0),q.stride(1),128,num_warps=4)
    q8=torch.empty((h,m*128,128),device=q.device,dtype=torch.float8_e4m3fn)
    qs=torch.empty((h,m),device=q.device,dtype=torch.float32)
    native.run_quant_q_only(aq.data_ptr(),q8.data_ptr(),qs.data_ptr(),0,m*128,h,aq.stride(1),aq.stride(0),128**-.5*math.log2(math.e))
    out=torch.empty_like(aq);olse=torch.empty((h,m*128),device=q.device,dtype=torch.float32)
    load().run(indices.data_ptr(),q8.data_ptr(),aux['k8'].data_ptr(),aux['v8'].data_ptr(),qs.data_ptr(),aux['ks'].data_ptr(),aux['vs'].data_ptr(),
        selected.data_ptr(),out.data_ptr(),olse.data_ptr(),m*128,aux['pt'],b,h,out.stride(1),out.stride(0),0)
    _scatter[(m,h)](out,olse,indices,proxy,lse,t,h,m,128,num_warps=4)
    return proxy,lse
