# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
import torch,triton
import triton.language as tl
@triton.jit
def _final(Q,QM,Old,OldLSE,Stats,Norm,LSE,BStats,BNorm,BLSE,Out,OutLSE,Exact,ExactLSE,
           T:tl.constexpr,H:tl.constexpr,B:tl.constexpr,
           QST:tl.constexpr,QSH:tl.constexpr,QSD:tl.constexpr,GAMMA:tl.constexpr):
    r=tl.program_id(0)*64+tl.arange(0,64);h=tl.program_id(1);i=h*B+tl.program_id(0)//2
    d=tl.arange(0,128)
    q=tl.load(Q+r[:,None]*QST+h*QSH+d[None,:]*QSD,r[:,None]<T,other=0).to(tl.float32)
    qm=tl.load(QM+i*128+d);dq=q-qm[None,:]
    norm=tl.maximum(tl.load(Norm+i),1e-30);bnorm=tl.maximum(tl.load(BNorm+i),1e-30)
    mk=tl.load(Stats+i*256+d)/norm;mv=tl.load(Stats+i*256+128+d)/norm
    bk=tl.load(BStats+i*256+d)/bnorm;bv=tl.load(BStats+i*256+128+d)/bnorm
    lc=tl.load(LSE+i)+tl.sum(dq*mk[None,:],1)*0.127517430824-7.
    lt=tl.load(BLSE+i)+tl.sum(dq*bk[None,:],1)*0.127517430824
    lb=tl.load(OldLSE+h*T+r,r<T,other=-float('inf'))
    final=tl.maximum(lc,lb)
    rho=tl.where(final>-float('inf'),tl.exp2(lc-final),0.)
    tau=tl.where(final>-float('inf'),tl.exp2(tl.minimum(lt,lb)-final),0.)
    old=tl.load(Old+(r[:,None]*H+h)*128+d[None,:],r[:,None]<T,other=0).to(tl.float32)
    value=old+rho[:,None]*(mv[None,:]-old)+GAMMA*tau[:,None]*(old-bv[None,:])
    value=tl.where(final[:,None]>-float('inf'),value,0.)
    value=value.to(tl.bfloat16).to(tl.float32)
    exact=tl.load(Exact+(r[:,None]*H+h)*128+d[None,:],r[:,None]<T,other=0.).to(tl.float32)
    lex=tl.load(ExactLSE+h*T+r,r<T,other=0.)
    present=(final>-1e10)&(final<1e10)
    weight=tl.where(present,1./(1.+tl.exp((lex-final-7.)*0.6931471805599453)),0.)
    value=tl.where(present[:,None],value,exact)
    result=exact+weight[:,None]*(value-exact)
    tl.store(Out+(r[:,None]*H+h)*128+d[None,:],result,r[:,None]<T)


@torch.no_grad()
def apply(q,qmean,proxy,proxy_lse,state,coarse,exact,exact_lse,gamma=1.):
    t,h,_=q.shape;b=t//128;out=torch.empty_like(proxy)
    _final[(triton.cdiv(t,64),h)](q,qmean,proxy,proxy_lse,*state[:3],*coarse,out,proxy_lse,exact,exact_lse,t,h,b,*q.stride(),gamma,num_warps=4)
    return out
