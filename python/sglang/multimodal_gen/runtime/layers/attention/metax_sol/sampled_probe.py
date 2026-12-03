# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""Direct stratified BF16 scores; no complete Q-mean score matrix."""
import math
import torch,triton
import triton.language as tl
@triton.jit
def _keys(K,Mean,KS,Out,T:tl.constexpr,H:tl.constexpr,B:tl.constexpr,R:tl.constexpr,S:tl.constexpr,
          ST:tl.constexpr,SH:tl.constexpr):
    s=tl.program_id(0)*32+tl.arange(0,32);h=tl.program_id(1);d=tl.arange(0,128)
    j=s//R;phase=(j*37+h*17)%(128//R);token=j*128+(s%R)*(128//R)+phase
    k=tl.load(K+token[:,None]*ST+h*SH+d[None,:],s[:,None]<B*R,other=0.).to(tl.float32)
    mean=tl.load(Mean+h*128+d)
    # Preserve the baseline center-then-BF16, scale-then-BF16 sequence.
    k=(k-mean[None,:]).to(tl.bfloat16).to(tl.float32)
    scale=tl.load(KS+h*B+j,j<B,other=1.)
    k=k/scale[:,None]
    slot=j*S+s%R
    tl.store(Out+(h*(B*S)+slot[:,None])*128+d[None,:],k,s[:,None]<B*R)
@triton.jit
def _extremes(K,Mean,QSMean,KS,Out,Indices,VIndices,T:tl.constexpr,H:tl.constexpr,B:tl.constexpr,R:tl.constexpr,S:tl.constexpr,
              REAL:tl.constexpr,ST:tl.constexpr,SH:tl.constexpr,VMAX:tl.constexpr,REPLACE:tl.constexpr,P:tl.constexpr):
    j=tl.program_id(0);h=tl.program_id(1);r=tl.arange(0,128);d=tl.arange(0,128)
    token=j*128+r;valid=token<REAL
    k=tl.load(K+token[:,None]*ST+h*SH+d[None,:]).to(tl.float32)
    mean=tl.load(Mean+h*128+d);q=tl.load(QSMean+h*128+d)
    centered=(k-mean[None,:]).to(tl.bfloat16).to(tl.float32)
    norm=tl.sum(centered*centered,1);projection=tl.sum(centered*q[None,:],1)
    i0=tl.argmax(tl.where(valid,norm,-float('inf')),0)
    i1=tl.argmax(tl.where(valid,projection,-float('inf')),0)
    i2=tl.argmin(tl.where(valid,projection,float('inf')),0)
    scale=tl.load(KS+h*B+j)
    vi=tl.load(VIndices+h*B+j) if VMAX else 0
    for e in tl.static_range(P):
        index=i0 if e==0 else i1 if e==1 else vi if REPLACE or e==3 else i2
        tl.store(Indices+(h*B+j)*P+e,index)
        value=tl.load(K+(j*128+index)*ST+h*SH+d).to(tl.float32)
        value=(value-mean).to(tl.bfloat16).to(tl.float32)/scale
        tl.store(Out+(h*(B*S)+j*S+R+e)*128+d,value)
@triton.jit
def _probe(Sample,QS,KS,Pool,Error,Low,High,LogMass,Packed,Radius,B:tl.constexpr,R:tl.constexpr,S:tl.constexpr,RS:tl.constexpr,J:tl.constexpr,Power:tl.constexpr):
    row=tl.program_id(0);h=row//B;j=tl.program_id(1)*J+tl.arange(0,J);r=tl.arange(0,RS)
    raw=tl.load(Sample+(row.to(tl.int64)*B+j[:,None])*S+r[None,:],(j[:,None]<B)&(r[None,:]<S),other=0.).to(tl.float32)
    if S!=R:
        tl.store(Packed+(row.to(tl.int64)*B+j[:,None])*R+r[None,:],raw,(j[:,None]<B)&(r[None,:]<R))
    qs=tl.load(QS+row);ks=tl.load(KS+h*B+j,j<B,other=1.)
    a=raw*qs*ks[:,None];b=tl.load(Pool+row.to(tl.int64)*B+j,j<B,other=0.)
    uniform_peak=tl.max(tl.where(r[None,:]<R,a,-float('inf')),1)
    peak=tl.max(tl.where(r[None,:]<S,a,-float('inf')),1);m=tl.maximum(peak,b)
    ea=tl.exp2(a-m[:,None]);eb=tl.exp2(b-m)
    error=tl.sum(tl.where(r[None,:]<R,(ea-eb[:,None])*(ea-eb[:,None]),0.),1)/R
    bulk=tl.sum(tl.where(r[None,:]<R,ea,0.),1)/R
    if S!=R:
        use_peak=peak>uniform_peak
        ep=tl.exp2(peak-m)
        mass=tl.where(use_peak,ep+127.*bulk,128.*bulk)
        error=tl.where(use_peak,((ep-eb)*(ep-eb)+127.*error)/128.,error)
    else:mass=128.*bulk
    log_error=tl.where(error>0.,2*m+tl.log2(error),-float('inf'))
    if Power!=0.:
        radius=tl.load(Radius+h*B+j,j<B,other=1.)
        log_error=log_error+Power*tl.log2(tl.maximum(radius,1e-10))
    tl.store(Error+row.to(tl.int64)*B+j,log_error,j<B)
    tl.store(Low+row.to(tl.int64)*B+j,0.,j<B)
    tl.store(High+row.to(tl.int64)*B+j,peak,j<B)
    tl.store(LogMass+row.to(tl.int64)*B+j,m+tl.log2(mass),j<B)
def prepare(q,k,qmean,mean,qs,ks,pooled,real,samples=8,peaks=0,route_radius=None,route_power=0.,return_context=False,vmax_indices=None,vmax_replace=False):
    vmax=vmax_indices is not None
    if vmax and not vmax_replace:peaks+=1
    t,h,_=q.shape;b=t//128;r=samples;s=r+peaks
    key=torch.empty((h,b*s,128),device=q.device,dtype=torch.bfloat16)
    _keys[(triton.cdiv(b*r,32),h)](k,mean,ks,key,t,h,b,r,s,k.stride(0),k.stride(1),num_warps=4)
    if peaks:
        assert peaks in (3,4)
        indices=torch.empty((h,b,peaks),device=q.device,dtype=torch.int32)
        qglobal=qmean.mean(1).contiguous()
        _extremes[(b,h)](k,mean,qglobal,ks,key,indices,vmax_indices if vmax else qs,t,h,b,r,s,real,k.stride(0),k.stride(1),vmax,vmax_replace,peaks,num_warps=4)
    qm=(qmean.to(torch.bfloat16).float()/qs[:,:,None]).to(torch.bfloat16)
    sample=torch.empty((h,b,b*s),device=q.device,dtype=torch.bfloat16)
    # baddbmm's alpha precedes output rounding, so use it directly.
    torch.baddbmm(sample,qm,key.transpose(1,2),beta=0,alpha=128**-.5*math.log2(math.e),out=sample)
    error=torch.empty_like(pooled);low=torch.empty_like(pooled);high=torch.empty_like(pooled);mass=torch.empty_like(pooled)
    packed=torch.empty((h,b,b*r),device=q.device,dtype=torch.bfloat16) if peaks else sample
    _probe[(h*b,triton.cdiv(b,512))](sample,qs,ks,pooled,error,low,high,mass,packed,route_radius if route_radius is not None else qs,b,r,s,triton.next_power_of_2(s),512,route_power,num_warps=4)
    # Only metadata consumers see this view. The INT8 dense operator and the
    # sampled statistics never dereference the full-matrix pointer.
    dummy=torch.empty((h,b,1),device=q.device,dtype=torch.bfloat16).expand(h,b,t)
    return dummy,(error,low,high,mass),packed,qm,key,(sample,indices) if return_context else None
