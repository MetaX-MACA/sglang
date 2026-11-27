# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""Separate value-amplitude and query-response detectors, with bounded scratch.

All scores are unnormalized squared exponential-weight errors in log2 space.
The response detector uses a head-wide V radius: a small-V key can still change
the denominator and therefore change the weight of a large-V selected key.
"""
import math
import torch,triton
import triton.language as tl

L2S=0.127517430824




@triton.jit
def _queries_block(Q,QM,A,Indices,B:tl.constexpr,H:tl.constexpr,NA:tl.constexpr,
                   QST:tl.constexpr,QSH:tl.constexpr):
    i=tl.program_id(0);h=tl.program_id(1);r=tl.arange(0,128);d=tl.arange(0,128)
    q=tl.load(Q+(i*128+r[:,None])*QST+h*QSH+d[None,:])
    qm=tl.load(QM+(h*B+i)*128+d)
    dq=q.to(tl.float32)-qm[None,:]
    norm=tl.sum(dq*dq,1)
    pos=tl.argmax(tl.reshape(norm,(NA,128//NA)),1)+tl.arange(0,NA)*(128//NA)
    target=i*128+pos
    chosen=tl.load(Q+target[:,None]*QST+h*QSH+d[None,:])
    slot=i*NA+tl.arange(0,NA)
    tl.store(A+(h*(B*NA)+slot[:,None])*128+d[None,:],chosen)
    tl.store(Indices+(h*B+i)*NA+tl.arange(0,NA),target)



@triton.jit
def _candidate_keys(K,Mean,C,VI,KI,Keys,B:tl.constexpr,BP:tl.constexpr,
                    KST:tl.constexpr,KSH:tl.constexpr):
    h=tl.program_id(1);slot=tl.program_id(0)*32+tl.arange(0,32)
    j=slot//8;c=slot%8;d=tl.arange(0,128)
    vi=tl.load(VI+(h*B+j)*4+tl.minimum(c,3),j<B,other=0)
    ki=tl.load(KI+(h*B+j)*4+tl.minimum(tl.maximum(c-4,0),2),j<B,other=0)
    token=j*128+tl.where(c<4,vi,ki)
    mean=tl.load(Mean+h*128+d)
    key=tl.load(K+token[:,None]*KST+h*KSH+d[None,:],j[:,None]<B,other=0.).to(tl.float32)
    key=(key-mean[None,:]).to(tl.bfloat16)
    km=tl.load(C+(h*BP+j[:,None])*256+d[None,:],j[:,None]<B,other=0.).to(tl.bfloat16)
    key=tl.where(c[:,None]==7,km,key)
    tl.store(Keys+(h*(B*8)+slot[:,None])*128+d[None,:],key,j[:,None]<B)

@triton.jit
def _screen(Scores,HeadRadius,Approx,Error,B:tl.constexpr,NA:tl.constexpr,J:tl.constexpr,START:tl.constexpr,SCORE_ROWS:tl.constexpr,
            LogWeight:tl.constexpr,UPDATE:tl.constexpr,RMS:tl.constexpr):
    row=tl.program_id(0);i=row+START;h=tl.program_id(1);j=tl.program_id(2)*J+tl.arange(0,J)
    a=tl.arange(0,NA);c=tl.arange(0,8)
    offset=(h*(SCORE_ROWS*NA)+row*NA+a[:,None,None]).to(tl.int64)*(B*8)+j[None,:,None]*8+c[None,None,:]
    score=tl.load(Scores+offset,j[None,:,None]<B,other=0.).to(tl.float32)
    peak=tl.max(tl.where(c[None,None,:]<7,score,-float('inf')),2)
    bulk=tl.sum(tl.where(c[None,None,:]==7,score,0.),2)
    if RMS:
        shift=tl.max(tl.maximum(peak,bulk),0)
        diff=tl.maximum(tl.exp2(peak-shift[None,:])-tl.exp2(bulk-shift[None,:]),0.)
        loge=2.*shift+tl.log2(tl.maximum(tl.sum(diff*diff,0)/NA,1e-30))-7.
    else:
        shift=tl.maximum(peak,bulk)
        diff=tl.maximum(tl.exp2(peak-shift)-tl.exp2(bulk-shift),0.)
        loge=tl.max(2.*shift+2.*tl.log2(tl.maximum(diff,1e-30)),0)-14.
    radius=tl.load(HeadRadius+h)
    loge+=2.*tl.log2(tl.maximum(radius,1e-10))+LogWeight
    off=(h*B+i).to(tl.int64)*B+j
    tl.store(Approx+off,tl.where(j<B-1,loge,-float('inf')),j<B)
    if UPDATE:
        old=tl.load(Error+off,j<B,other=-float('inf'))
        tl.store(Error+off,tl.maximum(old,loge),j<B-1)


def response_refine(q,k,qmean,mean,centroid,radius,error,extra,peak_context,weight):
    t,h,_=q.shape;b=t//128;anchors=16
    head_radius=radius.amax(-1).contiguous()
    aq=torch.empty((h,b*anchors,128),device=q.device,dtype=torch.bfloat16)
    indices=torch.empty((h,b,anchors),device=q.device,dtype=torch.int32)
    _queries_block[(b,h)](q,qmean,aq,indices,b,h,anchors,q.stride(0),q.stride(1),num_warps=4)
    keys=torch.empty((h,b*8,128),device=q.device,dtype=torch.bfloat16)
    _candidate_keys[(triton.cdiv(b*8,32),h)](k,mean,centroid,extra[0],peak_context[1],keys,b,centroid.shape[1],k.stride(0),k.stride(1),num_warps=4)
    approx=torch.empty_like(error)
    size=min(16,b)
    scratch=torch.empty((h,size*anchors,b*8),device=q.device,dtype=torch.bfloat16)
    for start in range(0,b,size):
        rows=min(size,b-start);scores=scratch[:,:rows*anchors]
        torch.baddbmm(scores,aq[:,start*anchors:(start+rows)*anchors],keys.transpose(1,2),beta=0.,alpha=L2S,out=scores)
        _screen[(rows,h,triton.cdiv(b,128))](scores,head_radius,approx,error,b,anchors,128,start,size,math.log2(weight),True,True,num_warps=4)
