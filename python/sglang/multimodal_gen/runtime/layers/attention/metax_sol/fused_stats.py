# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""Share sampled and coarse-CV weight traversal and batch their centroid GEMMs."""
import torch,triton
import triton.language as tl
from sglang.multimodal_gen.runtime.layers.attention.metax_sol.centroids import _centroids,_samples

@triton.jit
def _weights(Sample,QS,KS,Selected,Offset,LogMass,Score,P,C,Norm,Z,BNorm,BZ,
             H:tl.constexpr,B:tl.constexpr,BP:tl.constexpr,TK:tl.constexpr,R:tl.constexpr,SR:tl.constexpr,Chunks:tl.constexpr,J:tl.constexpr):
    row=tl.program_id(0);h=row//B;j=tl.program_id(1)*J+tl.arange(0,J);r=tl.arange(0,R)
    phase=((j*37+h*17)%(128//R))//(128//SR)
    sample_index=r[None,:]*(SR//R)+phase[:,None]
    raw=tl.load(Sample+(row.to(tl.int64)*B+j[:,None])*SR+sample_index,j[:,None]<B,other=0.).to(tl.float32)
    sq=tl.load(QS+row);sk=tl.load(KS+h*B+j,j<B,other=1.)
    chosen=tl.load(Selected+row.to(tl.int64)*B+j,j<B,other=True)
    offset=tl.load(Offset+row)
    p=tl.exp2(raw*sq*sk[:,None]-offset);center=tl.sum(p,1)*(1./R)
    centered=tl.where(~chosen[:,None],p-center[:,None],0.)
    lm=tl.load(LogMass+row.to(tl.int64)*B+j,j<B,other=-float('inf'))
    mass=tl.where(~chosen,tl.exp2(lm-offset),0.)
    centered=centered*(mass/tl.maximum(tl.sum(p,1),1e-30))[:,None]
    cp=mass.to(tl.bfloat16)
    coarse=tl.load(Score+row.to(tl.int64)*B+j,j<B,other=-float('inf'))
    bc=tl.where(~chosen,tl.exp2(coarse-offset),0.)
    bcp=bc.to(tl.bfloat16)
    tl.store(P+row.to(tl.int64)*TK+j[:,None]*R+r[None,:],centered,j[:,None]*R+r[None,:]<TK)
    tl.store(C+row.to(tl.int64)*BP+j,cp,j<BP)
    tl.store(C+(H*B+row.to(tl.int64))*BP+j,bcp,j<BP)
    off=row*Chunks+tl.program_id(1)
    tl.store(Norm+off,tl.sum(cp.to(tl.float32),0));tl.store(Z+off,tl.sum(mass,0))
    tl.store(BNorm+off,tl.sum(bcp.to(tl.float32),0));tl.store(BZ+off,tl.sum(bc,0))

@torch.no_grad()
def prepare(q,k,v,selected,delta,qs,ks,mean,real,*,bounds,sampled,log_mass,samples,kmean,score,centroid=None):
    source_samples=samples
    t,h,_=q.shape;b=t//128;bp=triton.cdiv(b,256)*256;tk=triton.cdiv(b*samples,256)*256
    chunk=512 if samples in (8,16) else 256;chunks=triton.cdiv(bp,chunk)
    if centroid is None:
        centroid=torch.empty((h,bp,256),device=q.device,dtype=torch.float32)
        _centroids[(bp,h)](k,v,mean,centroid,t,h,b,bp,real,k.stride(0),k.stride(1),v.stride(0),v.stride(1),num_warps=4)
    vmean=centroid[:,:b,128:].permute(1,0,2).contiguous()
    feature=torch.empty((h,tk,256),device=q.device,dtype=torch.bfloat16)
    _samples[(triton.cdiv(tk,32),h)](k,v,mean,centroid,feature,t,h,b,bp,tk,samples,real,k.stride(0),k.stride(1),v.stride(0),v.stride(1),num_warps=4)
    p=torch.empty((h,b,tk),device=q.device,dtype=torch.bfloat16)
    mass=torch.empty((h*2,b,bp),device=q.device,dtype=torch.bfloat16)
    norm=torch.empty((h,b,chunks),device=q.device,dtype=torch.float32);z=torch.empty_like(norm)
    bnorm=torch.empty_like(norm);bz=torch.empty_like(norm)
    _weights[(h*b,chunks)](sampled,qs,ks,selected,bounds[1],log_mass,score,p,mass,norm,z,bnorm,bz,h,b,bp,tk,samples,source_samples,chunks,chunk,num_warps=4)
    coarse=torch.cat((kmean,vmean.permute(1,0,2)),dim=-1).to(torch.bfloat16)
    coarse=torch.nn.functional.pad(coarse,(0,0,0,bp-b)).contiguous()
    features=torch.cat((centroid.to(torch.bfloat16),coarse),dim=0)
    all_stats=torch.bmm(mass,features,out_dtype=torch.float32)
    stats=all_stats[:h];residual=torch.bmm(p,feature,out_dtype=torch.float32);stats.add_(residual)
    lse=bounds[1]+torch.log2(z.sum(-1))
    blse=bounds[1]+torch.log2(bz.sum(-1))
    return (stats,norm.sum(-1),lse,bounds[0]),vmean,(all_stats[h:],bnorm.sum(-1),blse)

