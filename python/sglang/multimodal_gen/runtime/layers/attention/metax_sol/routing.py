# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
import triton
import triton.language as tl

@triton.jit
def _ordered(score):
    bits=score.to(tl.int32,bitcast=True)
    return tl.where(bits<0,~bits,bits^(-2147483648)).to(tl.uint32)


@triton.jit
def _all_swaps(Error,Selected,Swaps,B:tl.constexpr,Tile:tl.constexpr,Tail:tl.constexpr):
    """Four score-byte passes; resolve boundary ties with stable prefix ranks."""
    row=tl.program_id(0);qb=row%B;j=tl.arange(0,Tile);bins=tl.arange(0,256)
    score=tl.load(Error+row.to(tl.int64)*B+j,j<B,other=-float('inf'))
    chosen=tl.load(Selected+row.to(tl.int64)*B+j,j<B,other=False)
    guard=(tl.abs(j-qb)<=1)|((j==B-1)&Tail);valid=(j<B)&(~guard)
    key=_ordered(score);rank=tl.sum((valid&chosen).to(tl.int32),0);count=rank
    active=valid;prefix=tl.full((),0,tl.uint32)
    for shift in tl.static_range(24,-1,-8):
        digit=((key>>shift)&255).to(tl.int32)
        histogram=tl.histogram(digit,256,mask=active)
        suffix=tl.sum(histogram,0)-tl.cumsum(histogram,0)+histogram
        cut=tl.max(tl.where(suffix>=tl.maximum(rank,1),bins,-1),0)
        rank-=tl.sum(tl.where(bins>cut,histogram,0),0)
        prefix|=cut.to(tl.uint32)<<shift
        active&=digit==cut
    greater=valid&(key>prefix);equal=valid&(key==prefix)
    need=count-tl.sum(greater.to(tl.int32),0)
    old_tie=equal&chosen;new_tie=equal&(~chosen)
    old_rank=tl.cumsum(old_tie.to(tl.int32),0);new_rank=tl.cumsum(new_tie.to(tl.int32),0)
    new=greater|(old_tie&(old_rank<=need))|(new_tie&(new_rank<=need-tl.sum(old_tie.to(tl.int32),0)))
    new=tl.where(valid,new&(count>0),chosen)
    tl.store(Selected+row.to(tl.int64)*B+j,new,j<B)
    tl.store(Swaps+row,tl.sum((new&(~chosen)&valid).to(tl.int32),0))


@triton.jit
def _compact_bounds(Selected,Low,High,Indices,Counts,Minimum,Offset,
                    B:tl.constexpr,Tile:tl.constexpr,Radius:tl.constexpr=0):
    row=tl.program_id(0);j=tl.arange(0,Tile)
    chosen=tl.load(Selected+row.to(tl.int64)*B+j,j<B,other=False)
    if Radius > 0:
        chosen=(chosen | (tl.abs(j-row%B)<=Radius)) & (j<B)
        tl.store(Selected+row.to(tl.int64)*B+j,chosen,j<B)
    ranks=tl.cumsum(chosen.to(tl.int32),0)
    tl.store(Indices+row.to(tl.int64)*B+ranks-1,j,chosen)
    tl.store(Counts+row,tl.sum(chosen.to(tl.int32),0))
    lo=tl.load(Low+row.to(tl.int64)*B+j,j<B,other=float('inf'))
    hi=tl.load(High+row.to(tl.int64)*B+j,j<B,other=-float('inf'))
    maximum=tl.max(tl.where(~chosen,hi,-float('inf')),0)
    tl.store(Minimum+row,tl.min(lo,0))
    tl.store(Offset+row,tl.where(maximum>-float('inf'),tl.ceil(maximum)+32.,0.))


