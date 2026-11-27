# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""Promote the one incomplete K block; all proxy blocks then have 128 real keys."""
import triton
import triton.language as tl


@triton.jit
def _append(Selected,Indices,Counts,B:tl.constexpr):
    row=tl.program_id(0);chosen=tl.load(Selected+row*B+B-1)
    if not chosen:
        n=tl.load(Counts+row)
        tl.store(Indices+row*B+n,B-1)
        tl.store(Counts+row,n+1)
        tl.store(Selected+row*B+B-1,True)


def promote(selected,indices,counts):
    h,b,_=selected.shape
    assert indices.shape==(h,b,b)
    _append[(h*b,)](selected,indices,counts,b,num_warps=1)
