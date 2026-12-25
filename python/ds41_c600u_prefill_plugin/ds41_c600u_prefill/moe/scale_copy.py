import triton

import triton.language as tl


@triton.jit
def effective_scales(source, dest, n, b: tl.constexpr):
    i = tl.program_id(0) * b + tl.arange(0, b)
    code = tl.load(source + i, i < n, 0)
    tl.store(dest + i, tl.where(i % 5120 >= 5116, 0, code), i < n)
