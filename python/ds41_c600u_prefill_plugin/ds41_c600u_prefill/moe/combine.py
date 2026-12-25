import triton
import triton.language as tl


@triton.jit
def combine(routes, shared, out, tile: tl.constexpr):
    # 5120 % 1024 == 0. Keep native BF16 rounding before adding the shared result.
    src = tl.program_id(0) * tile + tl.arange(0, tile)
    row = src // 5120
    col = src % 5120
    accum = tl.full((tile,), 0, tl.float32)
    for k in tl.static_range(6):
        accum += tl.load(routes + (row * 6 + k) * 5120 + col).to(tl.float32)
    routed = (accum * 1.5).to(tl.bfloat16).to(tl.float32)
    sh = tl.load(shared + src).to(tl.float32)
    tl.store(out + src, (routed + sh).to(tl.bfloat16))
