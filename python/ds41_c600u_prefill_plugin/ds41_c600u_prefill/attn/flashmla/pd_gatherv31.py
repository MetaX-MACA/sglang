"""Standard V4 gather experiments for C600-U Prefill, private output only."""

from .pd_live31 import torch, triton, tl, validate_pool, gather_swizzled


@triton.jit
def _scale(exponent, EXP: tl.constexpr):
    e = exponent.to(tl.int32)
    if EXP:
        return tl.exp2((e - 127).to(tl.float32))
    else:
        return tl.where(e == 0, 0x400000, e << 23).to(tl.float32, bitcast=True)


@triton.jit
def _v4(
    f8,
    sc,
    bf,
    ids,
    out,
    n,
    slots,
    PS: tl.constexpr,
    STRIDE: tl.constexpr,
    B: tl.constexpr,
    EXP: tl.constexpr,
    K: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    tok = tl.load(ids + i, mask=i < n, other=-1)
    ok = (tok >= 0) & (tok < slots)
    j = tl.where(ok, tok, 0)
    p = (j // PS).to(tl.int64) * STRIDE
    k = j % PS
    src = tl.multiple_of(p + k * 576, 16)
    eb = tl.multiple_of(p + PS * 576 + k * 8, 8)
    start = i.to(tl.int64) * 512
    if K == 0 or K == 1:
        col = tl.arange(0, 512)
        groups = tl.arange(0, 8)
        ex = tl.load(sc + eb[:, None] + groups[None, :])
        # The last 64 low bytes overlap the RoPE bytes of the *same* row.
        # They never contribute to the output.
        a = tl.load(f8 + src[:, None] + col[None, :])
        scale = _scale(ex, EXP)
        z = tl.reshape(
            tl.reshape(a.to(tl.float32), (B, 8, 64)) * scale[:, :, None], (B, 512)
        )
        if K == 0:
            high = tl.load(
                bf + (src // 2)[:, None] + (col[None, :] - 224),
                col[None, :] >= 448,
                other=0.0,
            )
            val = tl.where(col[None, :] < 448, z.to(tl.bfloat16), high)
            tl.store(
                out + start[:, None] + col[None, :],
                tl.where(ok[:, None], val, 0.0),
                i[:, None] < n,
            )
        else:
            hi = tl.arange(0, 64)
            high = tl.load(bf + (src // 2)[:, None] + 224 + hi[None, :])
            tl.store(
                out + start[:, None] + col[None, :],
                tl.where(ok[:, None], z, 0.0),
                (i[:, None] < n) & (col[None, :] < 448),
            )
            tl.store(
                out + start[:, None] + 448 + hi[None, :],
                tl.where(ok[:, None], high, 0.0),
                i[:, None] < n,
            )
    elif K == 2:
        col = tl.arange(0, 64)
        for g in tl.static_range(7):
            b = tl.load(sc + eb + g)
            x = tl.load(f8 + src[:, None] + g * 64 + col[None, :]).to(tl.float32)
            val = x * _scale(b, EXP)[:, None]
            tl.store(
                out + start[:, None] + g * 64 + col[None, :],
                tl.where(ok[:, None], val, 0.0),
                i[:, None] < n,
            )
        high = tl.load(bf + (src // 2)[:, None] + 224 + col[None, :])
        tl.store(
            out + start[:, None] + 448 + col[None, :],
            tl.where(ok[:, None], high, 0.0),
            i[:, None] < n,
        )
    else:
        cols = tl.arange(0, 4 * 64)
        gg = tl.arange(0, 4)
        group = tl.load(sc + eb[:, None] + 0 + gg[None, :])
        h = tl.load(f8 + src[:, None] + 64 * 0 + cols[None, :]).to(tl.float32)
        x = tl.reshape(
            tl.reshape(h, (B, 4, 64)) * _scale(group, EXP)[:, :, None], (B, 4 * 64)
        )
        tl.store(
            out + start[:, None] + 64 * 0 + cols[None, :],
            tl.where(ok[:, None], x, 0.0),
            i[:, None] < n,
        )
        cols = tl.arange(0, 2 * 64)
        gg = tl.arange(0, 2)
        group = tl.load(sc + eb[:, None] + 4 + gg[None, :])
        h = tl.load(f8 + src[:, None] + 64 * 4 + cols[None, :]).to(tl.float32)
        x = tl.reshape(
            tl.reshape(h, (B, 2, 64)) * _scale(group, EXP)[:, :, None], (B, 2 * 64)
        )
        tl.store(
            out + start[:, None] + 64 * 4 + cols[None, :],
            tl.where(ok[:, None], x, 0.0),
            i[:, None] < n,
        )
        cols = tl.arange(0, 1 * 64)
        gg = tl.arange(0, 1)
        group = tl.load(sc + eb[:, None] + 6 + gg[None, :])
        h = tl.load(f8 + src[:, None] + 64 * 6 + cols[None, :]).to(tl.float32)
        x = tl.reshape(
            tl.reshape(h, (B, 1, 64)) * _scale(group, EXP)[:, :, None], (B, 1 * 64)
        )
        tl.store(
            out + start[:, None] + 64 * 6 + cols[None, :],
            tl.where(ok[:, None], x, 0.0),
            i[:, None] < n,
        )
        hi = tl.arange(0, 64)
        high = tl.load(bf + (src // 2)[:, None] + 224 + hi[None, :])
        tl.store(
            out + start[:, None] + 448 + hi[None, :],
            tl.where(ok[:, None], high, 0.0),
            i[:, None] < n,
        )


def gather(cache, ids, ps, out, cfg):
    kind, b, w, exp = cfg
    if kind < 0:
        return gather_swizzled(cache, ids, ps, out, rows=b, warps=w, standard=True)
    validate_pool(cache, ids, ps, out)
    if (cache.data_ptr() | cache.stride(0) | out.data_ptr()) % 16:
        raise ValueError("gather experiment needs 16-byte page alignment")
    n = len(ids)
    _v4[(triton.cdiv(n, b),)](
        cache.view(torch.float8_e4m3fn),
        cache,
        cache.view(torch.bfloat16),
        ids,
        out,
        n,
        len(cache) * ps,
        ps,
        cache.stride(0),
        b,
        exp,
        kind,
        num_warps=w,
    )
    return out
