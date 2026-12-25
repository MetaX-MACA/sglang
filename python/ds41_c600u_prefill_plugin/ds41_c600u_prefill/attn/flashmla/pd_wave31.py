"""CP8 source scheduler. Decode compressed history and SWA in a single grid.
A pinned check is optional. Invalid or missing pages are sanitized before
a read, and an invalid batch is rejected before the attention launch.
"""

from typing import TYPE_CHECKING, Any

# Kernel factories bind these globals when cloning the template functions.
if TYPE_CHECKING:
    Prepared: Any = ...
    Schedule: Any = ...

from .pd_nf31 import (
    Fused,
    Aligned,
    choose,
    Rapid,
    BoundReader,
    Segment,
    Reduced,
    Checked,
    Regular,
    Device,
    Bundle,
    Union,
    Piece,
    Bank,
    clone,
    code,
    row,
)
from .pd_gatherv31 import (
    torch,
    triton,
    tl,
    validate_pool,
    gather_swizzled,
    gather,
    _scale,
)
from .pd_scan31 import layout


@triton.jit
def _pages_at(
    block,
    table,
    starts,
    base,
    ids,
    flags,
    nr,
    nc,
    stride,
    cols,
    np,
    PS: tl.constexpr,
    NB: tl.constexpr,
):
    i = block * 256 + tl.arange(0, 256)
    lo = tl.full([256], 0, tl.int32)
    hi = tl.full([256], nr, tl.int32)
    for _ in tl.static_range(NB):
        mid = (lo + hi + 1) // 2
        cut = tl.load(base + mid)
        lo = tl.where(cut <= i, mid, lo)
        hi = tl.where(cut <= i, hi, mid - 1)
    req = tl.minimum(lo, nr - 1)
    start = tl.load(starts + req)
    x = i - tl.load(base + req)
    pg = tl.load(
        table + start.to(tl.int64) * stride + x // PS,
        (i < nc) & (x // PS < cols),
        other=-1,
    )
    valid = (pg >= 0) & (pg < np)
    tl.store(ids + i, tl.where(valid, pg * PS + x % PS, 0), i < nc)
    tl.store(flags + block, tl.max(((i < nc) & ~valid).to(tl.int32), 0) * 2)


@triton.jit
def _pack_at(
    row,
    raw,
    window,
    counts,
    starts,
    base,
    pos,
    seq,
    out,
    lengths,
    flags,
    nr,
    nw,
    nc,
    R: tl.constexpr,
    NB: tl.constexpr,
):
    lo = 0
    hi = nr
    for _ in tl.static_range(NB):
        mid = (lo + hi + 1) // 2
        cut = tl.load(starts + mid)
        lo = tl.where(cut <= row, mid, lo)
        hi = tl.where(cut <= row, hi, mid - 1)
    req = tl.minimum(lo, nr - 1)
    t = tl.load(pos + row) + 1
    size = tl.load(seq + req)
    limit = tl.maximum(0, tl.minimum(t, size) // R)
    offset = tl.load(base + req)
    j = tl.arange(0, 512)
    idx = tl.load(raw + row * 512 + j)
    valid = (idx >= 0) & (idx < limit)
    invalid = tl.max(((idx < -1) | (idx >= limit)).to(tl.int32), 0)
    width = tl.minimum(limit, 512)
    holes = tl.max((valid != (j < width)).to(tl.int32), 0)
    k = tl.arange(0, 128)
    w = tl.load(window + row * 128 + k)
    l = tl.load(counts + row)
    length = tl.minimum(128, tl.maximum(l, 0))
    bad = tl.max(((k < length) & ((w < 0) | (w >= nw))).to(tl.int32), 0)
    # Layout for width c and length w is [min(64,c), w, 512-min(64,c), 128-w].
    # Each address is written once, including all inactive positions.
    first = tl.minimum(64, width)
    dst = j + tl.where(j < first, 0, length)
    tl.store(out + row * 640 + dst, tl.where(valid, offset + idx, 0))
    dstw = tl.where(k < length, first + k, 512 + k)
    tl.store(
        out + row * 640 + dstw, tl.where((k < length) & (w >= 0) & (w < nw), w + nc, 0)
    )
    count = length + width
    invalid = (
        (invalid > 0)
        | (l <= 0)
        | (l > 128)
        | (t <= 0)
        | (t > size)
        | (bad > 0)
        | (lo >= nr)
    )
    tl.store(lengths + row, count)
    tl.store(flags + row, tl.where(invalid, 4096, tl.where(holes != 0, 2048, count)))


@triton.jit
def _dispatch(
    table,
    raw,
    window,
    wcounts,
    starts,
    base,
    pos,
    seq,
    ix,
    lengths,
    ids,
    flags,
    nr,
    n,
    nw,
    nc,
    stride,
    cols,
    np,
    R: tl.constexpr,
    PS: tl.constexpr,
    NB: tl.constexpr,
):
    b = tl.program_id(0)
    if b < n:
        _pack_at(
            b,
            raw,
            window,
            wcounts,
            starts,
            base,
            pos,
            seq,
            ix,
            lengths,
            flags,
            nr,
            nw,
            nc,
            R,
            NB,
        )
    else:
        _pages_at(
            b - n, table, starts, base, ids, flags + n, nr, nc, stride, cols, np, PS, NB
        )


@triton.jit
def _decode(
    block,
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
    i = block * B + tl.arange(0, B)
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


@triton.jit
def _both(
    ef,
    es,
    eb,
    eids,
    sf,
    ss,
    sb,
    sids,
    out,
    nc,
    nw,
    ecap,
    scap,
    PS: tl.constexpr,
    E: tl.constexpr,
    S: tl.constexpr,
    B: tl.constexpr,
):
    g = tl.program_id(0)
    k = (nc + B - 1) // B
    if g < k:
        _decode(g, ef, es, eb, eids, out, nc, ecap, PS, E, B, 0, 1)
    else:
        _decode(g - k, sf, ss, sb, sids, out + 512 * nc, nw, scap, 256, S, B, 0, 1)


def use_vector(cache, ids, ps, out, standard=True):
    if standard and not (cache.stride(0) | cache.data_ptr() | out.data_ptr()) % 16:
        return gather(cache, ids, ps, out, (1, 8, 1, 0))
    return gather_swizzled(cache, ids, ps, out, standard=standard)


def pair(sw, ex, ps, wi, ids, v):
    nc, nw = len(ids), len(wi)
    if (
        not nc
        or (sw.stride(0) | sw.data_ptr() | ex.stride(0) | ex.data_ptr() | v.data_ptr())
        % 16
    ):
        if nc:
            use_vector(ex, ids, ps, v[:nc])
        use_vector(sw, wi, 256, v[nc:])
        return
    validate_pool(sw, wi, 256, v[nc:])
    validate_pool(ex, ids, ps, v[:nc])
    _both[((nc + 7) // 8 + (nw + 7) // 8,)](
        ex.view(torch.float8_e4m3fn),
        ex,
        ex.view(torch.bfloat16),
        ids,
        sw.view(torch.float8_e4m3fn),
        sw,
        sw.view(torch.bfloat16),
        wi,
        v,
        nc,
        nw,
        len(ex) * ps,
        len(sw) * 256,
        ps,
        ex.stride(0),
        sw.stride(0),
        8,
        num_warps=1,
    )


class Staged(Reduced):
    def prepare(self, sw, ex, raw, table):
        if self.version == 0 or self.pick != "whole":
            self.regular(ex, raw, table, 0, self.n)
            return False
        c, n, nc = self.cache, self.n, self.nc
        self.maps.clear()
        key = (table.data_ptr(), table.stride(), table.shape, len(ex))
        rebuild = nc > 0 and self.page_key != key
        jobs = n + ((nc + 255) // 256 if rebuild else 0)
        _dispatch[(jobs,)](
            table,
            raw,
            c.c0_combined_indices,
            c.c0_combined_lens,
            c.query_start_loc,
            self.base,
            c.query_pos,
            c.seq_lens,
            self.combined,
            self.counts,
            self.ids,
            self.flags,
            c.num_reqs,
            n,
            self.nw,
            nc,
            table.stride(0),
            table.shape[1],
            len(ex),
            self.r,
            self.ps,
            c.num_reqs.bit_length(),
            num_warps=2,
        )
        flags = self.flags[:jobs]
        if self.version == 2:
            if not hasattr(self, "ticket"):
                self.ticket = torch.cuda.Event()
                self.host = torch.empty(
                    len(self.flags), dtype=torch.int32, pin_memory=True
                )
            copy = self.host[:jobs]
            copy.copy_(flags, non_blocking=True)
            self.ticket.record()
            pair(sw, ex, self.ps, self.wi, self.ids, self.v)
            self.ticket.synchronize()
            check = copy.numpy()
        else:
            check = flags.cpu().numpy()
        counts = check[:n]
        highest = int(counts.max())
        if highest > 2048 or (rebuild and check[n:].max() != 0):
            raise ValueError("invalid causal position, page number or window")
        if rebuild:
            self.page_key = key
        if highest > 640:
            self.holes += 1
            Bank.refresh(self, ex, raw, table, 0, n)
            return False
        if self.version != 2:
            pair(sw, ex, self.ps, self.wi, self.ids, self.v)
        if counts.min() < 640:
            if self.prepared is None or self.prepared.signature != counts.tobytes():
                self.prepared = Prepared(
                    self.combined, self.counts, counts, self.cls, self.choice
                )
            self.maps[0] = self.prepared
        self.special += 1
        self.entries.append((0, n, nc, int(bool(self.maps)), self.v))
        return True

    def __call__(self, args, reuse=False):
        pools = self.check(args)
        if pools is None:
            self.invalidate()
            raise ValueError("changed ratio, cache, stream or input layout")
        sw, ex, raw, table = pools
        q, k, r, fb, p, m, s = args
        key = None
        if reuse and r == 2 and 2 <= k < 20 and hasattr(p, "source_layer_of"):
            src = p.source_layer_of(k)
            if src == 2 + 6 * ((k - 2) // 6):
                key = (
                    src,
                    ex.data_ptr(),
                    ex.stride(),
                    raw.data_ptr(),
                    table.data_ptr(),
                    table.stride(),
                    table.shape,
                    id(getattr(m, "parent", m)),
                )
        hit = key is not None and k != key[0] and self.saved == (key, k)
        self.invalidate()
        ready = False
        if not hit:
            self.entries = []
            ready = self.prepare(sw, ex, raw, table)
            self.gathers += 1
        else:
            self.hits += 1
        ys = []
        for a, b, nc, mask, v in self.entries:
            if not ready:
                use_vector(sw, self.wi, 256, v[nc:], standard=True)
            z = (q[a:b, 0], v, self.combined[a:b, None], s, self.lens[a:b])
            if mask or self.align > 1 or self.choice == "flat":
                if a not in self.maps:
                    self.maps[a] = Schedule(
                        self.combined[a:b],
                        self.lens[a:b],
                        len(v),
                        self.cls,
                        self.choice,
                        self.align,
                    )
                y = self.maps[a](z[0], v, s)
            else:
                layout(*z)
                y = self.cls(*z, "direct3")()[0]
            ys.append(y)
        if key is not None:
            self.saved = (key, k + 1)
            self.rawref = (m, ex, raw, table)
        self.last = (
            self.pick
            + ("_masked" if self.maps else "_full")
            + ("_reader" if hit else "_source")
        )
        return ys[0] if len(ys) == 1 else torch.cat(ys)


def factory(mode, kind="all"):
    def panel(dev):
        return code(dev, kind)

    class Reg(Regular):
        __call__ = clone(Device.__call__, image=row, panels=panel)

    class Check(Checked):
        __call__ = clone(Device.__call__, image=row, panels=panel)

    class Cache(Staged):
        version = mode
        prepare = clone(Staged.prepare, Prepared=Reg)
        regular = clone(Bundle.refresh, Prepared=Reg, aligned=use_vector)
        __call__ = clone(Staged.__call__, Schedule=Check)

    class Part(Segment):
        apply = clone(Piece.run, Bank=Cache, Schedule=Check, gather_swizzled=use_vector)

    class Reader(BoundReader):
        __init__ = clone(BoundReader.__init__, image=row, panels=panel)

    class Fast(Aligned):
        __init__ = clone(Fused.__init__, Segment=Part)
        __init__.__kwdefaults__ = dict(Fused.__init__.__kwdefaults__)
        setup = clone(Union.__init__, Piece=Part)
        setup.__kwdefaults__ = dict(Union.__init__.__kwdefaults__)
        __call__ = clone(Rapid.__call__, BoundReader=Reader)

    return choose(Fast)


vector = factory(0)
joint = factory(1)
staged = factory(2)
