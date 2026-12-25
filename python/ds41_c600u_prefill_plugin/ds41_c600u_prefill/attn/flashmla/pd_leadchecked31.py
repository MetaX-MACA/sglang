"""Classify reusable prefix pages in the existing CP8 geometry-validation pass.
A sample is a scheduling hint only. It never authorizes a load or cache hit.
Every actual address passes the normal page and slot checks.
"""

from typing import TYPE_CHECKING, Any

# Kernel factories bind these globals when cloning the template functions.
if TYPE_CHECKING:
    Prepared: Any = ...
    Schedule: Any = ...

import numpy as np
from itertools import accumulate
from .pd_fcache31 import torch, triton, tl, NW, _owner


@triton.jit
def _prepare(
    qbase,
    wbeg,
    woff,
    ref_seq,
    ref_add,
    pos1,
    seq,
    ext,
    req,
    lookup,
    full,
    pos,
    ix,
    lens,
    clean,
    wi,
    status,
    n,
    count,
    nr,
    nw,
    width,
    npos,
    pitch,
    poolrows,
    mapped,
    slots,
    table,
    lead,
    tcol,
    NB: tl.constexpr,
    PROBE: tl.constexpr,
):
    block = tl.program_id(0)
    k = tl.arange(0, 128)
    if block < n:
        i = block
        rid = _owner(qbase, i, nr, NB)
        own = i < count
        p = tl.load(pos1 + i, i < npos, other=1) - 1
        tl.store(pos + i, p)
        size = tl.load(ref_seq + rid)
        add = tl.load(ref_add + rid)
        first = tl.load(wbeg + rid)
        lo = tl.load(woff + rid)
        hi = tl.load(woff + rid + 1)
        length = tl.where(own, tl.maximum(0, tl.minimum(128, p + 1)), 0)
        start = lo + tl.maximum(0, p + 1 - length - first)
        bad = own & (
            (p < size - add)
            | (p >= size)
            | (length <= 0)
            | (start < lo)
            | (start + length > hi)
        )
        t = start + k
        keep = own & (k < length) & (~bad)
        tl.store(ix + i * 128 + k, tl.where(keep, t, -1))
        tl.store(clean + i * 128 + k, tl.where(keep, t, 0))
        tl.store(lens + i, length)
        tl.store(status + i, tl.where(bad, -1, tl.where(own, p + 1, 0)))
    else:
        off = block - n
        if off < (nw + 127) // 128:
            j = off * 128 + k
            rid = _owner(woff, j, nr, NB)
            ridx = tl.load(req + rid)
            position = j - tl.load(woff + rid) + tl.load(wbeg + rid)
            ok = (
                (j < nw)
                & (ridx >= 0)
                & (ridx < poolrows)
                & (position >= 0)
                & (position < width)
            )
            fid = tl.load(lookup + ridx.to(tl.int64) * pitch + position, ok, other=-1)
            ok = ok & (fid >= 0) & (fid < mapped)
            sw = tl.load(full + fid, ok, other=-1)
            ok = ok & (sw >= 0) & (sw < slots)
            tl.store(wi + j, tl.where(ok, sw, 0), j < nw)
            tl.store(status + block, tl.max(((j < nw) & ~ok).to(tl.int32), 0))
        else:
            t = off - (nw + 127) // 128
            same = (tl.load(seq + t) == tl.load(ref_seq + t)) & (
                tl.load(ext + t) == tl.load(ref_add + t)
            )
            tl.store(status + block, tl.where(same, 0, 1))
            if PROBE:
                qfirst = tl.load(qbase + t)
                qend = tl.load(qbase + t + 1)
                sample = tl.arange(0, 8)
                idx = (2 * sample + 1) * tcol // 16
                tag = tl.load(
                    table + qfirst.to(tl.int64) * lead + idx, qend > qfirst, other=-1
                )
                tl.store(status + n + (nw + 127) // 128 + nr + t * 8 + sample, tag)


def build(b, fb, pool, meta, n, rank, dev, pages):
    from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import (
        SparsePrefillChunkCache,
    )

    if n > 2048 or n <= 0 or meta.request_window_layout is not None:
        return None
    seq = fb.seq_lens_cpu.tolist()
    app = list(map(int, fb.extend_seq_lens_cpu))
    nr = len(seq)
    if not (
        len(app) == nr
        and 0 < nr <= 32
        and 0 <= rank < 8
        and 0 < pages <= ((2**31 - 1) // 256)
        and all(0 <= a <= p <= 1048576 and p for p, a in zip(seq, app))
    ):
        raise ValueError("invalid CPU request geometry")
    lens = [min(x, a + 127) for x, a in zip(seq, app)]
    nw = sum(lens)
    if nw > NW:
        return None
    # CP8 interleaves the *concatenated* extensions. Prefix offsets are
    # rounded only after summing the preceding requests.
    starts = [0] + [(s + 7 - rank) // 8 for s in accumulate(app)]
    count = starts[-1]
    if count > n:
        raise ValueError("incomplete physical query buffer")
    if count == 0:
        return None
    sw = [0, *accumulate(lens)]
    first = [p - l for p, l in zip(seq, lens)]
    lookup = b.req_to_token
    mapping = pool.full_to_swa_index_mapping
    ids = fb.req_pool_indices
    pos1 = meta.seq_lens_casual
    seqgpu = fb.seq_lens
    addgpu = fb.extend_seq_lens
    if not (
        torch.cuda.current_device() == dev.index
        and not torch.cuda.is_current_stream_capturing()
        and all(
            t.device == dev
            and t.ndim == 1
            and t.is_contiguous()
            and t.dtype == torch.int32
            and len(t) == nr
            for t in (ids, seqgpu, addgpu)
        )
        and lookup.ndim == 2
        and 0 < len(lookup)
        and lookup.stride(1) == 1
        and lookup.stride(0) >= lookup.shape[1] >= max(seq)
        and lookup.device == dev
        and lookup.dtype == torch.int32
        and mapping.ndim == 1
        and mapping.device == dev
        and mapping.dtype == torch.int64
        and mapping.is_contiguous()
        and pos1.device == dev
        and pos1.ndim == 1
        and len(pos1) >= count
        and pos1.dtype == torch.int32
        and pos1.is_contiguous()
    ):
        return None

    def ints(*dims):
        return torch.empty(dims, device=dev, dtype=torch.int32)

    # Use one upload instead of separate prefix scans and scalar host copies.
    bases = {
        r: [
            0,
            *accumulate(
                p // r if l < h else 0 for p, l, h in zip(seq, starts, starts[1:])
            ),
        ]
        for r in (1, 2)
    }
    data = torch.tensor(
        starts + sw + first + lens + seq + app + bases[1] + bases[2],
        dtype=torch.int32,
        device=dev,
    )
    qbase, woff, wbeg, wlen, ref_seq, ref_add, a1, a2 = data.split(
        [nr + 1, nr + 1, nr, nr, nr, nr, nr + 1, nr + 1]
    )
    size = n + (nw + 127) // 128 + nr
    tab = getattr(meta, "page_table", None)
    # Read matching normalized positions over the common logical interval.
    active = [j for j in range(nr) if starts[j] != starts[j + 1]]
    common = min(seq[i] for i in active) // 256
    probe = (
        len(active) > 1
        and common >= 8
        and bases[1][-1] >= 32768
        and tab is not None
        and tab.ndim == 2
        and len(tab) >= count
        and tab.device == dev
        and tab.dtype == torch.int32
        and tab.stride(1) == 1
        and tab.stride(0) >= tab.shape[1] >= common
    )
    if not probe:
        tab = lookup
    extra = nr * 8 if probe else 0
    storage = ints(2048 + n + nw + size + extra)
    lengths, pos, wi, status = storage.split([2048, n, nw, size + extra])
    ix, clean = ints(2, n, 128).unbind(0)
    _prepare[(size,)](
        qbase,
        wbeg,
        woff,
        ref_seq,
        ref_add,
        pos1,
        seqgpu,
        addgpu,
        ids,
        lookup,
        mapping,
        pos,
        ix,
        lengths,
        clean,
        wi,
        status,
        n,
        count,
        nr,
        nw,
        lookup.shape[1],
        len(pos1),
        lookup.stride(0),
        len(lookup),
        len(mapping),
        pages * 256,
        tab,
        tab.stride(0),
        common,
        nr.bit_length(),
        probe,
        num_warps=1,
    )
    host = status.cpu().numpy()
    status = host[:size]
    if (
        status[:count].min() < 1
        or status[count:].max() != 0
        or status[count:].min() != 0
    ):
        raise ValueError("invalid CP8 window, request address or sequence length")
    c = SparsePrefillChunkCache(
        num_reqs=nr,
        seq_lens_cpu=seq,
        num_qo_tokens=n,
        max_seq_len=max(seq),
        swa_window_size=128,
        swa_page_size=256,
        seq_lens=seqgpu,
        query_start_loc=qbase,
        query_pos=pos,
        swa_token_ids=wi,
        swa_first_pos=wbeg,
        swa_gather_lens=wlen,
        swa_offsets=woff,
        c0_combined_indices=ix,
        c0_combined_lens=lengths[:n],
    )
    c._p_positions = status[:count]
    c._p_verified = (
        starts,
        pages,
        clean,
        lengths,
        int(np.minimum(status[:count], 128).sum()),
    )
    c._p_offsets = {1: (bases[1][-1], a1), 2: (bases[2][-1], a2)}
    if probe:
        sample = host[size:].reshape(nr, 8)[active]
        if sample.min() >= 0:
            common_saved = sum(len(active) - len(set(col.tolist())) for col in sample.T)
            c._p_savings = common_saved * common * 32
    return c


from .pd_wave31 import _pages_at, pair
from .pd_scan31 import layout
from .pd_iris31 import (
    direct,
    Sized,
    Run,
    clone,
    arrange,
    Staged,
    access,
    Plan,
    Launch,
    Operation,
    Legacy,
    Reused,
    Device,
    Checked,
    Bundle,
    use_vector,
    Segment,
    Piece,
    Aligned,
    Fused,
    Union,
    Rapid,
    choose,
    prepared,
    make,
    code,
    row,
    CAP,
)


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
    valid = (
        (idx >= 0)
        & (idx < limit)
        & (offset >= 0)
        & (offset + idx >= 0)
        & (offset + idx < nc)
    )
    invalid = tl.max(
        ((idx < -1) | (idx >= limit) | ((idx >= 0) & (~valid))).to(tl.int32), 0
    )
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


def ahead(self, sw, ex, raw, table):
    c, n = self.cache, self.n
    self.pending = None
    if (
        self.pick != "whole"
        or not hasattr(c, "_p_positions")
        or getattr(self, "retry", False)
        or len(c._p_positions) != self.n
    ):
        return arrange(self, sw, ex, raw, table)
    nc = self.nc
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
    if not hasattr(self, "ticket"):
        self.ticket = torch.cuda.Event()
        self.host = torch.empty(len(self.flags), dtype=torch.int32, pin_memory=True)
    copy = self.host[:jobs]
    copy.copy_(self.flags[:jobs], non_blocking=True)
    self.ticket.record()
    pair(sw, ex, self.ps, self.wi, self.ids, self.v)
    if not hasattr(self, "prediction"):
        t = c._p_positions
        if t.min() >= 512 * self.r:
            self.prediction = None
        else:
            self.prediction = np.minimum(t, 128) + np.minimum(t // self.r, 512)
            self.prepared = Prepared(
                self.combined, self.counts, self.prediction, self.cls, self.choice
            )
    if self.prediction is not None:
        self.maps[0] = self.prepared
    self.pending = (key if rebuild else None, copy)
    self.special += 1
    self.entries.append((0, n, nc, int(bool(self.maps)), self.v))
    return True


def accept(self):
    if self.pending is None:
        return True
    key, copy = self.pending
    self.pending = None
    self.ticket.synchronize()
    flags = copy.numpy()
    counts = flags[: self.n]
    highest = int(counts.max())
    if highest > 2048 or (key is not None and flags[self.n :].max() != 0):
        raise ValueError("invalid causal position, page number or window")
    if key is not None:
        self.page_key = key
    if self.prediction is None:
        return highest == 640 and counts.min() == 640
    return np.array_equal(counts, self.prediction)


class Queue(Run):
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
        if ready:
            a, j, nc, mask, v = self.entries[0]
            plan = self.maps.get(0)
            if (
                a == 0
                and j == self.n
                and (not mask or (plan is not None and len(plan.slabs) == 1))
            ):
                reader = getattr(self, "reader", None)
                if (
                    reader is None
                    or reader.v is not v
                    or reader.plan is not plan
                    or reader.ix.data_ptr() != self.combined.data_ptr()
                    or reader.wi is not self.wi
                ):
                    self.reader = reader = Reused(
                        self, q, s, v, plan, nc, self.stream, mask
                    )
                y = reader.issue(None, q, s, True)
                # All addresses were sanitized in the dispatch grid. Unusual
                # holes trigger a re-pack before this call returns anything.
                if not accept(self):
                    self.saved = self.rawref = self.reader = None
                    self.gathers -= 1
                    self.retry = True
                    try:
                        return self(args, reuse)
                    finally:
                        self.retry = False
                if key is not None:
                    self.saved = (key, k + 1)
                    self.rawref = (m, ex, raw, table)
                self.last = (
                    self.pick + ("_masked" if self.maps else "_full") + "_source"
                )
                return y
        if ready and not accept(self):
            self.saved = self.rawref = self.reader = None
            self.gathers -= 1
            self.retry = True
            try:
                return self(args, reuse)
            finally:
                self.retry = False
        self.reader = None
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


def factory(strategy="tight", aliases=True, mode=1):
    cls = Launch
    base = Sized
    kind = "all"
    packed = True
    policy = access
    enable = aliases
    recipe_id = 512
    inline = clone(direct, Reused=cls)

    def panel(dev):
        return code(dev, kind)

    class Reg(Plan):
        control = strategy
        __call__ = clone(Operation.__call__, image=row, panels=panel)

    class Check(Checked):
        __call__ = clone(Device.__call__, image=row, panels=panel)

    class Cache(base):
        version = mode
        recipe = recipe_id
        ordinary = clone(Staged.prepare, Prepared=Reg)
        aliases = enable
        prepare = clone(ahead, Prepared=Reg)
        regular = clone(Bundle.refresh, Prepared=Reg, aligned=use_vector)
        __call__ = clone(Queue.__call__, Schedule=Check, Reused=cls)

    class Part(Segment):
        apply = clone(Piece.run, Bank=Cache, Schedule=Check, gather_swizzled=use_vector)

    class Reader(Legacy):
        __init__ = clone(Legacy.__init__, image=row, panels=panel)

    class Fast(Aligned):
        create = clone(Fused.__init__, Segment=Part)
        create.__kwdefaults__ = dict(Fused.__init__.__kwdefaults__)

        def __init__(self, b, **kw):
            kw["policy"] = policy
            self.create(b, **kw)
            if packed and self.fused and hasattr(self.cache, "_p_offsets"):
                if self.starts == self.pieces[0].starts:
                    self.pieces[0].cache._p_offsets = self.cache._p_offsets
                    if hasattr(self.cache, "_p_positions"):
                        self.pieces[0].cache._p_positions = self.cache._p_positions
                del self.cache._p_offsets
                if self.starts == self.pieces[0].starts and hasattr(
                    self.cache, "_p_savings"
                ):
                    self.pieces[0].cache._p_savings = self.cache._p_savings

        setup = clone(Union.__init__, Piece=Part)
        setup.__kwdefaults__ = dict(Union.__init__.__kwdefaults__)
        __call__ = clone(Rapid.__call__, BoundReader=Reader)

    prod = (
        clone(choose, prepared=clone(prepared, build=build))(Fast)
        if packed
        else choose(Fast)
    )
    return clone(make, direct=inline)(prod)


fast = factory()
