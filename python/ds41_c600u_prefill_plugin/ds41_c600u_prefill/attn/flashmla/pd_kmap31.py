"""Map valid compressed keys and the sliding window under one checked grid.

For a single request the existing geometry pass also publishes the CPU-known
offsets. For multiple packed requests CP offsets come from the concatenation.
The cost model is evaluated per ratio, from actual local query positions.
"""

from typing import TYPE_CHECKING, Any

# Kernel factories bind these globals when cloning the template functions.
if TYPE_CHECKING:
    Prepared: Any = ...

from itertools import accumulate
import numpy as np
from .pd_fcache31 import NW
from .pd_leadchecked31 import _prepare as general_prepare, _pack_at
from .pd_wave31 import _decode, tl, triton, _scale
from .pd_nimble31 import torch, BF, FP
from .pd_shortbind31 import Binding

_prepare = Binding(general_prepare, 17, 27)


@triton.jit
def _singleton(
    data,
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
    nw,
    width,
    npos,
    pitch,
    poolrows,
    mapped,
    slots,
    size,
    add,
):
    pid = tl.program_id(0)
    k = tl.arange(0, 128)
    first = size - nw
    if pid < n:
        own = pid < count
        p = tl.load(pos1 + pid, pid < npos, other=1) - 1
        tl.store(pos + pid, p)
        length = tl.where(own, tl.maximum(0, tl.minimum(128, p + 1)), 0)
        start = tl.maximum(0, p + 1 - length - first)
        bad = own & (
            (p < size - add) | (p >= size) | (length <= 0) | (start + length > nw)
        )
        t = start + k
        keep = own & (k < length) & (~bad)
        tl.store(ix + pid * 128 + k, tl.where(keep, t, -1))
        tl.store(clean + pid * 128 + k, tl.where(keep, t, 0))
        tl.store(lens + pid, length)
        tl.store(status + pid, tl.where(bad, -1, tl.where(own, p + 1, 0)))
    elif pid < n + (nw + 127) // 128:
        j = (pid - n) * 128 + k
        ridx = tl.load(req)
        position = j + first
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
        tl.store(status + pid, tl.max(((j < nw) & (~ok)).to(tl.int32), 0))
    else:
        same = (tl.load(seq) == size) & (tl.load(ext) == add)
        tl.store(status + pid, tl.where(same, 0, 1))
        tl.store(data, 0)
        tl.store(data + 1, count)
        tl.store(data + 2, 0)
        tl.store(data + 3, nw)
        tl.store(data + 4, first)
        tl.store(data + 5, nw)
        tl.store(data + 6, size)
        tl.store(data + 7, add)
        tl.store(data + 8, 0)
        tl.store(data + 9, size)
        tl.store(data + 10, 0)
        tl.store(data + 11, size // 2)


_one = Binding(_singleton, 13)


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
    local = nr == 1
    data = (
        ints(12)
        if local
        else torch.tensor(
            starts + sw + first + lens + seq + app + bases[1] + bases[2],
            dtype=torch.int32,
            device=dev,
        )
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
    if local:
        _one[(size,)](
            data,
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
            nw,
            lookup.shape[1],
            len(pos1),
            lookup.stride(0),
            len(lookup),
            len(mapping),
            pages * 256,
            seq[0],
            app[0],
            num_warps=1,
        )
    else:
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


@triton.jit
def _history_tile(
    block,
    ef,
    es,
    eb,
    v,
    table,
    starts,
    base,
    failed,
    nr,
    nc,
    stride,
    cols,
    np,
    PS: tl.constexpr,
    NB: tl.constexpr,
    E: tl.constexpr,
    B: tl.constexpr,
):
    i = block * B + tl.arange(0, B)
    lo = tl.full([B], 0, tl.int32)
    hi = tl.full([B], nr, tl.int32)
    for _ in tl.static_range(NB):
        mid = (lo + hi + 1) // 2
        cut = tl.load(base + mid)
        lo = tl.where(cut <= i, mid, lo)
        hi = tl.where(cut <= i, hi, mid - 1)
    req = tl.minimum(lo, nr - 1)
    row = tl.load(starts + req)
    x = i - tl.load(base + req)
    active = i < nc
    use = active & (x >= 0) & (x // PS < cols) & (lo < nr)
    pg = tl.load(table + row.to(tl.int64) * stride + x // PS, use, other=-1)
    ok = use & (pg >= 0) & (pg < np)
    tl.store(failed + block, tl.max((active & (~ok)).to(tl.int32), 0))
    page = tl.where(ok, pg, 0).to(tl.int64) * E
    slot = tl.where(ok, x % PS, 0)
    src = tl.multiple_of(page + slot * 576, 16)
    scale_base = tl.multiple_of(page + PS * 576 + slot * 8, 8)
    idx = i.to(tl.int64) * 512
    col = tl.arange(0, 512)
    g = tl.arange(0, 8)
    ex = tl.load(es + scale_base[:, None] + g[None, :])
    data = tl.load(ef + src[:, None] + col[None, :])
    scale = _scale(ex, 0)
    val = tl.reshape(
        tl.reshape(data.to(tl.float32), (B, 8, 64)) * scale[:, :, None], (B, 512)
    )
    rope = tl.load(
        eb + (src // 2)[:, None] + (col[None, :] - 224), col[None, :] >= 448, other=0.0
    )
    result = tl.where(col[None, :] < 448, val.to(tl.bfloat16), rope)
    tl.store(
        v + idx[:, None] + col[None, :],
        tl.where(ok[:, None], result, 0.0),
        active[:, None],
    )


@triton.jit
def _combined(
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
    flags,
    ef,
    es,
    eb,
    sf,
    ss,
    sb,
    wi,
    v,
    nr,
    n,
    nw,
    nc,
    stride,
    cols,
    np,
    sp,
    R: tl.constexpr,
    PS: tl.constexpr,
    NB: tl.constexpr,
    E: tl.constexpr,
    S: tl.constexpr,
    B: tl.constexpr,
):
    pid = tl.program_id(0)
    groups = (nc + B - 1) // B
    if pid < n:
        _pack_at(
            pid,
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
    elif pid < n + groups:
        _history_tile(
            pid - n,
            ef,
            es,
            eb,
            v,
            table,
            starts,
            base,
            flags + n,
            nr,
            nc,
            stride,
            cols,
            np,
            PS,
            NB,
            E,
            B,
        )
    else:
        _decode(
            pid - n - groups,
            sf,
            ss,
            sb,
            wi,
            v + nc * 512,
            nw,
            sp * 256,
            256,
            S,
            B,
            0,
            1,
        )


_source = Binding(_combined, 19)


def linked(self, sw, ex, raw, table):
    # The bank has checked the V4 dtype, dimensions, stream, slots and
    # strides. Only the private disjoint scratch is a valid destination.
    self.pending = None
    if self.pick != "whole" or self.n > self.limit or self.nc > self.ceiling:
        return self.overlap(sw, ex, raw, table)
    e, s = ex.stride(0), sw.stride(0)
    if (e | s | sw.data_ptr() | ex.data_ptr() | self.v.data_ptr()) % 16:
        return self.ordinary(sw, ex, raw, table)
    if self.v.untyped_storage().data_ptr() in (
        sw.untyped_storage().data_ptr(),
        ex.untyped_storage().data_ptr(),
    ):
        raise ValueError("cache aliases attention scratch")
    c, n, nc = self.cache, self.n, self.nc
    self.maps.clear()
    b = self.tile
    groups = (nc + b - 1) // b
    jobs = n + groups + (self.nw + b - 1) // b
    if not hasattr(self, "short_flags"):
        self.short_flags = torch.empty(n + groups, device=self.dev, dtype=torch.int32)
    _source[(jobs,)](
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
        self.short_flags,
        ex.view(FP),
        ex,
        ex.view(BF),
        sw.view(FP),
        sw,
        sw.view(BF),
        self.wi,
        self.v,
        c.num_reqs,
        n,
        self.nw,
        nc,
        table.stride(0),
        table.shape[1],
        ex.shape[0],
        sw.shape[0],
        self.r,
        self.ps,
        c.num_reqs.bit_length(),
        e,
        s,
        b,
        num_warps=self.warps,
    )
    status = self.short_flags.cpu().numpy()
    counts = status[:n]
    high = int(counts.max())
    if high > 2048 or (groups and status[n:].max() != 0):
        raise ValueError("invalid compressed position, window or physical page")
    if high > 640:
        self.page_key = None
        self.unusual = getattr(self, "unusual", 0) + 1
        return self.ordinary(sw, ex, raw, table)
    if counts.min() < 640:
        if self.prepared is None or self.prepared.signature != counts.tobytes():
            self.prepared = Prepared(
                self.combined, self.counts, counts, self.cls, self.choice
            )
        self.maps[0] = self.prepared
    self.linked = getattr(self, "linked", 0) + 1
    self.special += 1
    self.entries.append((0, n, nc, int(bool(self.maps)), self.v))
    return True


def budget(self, sw, ex, raw, table):
    if self.pick == "whole" and self.n <= self.limit and self.nc <= self.ceiling:
        enabled = getattr(self, "fuse_short", None)
        if enabled is None:
            pos = getattr(self.cache, "_p_positions", None)
            cost = self.n * (640 + 96) + self.nc // 2
            if cost > 81920 and pos is not None and len(pos) == self.n:
                cost = (
                    self.n * 96
                    + self.nc // 2
                    + int((np.minimum(pos, 128) + np.minimum(pos // self.r, 512)).sum())
                )
            self.fuse_short = enabled = cost <= 81920
        if not enabled:
            return self.overlap(sw, ex, raw, table)
    return self.work(sw, ex, raw, table)
