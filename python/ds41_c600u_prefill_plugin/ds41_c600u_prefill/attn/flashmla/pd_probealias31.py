"""Classify reusable prefix pages in the existing CP8 geometry-validation pass.
A sample is a scheduling hint only. It never authorizes a load or cache hit.
Every actual address passes the normal page and slot checks.
"""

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
        tl.store(status + i, tl.where(bad, -1, length))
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
    c._p_verified = (starts, pages, clean, lengths, int(status[:count].sum()))
    c._p_offsets = {1: (bases[1][-1], a1), 2: (bases[2][-1], a2)}
    if probe:
        sample = host[size:].reshape(nr, 8)[active]
        if sample.min() >= 0:
            common_saved = sum(len(active) - len(set(col.tolist())) for col in sample.T)
            c._p_savings = common_saved * common * 32
    return c
