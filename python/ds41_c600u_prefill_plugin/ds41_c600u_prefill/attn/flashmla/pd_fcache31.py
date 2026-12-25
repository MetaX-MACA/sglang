"""Build CP8 sparse P metadata in one checked device pass.
Uses the original 0.5.21 SparsePrefillChunkCache object and original raw KV pool.
Only the usual no-request-window, no-explicit-tail EXTEND layout is fused.
"""

from typing import TYPE_CHECKING, Any

# Kernel factories bind these globals when cloning the template functions.
if TYPE_CHECKING:
    fixed: Any = ...

from functools import partial, lru_cache
from itertools import accumulate
import math
from .pd_amort31 import Segment, Compact, Window, torch, triton, tl, NW
from .pd_hot31 import Rapid, Vector
from .pd_union31 import route, bound
from .pd_ventry31 import Packed, selected, matches, matches_runtime
from .pd_ragplan31 import clone


@triton.jit
def _owner(off, x, nr, steps: tl.constexpr):
    lo = 0 * x
    hi = lo + nr
    for _ in tl.static_range(steps):
        mid = (lo + hi + 1) // 2
        valid = lo < hi
        edge = tl.load(off + mid, valid, other=0)
        high = valid & (x >= edge)
        lo = tl.where(high, mid, lo)
        hi = tl.where(valid & ~high, mid - 1, hi)
    return tl.minimum(nr - 1, lo)


@triton.jit
def _make(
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
    NB: tl.constexpr,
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
    data = torch.tensor(
        starts + sw + first + lens + seq + app, dtype=torch.int32, device=dev
    )
    qbase, woff, wbeg, wlen, ref_seq, ref_add = data.split(
        [nr + 1, nr + 1, nr, nr, nr, nr]
    )
    size = n + (nw + 127) // 128 + nr
    storage = ints(2048 + n + nw + size)
    lengths, pos, wi, status = storage.split([2048, n, nw, size])
    ix, clean = ints(2, n, 128).unbind(0)
    _make[(size,)](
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
        nr.bit_length(),
        num_warps=1,
    )
    status = status.cpu().numpy()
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
    return c


class Fused(Compact):
    def __init__(self, b, *, reuse_groups, core, choice="panel", align=1, policy=route):
        c = b.forward_metadata.sparse_prefill_cache
        if not hasattr(c, "_p_verified"):
            self.fused = False
            return super().__init__(
                b,
                reuse_groups=reuse_groups,
                core=core,
                choice=choice,
                align=align,
                policy=policy,
            )
        if b.head_dim_v != 512 or not math.isclose(
            b.softmax_scale, 512**-0.5, rel_tol=1e-7
        ):
            raise ValueError("unexpected head geometry")
        self.fused = True
        starts, pages, ix, lens, valid = c._p_verified
        del c._p_verified
        self.cache = c
        self.b = b
        self.reuse_groups = reuse_groups
        self.choice = choice
        self.align = align
        self.core = bound(core)
        self.policy = policy
        self.dev = dev = c.query_pos.device
        self.stream = torch.cuda.current_stream().cuda_stream
        self.n = c.num_qo_tokens
        self.starts = starts
        self.real = m = starts[-1]
        self.hits = self.gathers = self.fallbacks = 0
        self.last = "new"
        self.pool = None
        self.pieces = [Segment(self, 0, m, starts)]
        part = self.pieces[0]
        part.sw_rows = pages
        part.bk.verified = (part.cache, part.wi, tuple(part.starts), pages)
        part.v = torch.empty((len(part.wi), 1, 512), device=dev, dtype=torch.bfloat16)
        w = part.window = Window.__new__(Window)
        w.n, w.w, w.dev, w.core = m, 128, dev, self.core
        w.padded, w.useful = 128 * m, valid
        w.grouped = False
        w.repairs = 0
        w.ix = ix[:m]
        w.lengths = lens
        w.counter = torch.zeros(1, device=dev, dtype=torch.int32)
        w.slabs = [
            (
                0,
                m,
                m,
                128 if valid == 128 * m else -128,
                w.ix[:, None],
                lens[:m],
                None,
                None,
            )
        ]


class Both(Fused, Rapid):
    pass


class Aligned(Fused, Vector):
    pass


def prepared(b, mode, q, layer, ratio, fb, pool, meta, sink, sw, ex, rank):
    """One serial eager P call. Layer 20 retires the plan before bounded SWA."""
    args = q, layer, ratio, fb, pool, meta, sink
    if layer == 0:
        b._hey_prefill_group = None
    state = getattr(b, "_hey_prefill_group", None)
    current = b.forward_metadata.sparse_prefill_cache
    if (
        mode not in ("dynamic", "group")
        or not 0 <= layer <= 20
        or ratio != (0 if layer < 2 else (2 if layer < 20 else 1))
        or not q.is_cuda
        or q.dtype != torch.bfloat16
        or q.shape[1:] != (1, 64, 512)
        or not q.is_contiguous()
        or q.data_ptr() % 16
        or q.ndim != 4
        or torch.cuda.is_current_stream_capturing()
        or "C600-U" not in torch.cuda.get_device_name(q.device)
        or pool.request_window is not None
        or b.forward_metadata.late_layer_tail is not None
        or getattr(b, "is_dspark_draft", False)
    ):
        b._hey_prefill_group = None
        return b._forward_prefill_sparse(*args)
    if layer == 0:
        if not matches_runtime() or not matches(b, pool):
            return b._forward_prefill_sparse(*args)
        if current is None:
            current = build(b, fb, pool, meta, len(q), rank, q.device, len(sw))
            if current is None:
                current = b._build_sparse_prefill_chunk_cache(
                    fb, meta, num_qo_tokens=len(q)
                )
            b.forward_metadata.sparse_prefill_cache = current
        state = fixed(q.device.index)(b, reuse_groups=mode == "group")
        state.packed = Packed(pool)
        b._hey_prefill_group = state
    elif (
        state is None
        or state.cache is not current
        or state.reuse_groups != (mode == "group")
        or state.packed.pool is not pool
        or state.expected != layer
    ):
        b._hey_prefill_group = None
        return b._forward_prefill_sparse(*args)
    try:
        state.packed.update(layer, sw, ex)
        y = state(q, layer, ratio, fb, state.packed, meta, sink)
        state.expected = layer + 1
    except BaseException:
        b._hey_prefill_group = None
        raise
    if layer == 20:
        b._hey_prefill_group = None
    return y


def choose(kind):
    @lru_cache(None)
    def fixed(device):
        return partial(kind, core=selected(device)["winner"])

    return clone(prepared, fixed=fixed)


fold = choose(Fused)
both = choose(Both)
aligned = choose(Aligned)
