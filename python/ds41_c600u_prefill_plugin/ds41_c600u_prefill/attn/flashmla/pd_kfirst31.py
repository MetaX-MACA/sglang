"""P13. Start the first window once its complete metadata has passed
the normal checks. Form the compressed reader state while that window is
running. The useful window positions, addresses and timing boundary do
not change. A single-use handle belongs to one eager forward.
"""

from typing import TYPE_CHECKING, Any

# Kernel factories bind these globals when cloning the template functions.
if TYPE_CHECKING:
    Packed: Any = ...
    build: Any = ...
    fixed: Any = ...
    producer: Any = ...
    score: Any = ...

from types import SimpleNamespace as Obj
from .pd_kstage31 import (
    NW,
    torch,
    accumulate,
    _one,
    _prepare,
    host,
    legacy,
    clone,
    Fused,
    Window,
    Segment,
    math,
    resolve,
    route,
    _dispatcher,
)
from .pd_fcache31 import matches, matches_runtime
from .pd_ktail31 import pad, current, window_pool
from .pd_drive31 import Pools
from . import pd_knext31 as prod
from .pd_shortbind31 import bind
from . import pd_kcast31 as cast


def begin(b, pool, entry, dev, pages, n, m, wi, ix, lengths, valid, counter):
    q, s, raw, ex = entry
    if (
        not 256 < n <= 2048
        or not 0 < m <= n <= m + 8
        or not m <= valid <= 128 * m
        or counter is None
        or prod.enabled() is None
    ):
        return
    if (
        b.head_dim_v != 512
        or not math.isclose(b.softmax_scale, 512**-0.5, rel_tol=1e-7)
        or s is None
        or s.shape != (64,)
        or s.dtype != torch.float32
        or s.device != dev
        or not s.is_contiguous()
        or s.data_ptr() % 16
        or not wi.is_contiguous()
        or wi.dtype != torch.int32
    ):
        return
    p = Pools(pool)
    p.update(0, raw, ex)
    sw = window_pool(p, 0, dev)
    if sw.shape[0] != pages or (sw.stride(0) | sw.data_ptr()) % 16 or sw.shape[1] % 2:
        return
    if m != n:
        q = q[:m]
    stream = current(dev.index)
    w = Window.__new__(Window)
    w.n, w.w, w.dev = m, 128, dev
    w.padded, w.useful = 128 * m, valid
    w.grouped = False
    w.repairs = 0
    w.ix = ix[:m]
    w.lengths = lengths
    w.counter = counter
    w.slabs = [
        (
            0,
            m,
            m,
            128 if valid == 128 * m else -128,
            w.ix[:, None],
            lengths[:m],
            None,
            None,
        )
    ]
    v = torch.empty((len(wi), 1, 512), device=dev, dtype=torch.bfloat16)
    desc = Obj(wi=wi, window=w, v=v, physical=n)
    # Identical seat validation and 128-wide main, repair and tail launches.
    op = producer(desc, q, s, stream, score)
    y = op.issue(sw, q, s, True)
    return (p, stream, desc, op, y if n == m else pad(y, n))


def ready(b, fb, pool, meta, n, rank, dev, pages, entry):
    from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import (
        SparsePrefillChunkCache,
    )

    if n > 2048 or n <= 0 or meta.request_window_layout is not None:
        return None
    helper = host()
    if helper is None:
        return legacy(b, fb, pool, meta, n, rank, dev, pages)
    seq = fb.seq_lens_cpu.tolist()
    app = list(map(int, fb.extend_seq_lens_cpu))
    nr = len(seq)
    if not (
        len(app) == nr
        and 0 < nr <= 32
        and 0 <= rank < 8
        and 0 < pages <= ((2**31 - 1) // 256)
        and all(
            type(p) is int and 0 <= a <= p <= 1048576 and p for p, a in zip(seq, app)
        )
    ):
        raise ValueError("invalid CPU request geometry")
    lookup = b.req_to_token
    mapping = pool.full_to_swa_index_mapping
    ids = fb.req_pool_indices
    pos1 = meta.seq_lens_casual
    seqgpu = fb.seq_lens
    addgpu = fb.extend_seq_lens
    if (
        torch.cuda.current_device() != dev.index
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    ref = None
    probe = False
    width = max(seq)
    if nr == 1:
        nw = min(seq[0], app[0] + 127)
        count = (app[0] + 7 - rank) // 8
        starts = [0, count]
        n1, n2 = seq[0], seq[0] // 2
    else:
        lens = [min(x, a + 127) for x, a in zip(seq, app)]
        nw = sum(lens)
        starts = [0] + [(s + 7 - rank) // 8 for s in accumulate(app)]
        count = starts[-1]
        if not count:
            return None
        active = [j for j in range(nr) if starts[j] != starts[j + 1]]
        common = min(seq[i] for i in active) // 256
        u1 = [
            0,
            *accumulate(
                p if lo < hi else 0 for p, lo, hi in zip(seq, starts, starts[1:])
            ),
        ]
        u2 = [
            0,
            *accumulate(
                p // 2 if lo < hi else 0 for p, lo, hi in zip(seq, starts, starts[1:])
            ),
        ]
        n1, n2 = u1[-1], u2[-1]
        tab = getattr(meta, "page_table", None)
        probe = (
            len(active) > 1
            and common >= 8
            and n1 >= 32768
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
        ref = (
            starts
            + [0, *accumulate(lens)]
            + [p - l for p, l in zip(seq, lens)]
            + lens
            + seq
            + app
            + u1
            + u2
        )
    if nw > NW:
        return None
    if count > n:
        raise ValueError("incomplete physical query buffer")
    if not count:
        return None
    size = n + (nw + 127) // 128 + nr
    pack = helper.frame(
        ids,
        seqgpu,
        addgpu,
        lookup,
        mapping,
        pos1,
        dev.index,
        nr,
        n,
        nw,
        count,
        width,
        8 * nr if probe else 0,
        ref,
    )
    if pack is None:
        return legacy(b, fb, pool, meta, n, rank, dev, pages)
    (
        data,
        qbase,
        woff,
        wbeg,
        wlen,
        ref_seq,
        ref_add,
        a1,
        a2,
        lengths,
        pos,
        wi,
        status,
        ix,
        clean,
        short,
    ) = pack
    if nr == 1:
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
    returned = status.cpu()
    useful = helper.status(returned, count, size)
    receipt = status[count : count + 1]
    first = begin(
        b, pool, entry, dev, pages, n, count, wi, clean, lengths, useful, receipt
    )
    z = returned.numpy()
    c = SparsePrefillChunkCache(
        num_reqs=nr,
        seq_lens_cpu=seq,
        num_qo_tokens=n,
        max_seq_len=width,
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
        c0_combined_lens=short,
    )
    c._p_positions = z[:count]
    c._p_verified = (starts, pages, clean, lengths, useful)
    c._p_offsets = {1: (n1, a1), 2: (n2, a2)}
    c._p_receipt = receipt
    if first is not None:
        c._p_open = first
    if probe:
        sample = z[size:].reshape(nr, 8)[active]
        if sample.min() >= 0:
            c._p_savings = (
                sum(len(active) - len(set(col.tolist())) for col in sample.T)
                * common
                * 32
            )
    return c


class Received:
    def __init__(self, b, *, reuse_groups, core, choice="panel", align=1, policy=route):
        c = b.forward_metadata.sparse_prefill_cache
        if not hasattr(c, "_p_verified"):
            self.fused = False
            return Fused.__init__(
                self,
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
        self.core = resolve(core)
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
        if hasattr(c, "_p_open"):
            p, stream, desc, op, y = c._p_open
            del c._p_open
            if not (
                stream == self.stream
                and op.stream == stream
                and op.plan is desc.window
                and desc.wi is part.wi
                and op.v is desc.v
                and desc.window.counter is c._p_receipt
            ):
                raise ValueError("stale first window")
            del c._p_receipt
            part.physical = self.n
            part.v = desc.v
            part.window = desc.window
            part.window.core = self.core
            self.sw_launch = op
            self.packed = self.pool = p
            self.last = part.last = "window_masked" if op.masked else "window128"
            self._p_ready = y
            self.started = True
            return
        part.v = torch.empty((len(part.wi), 1, 512), device=dev, dtype=torch.bfloat16)
        w = part.window = Window.__new__(Window)
        w.n, w.w, w.dev, w.core = m, 128, dev, self.core
        w.padded, w.useful = 128 * m, valid
        w.grouped = False
        w.repairs = 0
        w.ix = ix[:m]
        w.lengths = lens
        if hasattr(c, "_p_receipt"):
            w.counter = c._p_receipt
            del c._p_receipt
        else:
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
            if len(q) > 256:
                current = ready(
                    b,
                    fb,
                    pool,
                    meta,
                    len(q),
                    rank,
                    q.device,
                    len(sw),
                    (q, sink, sw, ex),
                )
            else:
                current = build(b, fb, pool, meta, len(q), rank, q.device, len(sw))
            if current is None:
                current = b._build_sparse_prefill_chunk_cache(
                    fb, meta, num_qo_tokens=len(q)
                )
            b.forward_metadata.sparse_prefill_cache = current
        state = fixed(q.device.index)(b, reuse_groups=mode == "group")
        if hasattr(state, "_p_ready"):
            y = state._p_ready
            del state._p_ready
            state.expected = 1
            b._hey_prefill_group = state
            return y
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


def start(light=False, pointers=False):
    settings = {}
    if light:

        class Light(prod.sw.Prepared):
            straight = cast.Light.issue
            checked = cast.End.withzero

        settings["Prepared"] = Light
    first = clone(
        begin, producer=clone(prod.create, **settings), score=prod.binary("c5q3a1")
    )
    config = dict(
        sw=Obj(Received=Received),
        _dispatcher=clone(
            _dispatcher, prepared=clone(prepared, ready=clone(ready, begin=first))
        ),
    )
    if pointers:
        config["decoded"] = cast.paired
    return clone(prod.dispatch, **config)()


fast = start()
bound = start(True)
both = start(True, True)
