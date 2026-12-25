"""P12 checked SWA startup. No buffers cross requests or streams. The
two 128-key kernels have the original 0.5.21 sink and repair launch and
the same dequantization, metadata, tail extension and query order as P11.
"""

from .pd_kwarm31 import (
    make,
    plan,
    paired,
    clone,
    frame,
    host,
    legacy,
    NW,
    torch,
    accumulate,
    _one,
    _prepare,
)
from . import pd_kjoint31 as j
from .pd_klink31 import bound, decoded
from .pd_fcache31 import math, bound as resolve, route, Window, Segment, Fused
from .pd_ktail31 import _dispatcher, output_buffer
from .pd_ksfast31 import load as pinned
from .pd_swa31 import load as auxiliary
from functools import lru_cache
import ctypes as ct


def ready(b, fb, pool, meta, n, rank, dev, pages):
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
    if count <= 160:
        # Flags [n,size) were read on the CPU and individually checked.
        # They are not input to any later metadata or gather operation.
        assert n + 2 <= size
        a1._reserve_counter = status[n : n + 1]
        a2._reserve_counter = status[n + 1 : n + 2]
    # Reuse a word from the fully validated interval [count,size).
    # The two small plans may own n and n+1. The window owns neither.
    pos0 = count if count < n or count > 160 else n + 2
    if pos0 < size:
        assert count <= pos0 and (count > 160 or pos0 not in (n, n + 1))
        c._p_receipt = status[pos0 : pos0 + 1]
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


SOURCE = j.SOURCE.replace(
    "n<1||n>256||nc<0||nc>1048576", "n<1||n>(pitch==128?2048:256)||nc<0||nc>1048576"
)
assert SOURCE != j.SOURCE
backend = lru_cache(None)(clone(j.original.__wrapped__, SOURCE=SOURCE))
enabled = lru_cache(None)(clone(j.discover.__wrapped__, backend=backend))


class Prepared:
    straight = j.Normal.issue
    checked = j.Tail.withzero

    def issue(self, sw, q, s, prebind):
        if self.n != self.physical:
            if self.masked and prebind:
                self.first = q.new_empty((self.physical, 64, 512))
                return self.checked(sw, q, s, prebind)
            self.first = output_buffer(q, self.n, self.physical)
        return self.straight(sw, q, s, prebind)


def create(f, q, s, stream, provider):
    w = f.window
    n = w.n
    physical = getattr(f, "physical", n)
    if not (
        0 < n <= physical <= min(2048, n + 8)
        and len(w.slabs) == 1
        and n == q.shape[0]
        and w.w == 128
        and w.padded == 128 * n
        and 0 < w.useful <= 128 * n
        and enabled() is not None
    ):
        return j.window(f, q, s, stream)
    a, b, r, wide, ix, l, words, src = w.slabs[0]
    mask = w.useful != 128 * n
    if (
        a
        or b != n
        or r != n
        or wide != (-128 if mask else 128)
        or words is not None
        or src is not None
        or ix.data_ptr() != w.ix.data_ptr()
        or l.data_ptr() != w.lengths.data_ptr()
    ):
        raise ValueError("invalid complete SWA plan")
    pack = enabled().seat(q, s, f.v, f.wi, ix, l, 0, 128, stream, 0)
    if pack is None:
        return j.window(f, q, s, stream)
    op = Prepared()
    op.dst, op.mx, op.lse, raw = pack
    op.shape = (n, 64, 512)
    op.nw, op.n = f.wi.shape[0], n
    op.physical, op.masked = physical, mask
    op.stream = stream
    op.v, op.wi, op.plan = f.v, f.wi, w
    op.ix, op.l, op.counter = ix, l, w.counter
    op.ext = (n + 15) // 16 + (physical - n) * 32
    op.first = op.scan = op.decode = op.decode_layout = None
    pp = op.params = j.mla31.Params.from_buffer_copy(raw)
    dev = q.device.index
    if mask:
        kernels = [(min(n, 28), j.row(dev, 4))]
    else:
        pp.lens = None
        g = 1 if n % 16 else 16
        kernels = [(min(n, 28), provider(dev)), (n // g, auxiliary(dev, g))]
    op.sized = ct.c_size_t(ct.sizeof(pp))
    op.extra = (j.mla31.PTR * 5)(1, ct.addressof(pp), 2, ct.addressof(op.sized), None)
    op.launch = [
        (
            rt,
            rt.mcModuleLaunchKernel,
            (fn, grid, 1, 1, 512, 1, 1, 131072, stream, None, op.extra),
        )
        for grid, (rt, _, fn) in kernels
    ]
    return op


def method(receive, desc, bind=False, sw=pinned, factory=make):
    init = bound if bind else factory
    if receive:
        init = clone(init, frame=ready, _dispatcher=clone(_dispatcher, Fused=Received))
    if desc:
        init = clone(init, window=lambda f, q, s, st: create(f, q, s, st, sw))
    return clone(plan, make=lambda p, r: init(decoded if bind else p, r))(1, 1)


receipt = method(1, 0)
fast = method(1, 1)
packet = method(0, 1)
linked = method(1, 1, 1)
