"""Produce initialized length workspaces for both compression ratios as
part of the same validated metadata grid. Two disjoint 4352-word slices,
no previous batch state. The padded words have the original value 640.
"""

from .pd_kbank31 import Local as Base, eligible, clone, torch, current, CAP, NW
from .pd_kwarm31 import host, accumulate, legacy, make, paired, plan
from .pd_kstage31 import ready, Received, _dispatcher
from . import pd_kjoint31 as j
from .pd_kmap31 import _singleton, general_prepare, Binding
from .pd_wave31 import triton, tl
from functools import lru_cache


@triton.jit
def _space(extra, pid):
    off = pid * 256 + tl.arange(0, 256)
    tl.store(extra + off, tl.full([256], 640, tl.int32))


@triton.jit
def _mono(
    extra,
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
    k = n + (nw + 127) // 128 + 1
    if pid < k:
        _singleton(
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
        )
    else:
        _space(extra, pid - k)


@triton.jit
def _many(
    extra,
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
    pid = tl.program_id(0)
    k = n + (nw + 127) // 128 + nr
    if pid < k:
        general_prepare(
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
            NB,
            PROBE,
        )
    else:
        _space(extra, pid - k)


single = j.Group(Binding(_mono, 14))
many = j.Group(Binding(_many, 18, 28))


def insert(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)


def inject(s):
    s = insert(
        s,
        "argc!=4 || !THPVariable_CheckExact(a[0])",
        "argc!=6 || !THPVariable_CheckExact(a[0]) || !THPVariable_CheckExact(a[4])",
    )
    return insert(
        s,
        "auto sizes=at::full({4096+n},640,opts);",
        """
        auto r=integer(a[5]);
        const auto& space=THPVariable_Unpack(a[4]);
        if((r!=1&&r!=2)||space.device()!=t.device()||space.scalar_type()!=at::kInt||
           !space.is_contiguous()||space.dim()!=2||space.size(0)!=2||space.size(1)!=4352||
           space.storage().is_alias_of(t.storage()))
            throw std::invalid_argument("invalid length workspace");
        auto sizes=space.select(0,r-1);
    """,
    )


SOURCE = inject(j.SOURCE)
backend = lru_cache(None)(clone(j.original.__wrapped__, SOURCE=SOURCE))
padded = lru_cache(None)(clone(j.discover.__wrapped__, backend=backend))


def reserve(q, n, nc, nw, base, r):
    extra = getattr(base, "_reserve_sizes", None)
    if extra is None:
        return host().scratch(q, n, nc, nw)
    del base._reserve_sizes
    return padded().scratch(q, n, nc, nw, extra, r)


def issue_frame(b, fb, pool, meta, n, rank, dev, pages):
    from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import (
        SparsePrefillChunkCache,
    )

    if n > 256 or padded() is None:
        return ready(b, fb, pool, meta, n, rank, dev, pages)
    if n <= 0 or meta.request_window_layout is not None:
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
    extra = torch.empty((2, 4352), dtype=torch.int32, device=dev)
    groups = size + 34
    if nr == 1:
        single[(groups,)](
            extra,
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
        many[(groups,)](
            extra,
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
    a1._reserve_sizes = extra
    a2._reserve_sizes = extra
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


class Local(Base):
    def __init__(self, b, args, starts, core, choice, align, policy):
        c = b.forward_metadata.sparse_prefill_cache
        if (
            len(args[0]) > 256
            or not hasattr(c, "_p_offsets")
            or c._p_offsets[args[2]][0] > 65536
            or policy(c, args, starts) != "whole"
            or host() is None
        ):
            return super().__init__(b, args, starts, core, choice, align, policy)
        self.begin = args
        self.verified = None
        from sglang.srt.layers.attention.deepseek_v4_backend import KVLayout

        c = self.cache = b.forward_metadata.sparse_prefill_cache
        proof = b.verified
        if not (
            proof[0] is c
            and proof[1] is c.swa_token_ids
            and proof[2] == tuple(starts)
            and len(starts) == c.num_reqs + 1
            and starts[-1] == len(args[0])
            and starts[0] == 0
            and 0 < len(c.swa_token_ids) <= NW
            and c.num_reqs == len(c.seq_lens_cpu)
            and c.seq_lens.shape == (c.num_reqs,)
            and c.query_start_loc.shape == (c.num_reqs + 1,)
            and eligible(b, args)
            and choice in ("auto", "panel", "runs", "single")
            and align == 1
        ):
            raise ValueError("invalid or expired local proof")
        self.v4 = KVLayout.V4
        self.b = b
        self.choice = choice
        self.align = align
        self.starts = starts
        self.pick = policy(c, args, starts)
        if self.pick not in ("whole", "direct", "compact"):
            raise ValueError("unknown access route")
        self.unique = self.pick == "compact"
        self.cls = core
        q, k, r, fb, p, m, s = args
        # Live.check reads only the pool identity. The query is never held.
        self.args = (None, None, None, None, p, None, None)
        self.r = r
        self.ps = 256 // r
        self.n = len(q)
        self.dev = q.device
        self.stream = current(q.device.index)
        self.wi = c.swa_token_ids
        self.nw = len(self.wi)
        self.entries = []
        self.state = self.rawref = self.saved = self.v = None
        self.mode = "live"
        self.last = "empty"
        self.gathers = self.hits = 0
        pools = self.check(args)
        if pools is None:
            raise ValueError("invalid KV or indices")
        sw, ex, raw, table = pools
        self.begin = None
        self.spec = (len(sw), len(ex))
        slots = len(ex) * self.ps
        if not 0 < slots <= CAP * 64 or len(sw) != proof[3]:
            raise ValueError("KV pool size changed")
        self.ready = True
        self.maps = {}
        self.prepared = self.last_layout = self.page_key = None
        self.special = self.holes = 0
        self.nc, self.base = c._p_offsets[r]
        if self.nc + self.nw > CAP:
            raise ValueError("oversize history")
        (
            self.combined,
            self.lens,
            self.ids,
            self.flags,
            self.v,
            self.counts,
            self.short_flags,
        ) = reserve(q, self.n, self.nc, self.nw, self.base, r)
        self.short_arena = True

        if getattr(self, "short_arena", False) and self.n <= 160:
            slot = getattr(self.base, "_reserve_counter", None)
            if slot is not None:
                if (
                    slot.device != self.dev
                    or slot.dtype != torch.int32
                    or slot.shape != (1,)
                ):
                    raise ValueError("invalid repair slot")
                self.combined._reserve_counter = slot
                del self.base._reserve_counter


def experiment(lengths, block=make):
    prepared = clone(
        block,
        frame=issue_frame if lengths else ready,
        Wrapped=Local if lengths else block.__globals__["Wrapped"],
        _dispatcher=clone(_dispatcher, Fused=Received),
    )
    return clone(plan, make=prepared)(1, 1)


fast = experiment(True)
receipt = experiment(False)
