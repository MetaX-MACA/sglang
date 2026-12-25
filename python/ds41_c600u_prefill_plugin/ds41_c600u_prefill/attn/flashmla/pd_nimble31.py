"""Shorten the checked launch sequence for Group P. All data pointers and stream
ownership checks are evaluated per layer. The launch function is ephemeral.
"""

from itertools import accumulate
from .pd_drive31 import (
    Run,
    Reused,
    Pools,
    make,
    Reader,
    FP,
    BF,
    U8,
    F32,
    torch,
    math,
    mla31,
    repair,
    _v4,
    _scan,
    gather,
    Staged,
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
    layout,
    use_vector,
    joint,
)
from .pd_fcache31 import _make, prepared, NW
from .pd_live31 import CAP, eligible
from triton import knobs


def current(idx):
    if hasattr(torch._C, "_cuda_getCurrentRawStream"):
        return torch._C._cuda_getCurrentRawStream(idx)
    return torch.cuda.current_stream().cuda_stream


def bind(obj, count, original):
    fn = obj[(count, 1, 1)]
    driver = obj.run
    if (
        type(driver).__name__ != "MacaLauncher"
        or not hasattr(driver, "launch")
        or getattr(driver, "global_scratch_size", 1)
        or getattr(driver, "profile_scratch_size", 1)
    ):
        return fn
    params = (
        count,
        1,
        1,
        original,
        obj.function,
        None,
        None,
        obj.packed_metadata,
        None,
        None,
        None,
    )
    launch = driver.launch
    rt = knobs.runtime

    def start(*args, stream):
        if (
            rt.launch_enter_hook is not None
            or rt.launch_exit_hook is not None
            or stream != original
        ):
            return fn(*args, stream=stream)
        launch(*params, *args)

    return start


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
    c._p_offsets = {1: (bases[1][-1], a1), 2: (bases[2][-1], a2)}
    return c


class Sized(Run):
    def __init__(self, b, args, starts, core, choice, align, policy):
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

        def ints(*size):
            return torch.empty(size, device=q.device, dtype=torch.int32)

        self.combined = ints(self.n, 640)
        self.lens = ints(self.n).fill_(640)
        self.ready = True
        self.maps = {}
        self.prepared = self.last_layout = self.page_key = None
        self.special = self.holes = 0
        if self.pick == "whole":
            if hasattr(c, "_p_offsets"):
                nc, cbase = c._p_offsets[r]
                self.nc, self.base = nc, cbase
            else:
                counts = [
                    x // r if starts[j] < starts[j + 1] else 0
                    for j, x in enumerate(c.seq_lens_cpu)
                ]
                self.nc = nc = sum(counts)
                self.base = torch.tensor(
                    [0, *accumulate(counts)], device=self.dev, dtype=torch.int32
                )
            if nc + self.nw > CAP:
                raise ValueError("oversize history")
            self.ids = ints(nc)
            self.flags = ints(self.n + (nc + 255) // 256)
            self.v = torch.empty(
                ((nc + self.nw + 511) // 512 * 512, 1, 512),
                device=self.dev,
                dtype=torch.bfloat16,
            )[: nc + self.nw]
            self.counts = torch.ones(4096, device=self.dev, dtype=torch.int32)
        else:
            self.slots = ints(self.n * 512)
            self.owner = ints(slots) if self.unique else self.slots
            self.remap = ints(slots) if self.unique else self.slots
            self.ids = ints(self.n * 512) if self.unique else self.slots
            self.flags = ints(self.n + 1)


class Tight(Reader):
    def issue(self, sw, q, s, prebind):
        n = self.n
        stream = self.stream
        if sw is not None:
            ptr = sw.data_ptr()
            layout_key = (sw.shape[0], sw.stride(0))
            stride = layout_key[1]
            slots = layout_key[0] * 256
            nw = self.nw
            stream = self.stream
            if self.decode is not None and layout_key == self.decode_layout:
                self.decode(
                    ptr,
                    ptr,
                    ptr,
                    self.wi.data_ptr(),
                    self.dst.data_ptr(),
                    nw,
                    slots,
                    256,
                    stride,
                    8,
                    0,
                    1,
                    stream=stream,
                )
            elif prebind:
                grid = (nw + 7) // 8
                compiled = _v4[(grid,)](
                    sw.view(FP),
                    sw,
                    sw.view(BF),
                    self.wi,
                    self.dst,
                    nw,
                    slots,
                    256,
                    stride,
                    8,
                    0,
                    1,
                    num_warps=1,
                )
                self.decode = bind(compiled, grid, stream)
                self.decode_layout = layout_key
            else:
                gather(sw, self.wi, 256, self.dst, (1, 8, 1, 0))
        p = self.params
        y = self.first
        if y is None:
            y = q.new_empty(self.shape)
        else:
            self.first = None
        p.q, p.sink, p.out = q.data_ptr(), s.data_ptr(), y.data_ptr()
        for rt, run, args in self.launch:
            status = run(*args)
            if status:
                mla31._check(rt, status)
        if self.masked:
            if self.scan is not None:
                self.scan(
                    p.q,
                    p.kv,
                    p.ix,
                    p.sink,
                    p.hint,
                    p.out,
                    p.mx,
                    p.lse,
                    self.counter.data_ptr(),
                    n,
                    16,
                    640,
                    16,
                    32,
                    True,
                    stream=stream,
                )
            elif prebind:
                compiled = _scan[(self.ext,)](
                    q,
                    self.v,
                    self.ix,
                    s,
                    self.l,
                    y,
                    self.mx,
                    self.lse,
                    self.counter,
                    n,
                    16,
                    640,
                    16,
                    32,
                    True,
                    num_warps=4,
                    num_stages=1,
                )
                self.scan = bind(compiled, self.ext, stream)
            else:
                repair(
                    (q[:, 0], self.v, self.ix, s, self.l),
                    y,
                    self.mx,
                    self.lse,
                    self.counter,
                )
        p.q = p.sink = p.out = None
        return y


def direct(x, k, fb, pool, m, sw, ex, q, s, prebind):
    n = x.n
    dev = x.dev
    if (
        x.real != n
        or not 0 < n <= 2048
        or not x.reuse_groups
        or x.expected != k
        or x.packed.pool is not pool
        or x.pool is not x.packed
        or x.cache is not x.b.forward_metadata.sparse_prefill_cache
        or x.b.forward_metadata.late_layer_tail is not None
        or pool.request_window is not None
        or getattr(x.b, "is_dspark_draft", False)
        or x.b.head_dim_v != 512
        or not math.isclose(x.b.softmax_scale, 512**-0.5, rel_tol=1e-7)
        or q.device != dev
        or q.dtype != BF
        or q.shape != (n, 1, 64, 512)
        or not q.is_contiguous()
        or q.data_ptr() % 16
        or s is None
        or s.device != dev
        or s.dtype != F32
        or s.shape != (64,)
        or not s.is_contiguous()
        or s.data_ptr() % 16
        or torch.cuda.is_current_stream_capturing()
        or torch.cuda.current_device() != dev.index
        or current(dev.index) != x.stream
    ):
        return
    piece = x.pieces[0]
    b = piece.plans.get(2)
    if (
        b is None
        or x.cache.swa_token_ids is not b.wi
        or b.saved is None
        or len(b.entries) != 1
    ):
        return
    key, next_id = b.saved
    if (
        next_id != k
        or key[0] != 2 + 6 * ((k - 2) // 6)
        or pool.source_layer_of(k) != key[0]
    ):
        return
    prev, prior, raw, table = b.rawref
    if (
        m is not prev
        or m.page_table is not table
        or m.sparse_raw_indices(2) is not raw
        or raw.data_ptr() != key[3]
        or not raw.is_contiguous()
        or raw.device != dev
        or raw.dtype != torch.int32
        or raw.ndim != 2
        or raw.shape[1] != 512
        or raw.shape[0] < n
        or (table.data_ptr(), table.stride(), table.shape) != key[4:7]
        or table.device != dev
        or table.dtype != torch.int32
    ):
        return
    if (
        pool.get_extra_key_layout(k) != b.v4
        or pool.get_swa_key_layout() != b.v4
        or pool.get_extra_key_page_size(k) != 128
        or ex is None
        or sw is None
        or ex.device != dev
        or sw.device != dev
        or sw.dtype not in (FP, U8)
        or ex.dtype not in (FP, U8)
        or ex.ndim != 2
        or ex.shape != prior.shape
        or ex.stride() != key[2]
        or ex.data_ptr() != key[1]
        or sw.ndim != 2
        or sw.shape[0] != b.spec[0]
        or sw.shape[1] < 256 * 584
        or sw.stride(1) != 1
        or sw.stride(0) < sw.shape[1]
        or (sw.stride(0) | sw.data_ptr()) % 16
        or sw.shape[1] % 2
    ):
        return
    a, j, nc, mask, v = b.entries[0]
    plan = b.maps.get(0)
    if a or j != n or (mask and (plan is None or len(plan.slabs) != 1)):
        return
    reader = getattr(b, "reader", None)
    if reader is None:
        b.reader = reader = Reused(b, q, s, v, plan, nc, x.stream, mask)
    if reader.plan is not plan or reader.v is not v or reader.wi is not b.wi:
        raise ValueError("reader plan lifetime changed")
    sv = sw
    if sv.dtype != U8:
        sv = sv.view(U8)
    x.packed.window = sv
    x.packed.extra = prior
    x.packed.current = k
    y = reader.issue(sv, q, s, prebind)
    b.saved = (key, k + 1)
    b.hits += 1
    piece.hits += 1
    x.hits += 1
    b.last = piece.last = x.last = b.pick + ("_masked" if mask else "_full") + "_reader"
    x.expected = k + 1
    x.fast_hits = getattr(x, "fast_hits", 0) + 1
    return y


def factory(mode, kind="all", light=True, packed=True):
    cls = Tight if light else Reused
    base = Sized if packed else Run
    inline = clone(direct, Reused=cls)

    def panel(dev):
        return code(dev, kind)

    class Reg(Regular):
        __call__ = clone(Device.__call__, image=row, panels=panel)

    class Check(Checked):
        __call__ = clone(Device.__call__, image=row, panels=panel)

    class Cache(base):
        version = mode
        prepare = clone(Staged.prepare, Prepared=Reg)
        regular = clone(Bundle.refresh, Prepared=Reg, aligned=use_vector)
        __call__ = clone(Run.__call__, Schedule=Check, Reused=cls)

    class Part(Segment):
        apply = clone(Piece.run, Bank=Cache, Schedule=Check, gather_swizzled=use_vector)

    class Reader(BoundReader):
        __init__ = clone(BoundReader.__init__, image=row, panels=panel)

    class Fast(Aligned):
        create = clone(Fused.__init__, Segment=Part)
        create.__kwdefaults__ = dict(Fused.__init__.__kwdefaults__)

        def __init__(self, b, **kw):
            self.create(b, **kw)
            if packed and self.fused and hasattr(self.cache, "_p_offsets"):
                if self.starts == self.pieces[0].starts:
                    self.pieces[0].cache._p_offsets = self.cache._p_offsets
                del self.cache._p_offsets

        setup = clone(Union.__init__, Piece=Part)
        setup.__kwdefaults__ = dict(Union.__init__.__kwdefaults__)
        __call__ = clone(Rapid.__call__, BoundReader=Reader)

    prod = (
        clone(choose, prepared=clone(prepared, build=build))(Fast)
        if packed
        else choose(Fast)
    )
    return clone(make, direct=inline)(prod)


stream = factory(1, light=False, packed=False)
small = factory(1, light=True, packed=False)
fast = factory(1)
offset = factory(1, light=False)
overlap = factory(2)
