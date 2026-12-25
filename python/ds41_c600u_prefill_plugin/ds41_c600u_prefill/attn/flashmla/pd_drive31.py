"""Use the original public FP8 pool accessors after store_cache. Only skip the
4D format conversions for P8's standard eager, CP8, V4 branch. Keep checked
launch bindings in this batch, and discard them before buffer reuse.
"""

from typing import TYPE_CHECKING, Any

# Kernel factories bind these globals when cloning the template functions.
if TYPE_CHECKING:
    Schedule: Any = ...

from .pd_ready31 import (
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
)
from .pd_wave31 import (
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
from .pd_ventry31 import Packed


class Pools(Packed):
    def update(self, k, sw, ex):
        self.current = k
        self.window = self.raw(sw)
        self.extra = self.raw(ex) if ex is not None else None


class Reused(Reader):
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
                self.decode = compiled[(grid, 1, 1)]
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
                self.scan = compiled[(self.ext, 1, 1)]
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


class Run(Staged):
    def __init__(self, b, args, *rest):
        self.begin = args
        self.verified = None
        super().__init__(b, args, *rest)
        self.begin = None

    def check(self, args):
        if self.verified is not None:
            saved, result = self.verified
            self.verified = None
            if args is saved:
                return result
        value = super().check(args)
        if self.begin is args:
            self.verified = (args, value)
        return value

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
                if key is not None:
                    self.saved = (key, k + 1)
                    self.rawref = (m, ex, raw, table)
                self.last = (
                    self.pick + ("_masked" if self.maps else "_full") + "_source"
                )
                return y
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


def factory(mode, kind="all"):
    def panel(dev):
        return code(dev, kind)

    class Reg(Regular):
        __call__ = clone(Device.__call__, image=row, panels=panel)

    class Check(Checked):
        __call__ = clone(Device.__call__, image=row, panels=panel)

    class Cache(Run):
        version = mode
        prepare = clone(Staged.prepare, Prepared=Reg)
        regular = clone(Bundle.refresh, Prepared=Reg, aligned=use_vector)
        __call__ = clone(Run.__call__, Schedule=Check)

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
        or torch.cuda.current_stream().cuda_stream != x.stream
    ):
        return
    piece = x.pieces[0]
    b = piece.plans.get(2)
    if b is None or b.saved is None or len(b.entries) != 1:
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


def make(producer):
    general = clone(producer, Packed=Pools)

    def dispatch(b, mode, q, layer, ratio, fb, pool, meta, sink, sw, ex, rank):
        x = getattr(b, "_hey_prefill_group", None)
        if (
            x is not None
            and ratio == 2
            and 2 < layer < 20
            and (layer - 2) % 6
            and mode == "group"
        ):
            try:
                y = direct(x, layer, fb, pool, meta, sw, ex, q, sink, True)
            except BaseException:
                b._hey_prefill_group = None
                raise
            if y is not None:
                return y
        if x is not None and layer in (2, 8, 14) and producer is joint:
            for pc in x.pieces:
                bank = pc.plans.get(2)
                if bank is not None:
                    bank.reader = None
        return general(b, mode, q, layer, ratio, fb, pool, meta, sink, sw, ex, rank)

    return dispatch


raw = make(joint)
fast = make(factory(1))
overlap = make(factory(2))
