"""P13. Keep only byte views of a KV page at the launcher.
All affine offsets are in bytes until the same aligned RoPE column is
reinterpreted as BF16. Retain exact E4M3FN conversion, scale and guards.
"""

from .pd_kmap31 import _combined, Binding
from .pd_kbank31 import torch, FP, BF, RowsPlan as Prepared
from .pd_kv431 import _both as combined, validate_pool, triton, tl, use_vector
from .pd_kjoint31 import Group, clone, host
from . import pd_kjoint31 as j
from . import pd_knext31 as prod
from . import pd_kshard31 as shard
from .pd_ktail31 import _dispatcher


@triton.jit
def _bytes(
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
    e,
    s,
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
    _combined(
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
        e.to(tl.pointer_type(tl.float8e4nv)),
        e,
        e.to(tl.pointer_type(tl.bfloat16)),
        s.to(tl.pointer_type(tl.float8e4nv)),
        s,
        s.to(tl.pointer_type(tl.bfloat16)),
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
        R,
        PS,
        NB,
        E,
        S,
        B,
    )


@triton.jit
def _pages(
    e,
    eids,
    s,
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
    FRONT: tl.constexpr,
):
    combined(
        e.to(tl.pointer_type(tl.float8e4nv)),
        e,
        e.to(tl.pointer_type(tl.bfloat16)),
        eids,
        s.to(tl.pointer_type(tl.float8e4nv)),
        s,
        s.to(tl.pointer_type(tl.bfloat16)),
        sids,
        out,
        nc,
        nw,
        ecap,
        scap,
        PS,
        E,
        S,
        B,
        FRONT,
    )


_source = Group(Binding(_bytes, 15))
_both = Group(Binding(_pages, 5))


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
        ex,
        sw,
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

    if getattr(self, "short_arena", False) and n <= 160 and self.choice == "panel":
        stats = host().inspect_rows(self.short_flags.cpu(), n, groups)
        if stats[0] > 640:
            self.page_key = None
            self.unusual = getattr(self, "unusual", 0) + 1
            return self.ordinary(sw, ex, raw, table)
        if stats[-1] is not None:
            if self.prepared is None or self.prepared.signature != stats[-1]:
                self.prepared = Prepared(
                    self.combined, self.counts, stats, self.cls, self.choice
                )
            self.maps[0] = self.prepared
    else:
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


def paired(sw, ex, ps, wi, ids, v, front=True):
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
        ex,
        ids,
        sw,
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
        front,
        num_warps=1,
    )


from .pd_wisp31 import gather, repair, mla31
from .pd_shortbind31 import bind
from types import SimpleNamespace

_v4, _scan = j.dec, j.scan


class Light(j.Normal):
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
                    128,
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
                    128,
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


class End(j.Tail):
    withzero = clone(Light.issue, _scan=j.guard)


bound_window = clone(
    j.window,
    WindowLaunch=j.setup(clone(j.choose_window, BaseWin=Light, TailWindow=End)),
)


def build(small=False, both=False, bind_sw=False, trim=False, extra=None, wrapper=None):
    args = {}
    if trim:
        args["_dispatcher"] = clone(_dispatcher, Segment=shard.Shard)
    if both:
        args["decoded"] = paired
    if small:
        args["bound"] = clone(prod.bound, linked=linked)
    if extra is not None:
        args["prepare"] = extra
    if wrapper is not None:
        args["Local"] = wrapper
    if bind_sw:
        args["j"] = SimpleNamespace(window=bound_window)

        class Bound(prod.sw.Prepared):
            straight = Light.issue
            checked = End.withzero

        args["create"] = clone(prod.create, Prepared=Bound)
    return clone(prod.dispatch, **args)()


cast = build(True, True)
window = build(bind_sw=True)
dual = build(True, True, True)
active = build(True, True, True, True, shard.frame)
simple = build(True, True, True, True, prod.sw.ready, prod.w.Local)
