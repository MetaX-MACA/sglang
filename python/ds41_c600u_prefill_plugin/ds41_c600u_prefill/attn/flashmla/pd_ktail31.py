"""DeepSeek V4.1-Flash P10 candidate sparse Prefill. Per-forward state belongs to
one backend, batch, CP rank and stream. No prefix state crosses forwards.
Only a single checked contiguous segment may skip the generic traversal.
The ordinary sparse planner handles long, split and irregular segments.
"""

from typing import TYPE_CHECKING, Any

# Kernel factories bind these globals when cloning the template functions.
if TYPE_CHECKING:
    Bank: Any = ...
    Reused: Any = ...

import math
from .pd_leadchecked31 import (
    Sized,
    clone,
    Staged,
    access,
    Operation,
    Legacy,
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
    code,
    row,
    ahead,
    Queue,
)
from .pd_nimble31 import current, F32, U8, torch, FP, BF
from .pd_drive31 import Pools
from .pd_union31 import window_pool
from .pd_live31 import eligible as eligible_standard
from .pd_kmap31 import build, linked, budget
from .pd_shortplan31 import RowsPlan, Quick as BaseQuick, Win as BaseWin


def output_buffer(q, n, physical):
    # Same stream as the following checked kernel. The real part is
    # entirely overwritten. Do not zero the entire large output.
    if not 0 < n < physical <= 2048 or physical - n > 8:
        raise ValueError("CP8 output tail")
    shape = (physical, 64, 512)
    if n <= 32:
        return q.new_zeros(shape)
    y = q.new_empty(shape)
    y[n:].zero_()
    return y


class TailQuick(BaseQuick):
    def issue(self, sw, q, s, prebind):
        self.first = output_buffer(q, self.n, self.physical)
        return super().issue(sw, q, s, prebind)


class TailWindow(BaseWin):
    def issue(self, sw, q, s, prebind):
        self.first = output_buffer(q, self.n, self.physical)
        return super().issue(sw, q, s, prebind)


def Quick(b, q, s, v, plan, nc, stream, mask):
    n = q.shape[0]
    physical = getattr(b, "physical", n)
    cls = TailQuick if n < physical <= n + 8 else BaseQuick
    op = cls(b, q, s, v, plan, nc, stream, mask)
    op.physical = physical
    return op


def WindowLaunch(part, q, s, stream):
    n = q.shape[0]
    physical = getattr(part, "physical", n)
    cls = TailWindow if n < physical <= n + 8 else BaseWin
    op = cls(part, q, s, stream)
    op.physical = physical
    return op


def held(b, args):
    return getattr(b, "_active", None) is args or eligible_standard(b, args)


def small_check(self, args):
    if getattr(self.b, "_active", None) is not args:
        return super(Local, self).check(args)
    if self.verified is not None:
        first, candidate = self.verified
        self.verified = None
        if first is args:
            return candidate
    q, k, r, fb, p, m, s = args
    c = self.cache
    dev = self.dev
    if (
        r != self.r
        or p is not self.args[4]
        or c is not self.b.forward_metadata.sparse_prefill_cache
        or c.swa_token_ids is not self.wi
        or self.n != q.shape[0]
        or q.device != dev
        or p.get_swa_key_layout() != self.v4
        or p.get_extra_key_layout(k) != self.v4
        or p.get_extra_key_page_size(k) != self.ps
        or self.stream != current(dev.index)
    ):
        return
    sw = p.get_swa_key_buffer_radix(k)
    ex = p.get_extra_key_buffer(k)
    raw = m.sparse_raw_indices(r)
    table = getattr(m, "page_table", None)
    if not (
        raw is not None
        and raw.ndim == 2
        and raw.shape[0] >= self.n
        and raw.shape[1] == 512
        and raw.is_contiguous()
        and raw.device == dev
        and raw.dtype == torch.int32
        and table is not None
        and table.ndim == 2
        and table.shape[0] >= self.n
        and table.stride(1) == 1
        and table.stride(0) >= table.shape[1]
        and table.shape[1] * self.ps >= max(c.seq_lens_cpu) // r
        and table.dtype == torch.int32
        and table.device == dev
    ):
        return
    for t, ps in ((sw, 256), (ex, self.ps)):
        if (
            t.ndim != 2
            or t.dtype != U8
            or not t.shape[0]
            or t.shape[1] < 584 * ps
            or t.device != dev
            or t.stride(1) != 1
            or t.stride(0) < t.shape[1]
            or (t.shape[1] | t.stride(0) | t.data_ptr()) % 2
        ):
            return
    if hasattr(self, "spec") and self.spec != (sw.shape[0], ex.shape[0]):
        return
    result = sw, ex, raw, table
    if self.begin is args:
        self.verified = (args, result)
    return result


class Local(Sized):
    __init__ = clone(Sized.__init__, eligible=held)
    check = small_check


def pad(y, physical):
    n = y.shape[0]
    if n == physical:
        return y
    if not 0 < n < physical:
        raise ValueError("invalid CP tail")
    return torch.cat((y, y.new_zeros((physical - n, 64, 512))))


def direct(x, k, fb, pool, m, sw, ex, q, s, prebind):
    n = x.real
    if x.n != n:
        if not x.small or q.shape[0] != x.n:
            return
        q = q[:n]
    dev = x.dev
    if (
        not 0 < n <= 2048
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
    return y if n == x.n else pad(y, x.n)


def enter(producer):
    general = clone(producer, Packed=Pools)

    def dispatch(b, mode, q, layer, ratio, fb, pool, meta, sink, sw, ex, rank):
        x = getattr(b, "_hey_prefill_group", None)
        if (
            x is not None
            and layer
            and (
                getattr(x, "b", None) is not b
                or getattr(x, "owner", None) is not fb
                or x.rank != rank
            )
        ):
            b._hey_prefill_group = None
            raise ValueError("changed batch, backend or CP rank within a live forward")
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
        if (
            x is not None
            and 0 < layer <= 20
            and getattr(x, "small", False)
            and mode in ("dynamic", "group")
            and ratio == (0 if layer < 2 else (2 if layer < 20 else 1))
            and x.cache is b.forward_metadata.sparse_prefill_cache
            and x.b is b
            and x.reuse_groups == (mode == "group")
            and x.packed.pool is pool
            and x.expected == layer
            and pool.request_window is None
            and b.forward_metadata.late_layer_tail is None
            and not getattr(b, "is_dspark_draft", False)
        ):
            try:
                x.packed.update(layer, sw, ex)
                y = x(q, layer, ratio, fb, x.packed, meta, sink)
                x.expected = layer + 1
                if layer == 20:
                    b._hey_prefill_group = None
                return y
            except BaseException:
                b._hey_prefill_group = None
                raise
        y = general(b, mode, q, layer, ratio, fb, pool, meta, sink, sw, ex, rank)
        if not layer and b._hey_prefill_group is not None:
            b._hey_prefill_group.owner = fb
            b._hey_prefill_group.rank = rank
        return y

    return dispatch


def compact(self, q, k, r, fb, p, m, s):
    whole = q
    if not self.small:
        return self.general(whole, k, r, fb, p, m, s)
    if self.pool is None:
        self.pool = p
    if (
        self.cache is not self.b.forward_metadata.sparse_prefill_cache
        or p is not self.pool
        or q.shape != (self.n, 1, 64, 512)
        or q.dtype != BF
        or q.device != self.dev
        or not q.is_contiguous()
        or q.data_ptr() % 16
        or torch.cuda.is_current_stream_capturing()
        or torch.cuda.current_device() != self.dev.index
        or current(self.dev.index) != self.stream
        or s is None
        or s.shape != (64,)
        or s.dtype != F32
        or s.device != self.dev
        or not s.is_contiguous()
        or s.data_ptr() % 16
        or r not in (0, 1, 2)
        or self.b.head_dim_v != 512
        or not math.isclose(self.b.softmax_scale, 512**-0.5, rel_tol=1e-7)
    ):
        self.invalidate()
        raise ValueError("changed P layout, owner or device stream")
    if self.real != self.n:
        q = q[: self.real]
    f = self.pieces[0]
    if not r:
        sw = window_pool(p, k, q.device)
        if (
            f.wi is not self.cache.swa_token_ids
            or sw.shape[0] != f.sw_rows
            or (sw.stride(0) | sw.data_ptr()) % 16
            or sw.shape[1] % 2
            or f.window is None
        ):
            return self.general(whole, k, r, fb, p, m, s)
        if k == 0:
            f.physical = self.n
            self.sw_launch = WindowLaunch(f, q, s, self.stream)
        if getattr(self, "sw_launch", None) is None:
            return self.general(whole, k, r, fb, p, m, s)
        op = self.sw_launch
        if op.wi is not f.wi or op.v is not f.v or op.plan is not f.window:
            raise ValueError("expired SWA parameters")
        y = op.issue(sw, q, s, True)
        if k == 1:
            self.sw_launch = None
        self.last = f.last = "window_masked" if op.masked else "window128"
        return y if self.n == self.real else pad(y, self.n)
    if m is None:
        raise ValueError("missing page metadata")
    self.sw_launch = None
    f.release(r)
    z = q, k, r, fb, p, m, s
    f.bk._active = z
    plan = f.plans.get(r)
    try:
        if plan is None:
            plan = f.plans[r] = Bank(
                f.bk, z, f.starts, self.core, self.choice, self.align, self.policy
            )
            plan.physical = self.n
        old = plan.hits
        y = plan(z, self.reuse_groups)
    finally:
        f.bk._active = None
    hit = plan.hits - old
    f.hits += hit
    f.gathers += 1 - hit
    self.hits += hit
    self.gathers += 1 - hit
    self.last = f.last = plan.last
    return y if self.n == self.real else pad(y, self.n)


def _dispatcher():
    inline = clone(direct, Reused=Quick)

    def panel(dev):
        return code(dev, "all")

    class Reg(RowsPlan):
        control = "tight"
        __call__ = clone(Operation.__call__, image=row, panels=panel)

    class Check(Checked):
        __call__ = clone(Device.__call__, image=row, panels=panel)

    class Cache(Local):
        version = 1
        recipe = 512
        ordinary = clone(Staged.prepare, Prepared=Reg)
        aliases = True
        overlap = clone(ahead, Prepared=Reg)
        limit = 256
        tile = 8
        warps = 2
        ceiling = 65536
        work = clone(linked, Prepared=Reg)
        prepare = budget
        regular = clone(Bundle.refresh, Prepared=Reg, aligned=use_vector)
        __call__ = clone(Queue.__call__, Schedule=Check, Reused=Quick)

    class Part(Segment):
        apply = clone(Piece.run, Bank=Cache, Schedule=Check, gather_swizzled=use_vector)

    class Reader(Legacy):
        __init__ = clone(Legacy.__init__, image=row, panels=panel)

    class Fast(Aligned):
        create = clone(Fused.__init__, Segment=Part)
        create.__kwdefaults__ = dict(Fused.__init__.__kwdefaults__)

        def __init__(self, b, **kw):
            kw["policy"] = access
            self.create(b, **kw)
            self.small = (
                self.fused and 0 < self.real <= self.n <= 2048 and len(self.pieces) == 1
            )
            if self.fused and hasattr(self.cache, "_p_offsets"):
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
        general = clone(Rapid.__call__, BoundReader=Reader)
        __call__ = clone(compact, Bank=Cache)

    prod = clone(choose, prepared=clone(prepared, build=build))(Fast)
    return clone(enter, direct=inline)(prod)


fast = _dispatcher()
