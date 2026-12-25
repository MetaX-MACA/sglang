"""A CP8 single-part route for short chunks, sharing the window binding
and avoiding duplicate per-part traversal. All per-launch data still come
from the current forward. The checked dynamic/generic implementation handles
other geometry, the rare irregular-index path and independently padded rows.
"""

from typing import TYPE_CHECKING, Any

# Kernel factories bind these globals when cloning the template functions.
if TYPE_CHECKING:
    Bank: Any = ...

import ctypes as ct
import math
from .pd_sail31 import (
    direct,
    Sized,
    Run,
    clone,
    arrange,
    Staged,
    access,
    Plan,
    Launch,
    Operation,
    Legacy,
    Reused,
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
    make,
    code,
    row,
    CAP,
    ahead,
    Queue,
    build,
    QuickLaunch,
)
from .pd_nimble31 import current, torch, BF, FP, F32, mla31, _scan, _v4, gather, repair
from .pd_scan31 import Rows, Short
from .pd_union31 import window_pool


class WindowLaunch:
    def __init__(self, part, q, s, stream):
        n = self.n = q.shape[0]
        self.stream = stream
        plan = part.window
        self.plan = plan
        self.dst = self.v = v = part.v
        self.wi = part.wi
        self.nw = v.shape[0]
        self.shape = (n, 64, 512)
        self.ext = (n + 15) // 16
        self.scan = self.decode = self.decode_layout = None
        ((a, b, r, w, ix, l, words, src),) = plan.slabs
        if (
            a
            or b != n
            or r != n
            or src is not None
            or words is not None
            or w not in (-128, 128)
        ):
            raise ValueError("invalid SWA plan")
        self.ix, self.l = ix, l
        z = q[:, 0], v, ix, s, l
        self.masked = w != 128
        if self.masked:
            op = Rows(z, 4, row(q.device.index, 4))
            launches = [(min(n, 28), op.code)]
            self.counter = plan.counter
        else:
            op = Short(*z)
            launches = zip(op.grids, op.launches)
        self.first, self.mx, self.lse = op.out
        scale = 512**-0.5
        pp = self.params = mla31.Params(
            n,
            self.nw,
            64,
            1,
            512,
            512,
            128,
            scale,
            scale * math.log2(math.e),
            0,
            None,
            v.data_ptr(),
            ix.data_ptr(),
            l.data_ptr(),
            None,
            l.data_ptr() if self.masked else None,
            *q[:, 0].stride()[:2],
            *v.stride()[:2],
            128,
            128,
            *self.first.stride()[:2],
            None,
            self.mx.data_ptr(),
            self.lse.data_ptr(),
            stream,
        )
        self.sized = ct.c_size_t(ct.sizeof(pp))
        self.extra = (mla31.PTR * 5)(
            1, ct.addressof(pp), 2, ct.addressof(self.sized), None
        )
        self.launch = [
            (
                rt,
                rt.mcModuleLaunchKernel,
                (fn, grid, 1, 1, 512, 1, 1, 131072, stream, None, self.extra),
            )
            for grid, (rt, _, fn) in launches
        ]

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


def compact(self, q, k, r, fb, p, m, s):
    if not self.small:
        return self.general(q, k, r, fb, p, m, s)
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
            return self.general(q, k, r, fb, p, m, s)
        if k == 0:
            self.sw_launch = WindowLaunch(f, q, s, self.stream)
        if getattr(self, "sw_launch", None) is None:
            return self.general(q, k, r, fb, p, m, s)
        op = self.sw_launch
        if op.wi is not f.wi or op.v is not f.v or op.plan is not f.window:
            raise ValueError("expired SWA parameters")
        y = op.issue(sw, q, s, True)
        if k == 1:
            self.sw_launch = None
        self.last = f.last = "window_masked" if op.masked else "window128"
        return y
    if m is None:
        raise ValueError("missing page metadata")
    self.sw_launch = None
    f.release(r)
    z = q, k, r, fb, p, m, s
    plan = f.plans.get(r)
    if plan is None:
        plan = f.plans[r] = Bank(
            f.bk, z, f.starts, self.core, self.choice, self.align, self.policy
        )
    old = plan.hits
    y = plan(z, self.reuse_groups)
    hit = plan.hits - old
    f.hits += hit
    f.gathers += 1 - hit
    self.hits += hit
    self.gathers += 1 - hit
    self.last = f.last = plan.last
    return y


def factory(strategy="tight", aliases=True, mode=1, limit=128, light=False, fast=256):
    cls = QuickLaunch if light else Launch
    base = Sized
    kind = "all"
    packed = True
    policy = access
    enable = aliases
    recipe_id = 512
    inline = clone(direct, Reused=cls)

    def panel(dev):
        return code(dev, kind)

    class Reg(Plan):
        control = strategy
        __call__ = clone(Operation.__call__, image=row, panels=panel)

    class Check(Checked):
        __call__ = clone(Device.__call__, image=row, panels=panel)

    class Cache(base):
        version = mode
        recipe = recipe_id
        ordinary = clone(Staged.prepare, Prepared=Reg)
        aliases = enable
        overlap = clone(ahead, Prepared=Reg)

        def prepare(self, sw, ex, raw, table):
            if self.n <= limit and self.pick == "whole":
                self.pending = None
                return self.ordinary(sw, ex, raw, table)
            return self.overlap(sw, ex, raw, table)

        regular = clone(Bundle.refresh, Prepared=Reg, aligned=use_vector)
        __call__ = clone(Queue.__call__, Schedule=Check, Reused=cls)

    class Part(Segment):
        apply = clone(Piece.run, Bank=Cache, Schedule=Check, gather_swizzled=use_vector)

    class Reader(Legacy):
        __init__ = clone(Legacy.__init__, image=row, panels=panel)

    class Fast(Aligned):
        create = clone(Fused.__init__, Segment=Part)
        create.__kwdefaults__ = dict(Fused.__init__.__kwdefaults__)

        def __init__(self, b, **kw):
            kw["policy"] = policy
            self.create(b, **kw)
            self.small = (
                self.fused
                and 0 < self.n <= fast
                and self.n == self.real
                and len(self.pieces) == 1
            )
            if packed and self.fused and hasattr(self.cache, "_p_offsets"):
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

    prod = (
        clone(choose, prepared=clone(prepared, build=build))(Fast)
        if packed
        else choose(Fast)
    )
    return clone(make, direct=inline)(prod)


short = factory()
split = factory(limit=96)
async_check = factory(limit=0)
