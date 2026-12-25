"""C600-U DSV4.1 CP8 checked Prefill. Select work from logical traffic,
available KV pages, physical reuse and the live length distribution. Never
drop or reweight a selected index. Keep per-layer SWA, causal checks, padding
and request order, including mixed prompt and append chunks.
"""

from .pd_probealias31 import build
from .pd_phys31 import (
    Reused,
    Sized,
    Run,
    direct,
    clone,
    code,
    row,
    Device,
    Checked,
    Staged,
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
    CAP,
    collected,
)
from .pd_fan31 import Plan, Launch, Legacy, Operation
from .pd_share31 import pages


def access(c, args, starts):
    q, k, r, fb, p, m, s = args
    n = len(q)
    seq = [v for j, v in enumerate(c.seq_lens_cpu) if starts[j] < starts[j + 1]]
    nc = sum(v // r for v in seq)
    shared = getattr(c, "_p_savings", 0) // r
    if min(seq) > 1024 and shared >= max(32768, n * 48):
        return "compact"
    if nc + len(c.swa_token_ids) <= CAP and nc <= max(65536, 540 * n):
        return "whole"
    if n < 768:
        return "direct"
    if min(seq) <= 8 * n + 512 * r:
        return "compact"
    if r == 2 and n <= 1536 and nc <= n * 768:
        return "compact"
    return "direct"


def arrange(self, sw, ex, raw, table):
    if self.pick != "compact":
        return self.ordinary(sw, ex, raw, table)
    c = self.cache
    projected = getattr(c, "_p_savings", 0) // self.r
    total = sum(
        v // self.r
        for j, v in enumerate(c.seq_lens_cpu)
        if self.starts[j] < self.starts[j + 1]
    )
    slots = len(ex) * self.ps
    self.method = "indexed"
    # Compressed aliasing is profitable when many logical histories occupy
    # the same pages. GPU-side _claim visits and checks every actual page.
    if (
        self.aliases
        and projected >= max(32768, self.n * 48)
        and total - projected <= min(self.n * 384, CAP - self.nw)
        and len(ex) <= 65536
    ):
        self.method = "page"
        return pages(self, sw, ex, raw, table)
    if slots <= max(1 << 20, 1024 * self.n):
        self.method = "slot"
        return collected(self, sw, ex, raw, table)
    return self.ordinary(sw, ex, raw, table)


def factory(strategy="tight", aliases=True, mode=1):
    cls = Launch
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
        prepare = arrange
        regular = clone(Bundle.refresh, Prepared=Reg, aligned=use_vector)
        __call__ = clone(Run.__call__, Schedule=Check, Reused=cls)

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
            if packed and self.fused and hasattr(self.cache, "_p_offsets"):
                if self.starts == self.pieces[0].starts:
                    self.pieces[0].cache._p_offsets = self.cache._p_offsets
                del self.cache._p_offsets
                if self.starts == self.pieces[0].starts and hasattr(
                    self.cache, "_p_savings"
                ):
                    self.pieces[0].cache._p_savings = self.cache._p_savings

        setup = clone(Union.__init__, Piece=Part)
        setup.__kwdefaults__ = dict(Union.__init__.__kwdefaults__)
        __call__ = clone(Rapid.__call__, BoundReader=Reader)

    prod = (
        clone(choose, prepared=clone(prepared, build=build))(Fast)
        if packed
        else choose(Fast)
    )
    return clone(make, direct=inline)(prod)


fast = factory()
slots = factory(aliases=False)
stage = factory(mode=2)
