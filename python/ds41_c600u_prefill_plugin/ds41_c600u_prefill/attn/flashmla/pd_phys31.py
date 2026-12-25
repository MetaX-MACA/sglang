"""Sparse physical KV gathers for CP8. Keep all selected logits, order and
multiplicity. The owner map is private to one batch, ratio, device and stream.
"""

from .pd_nimble31 import (
    Tight,
    Reused,
    Sized,
    Run,
    direct,
    clone,
    code,
    row,
    Regular,
    Device,
    Checked,
    Staged,
    Bundle,
    use_vector,
    Segment,
    Piece,
    BoundReader,
    Aligned,
    Fused,
    Union,
    Rapid,
    choose,
    prepared,
    build,
    make,
    torch,
)
from .pd_live31 import triton, tl, _visit, _route, _compact, CAP
from .pd_wave31 import pair
from .pd_union31 import route


@triton.jit
def _by_slot(owner, remap, ids, count, N, B: tl.constexpr):
    j = tl.program_id(0) * B + tl.arange(0, B)
    p = tl.load(owner + j, j < N, other=-1)
    use = p >= 0
    a = use.to(tl.int32)
    total = tl.sum(a, 0)
    if total > 0:
        off = tl.atomic_add(count, total, sem="relaxed")
        out = off + tl.cumsum(a, 0) - 1
        tl.store(ids + out, j, use)
        tl.store(remap + j, out, use)


def collected(self, sw, ex, raw, table):
    if self.pick != "compact" or not self.recipe:
        return self.ordinary(sw, ex, raw, table)
    n = self.n
    c = self.cache
    self.maps.clear()
    slots = len(ex) * self.ps
    tally = self.flags[-1:]
    if self.recipe > 1:
        self.owner.fill_(-1)
    tally.zero_()
    _visit[(n,)](
        table,
        raw,
        c.query_pos,
        c.c0_combined_indices,
        c.c0_combined_lens,
        c.query_start_loc,
        c.seq_lens,
        self.slots,
        self.owner,
        self.flags,
        0,
        c.num_reqs,
        self.nw,
        len(ex),
        table.stride(0),
        table.shape[1],
        self.r,
        self.ps,
        c.num_reqs.bit_length(),
        True,
        num_warps=2,
    )
    if self.recipe == 1:
        _compact[(n,)](
            self.slots, self.owner, self.remap, self.ids, tally, 0, n, 512, num_warps=4
        )
    else:
        block = self.recipe
        _by_slot[((slots + block - 1) // block,)](
            self.owner, self.remap, self.ids, tally, slots, block, num_warps=4
        )
    host = self.flags.cpu().numpy()
    verdict = int(host[:n].max())
    nc = int(host[-1])
    if verdict > 1 or not 0 <= nc <= min(slots, n * 512):
        raise ValueError(
            "invalid request-local key, physical page, window slot or count"
        )
    if verdict or nc + self.nw > CAP:
        # Keep the checked masked, bounded or split route for opaque holes.
        return self.ordinary(sw, ex, raw, table)
    _route[(n,)](
        self.slots,
        self.remap,
        c.c0_combined_indices,
        c.c0_combined_lens,
        self.combined,
        0,
        nc,
        True,
        num_warps=2,
    )
    room = min(CAP, min(slots, n * 512) + self.nw)
    if self.v is None:
        self.v = torch.empty(
            ((room + 511) // 512 * 512, 1, 512), device=self.dev, dtype=torch.bfloat16
        )
    v = self.v[: nc + self.nw]
    pair(sw, ex, self.ps, self.wi, self.ids[:nc], v)
    self.special += 1
    self.entries.append((0, n, nc, 0, v))
    return True


def factory(variant, kind="all", recipe_id=512, mode=1, light=False, packed=True):
    def policy(c, args, starts):
        q, k, r, fb, p, m, s = args
        n = len(q)
        seq = [v for j, v in enumerate(c.seq_lens_cpu) if starts[j] < starts[j + 1]]
        nc = sum(v // r for v in seq)
        base = route(c, args, starts)
        if variant == "default":
            return base
        if min(seq) > 1024 and nc >= 32768:
            if variant == "single":
                return "direct"
            if variant == "force":
                return "compact"
            if variant == "ratio" and r == 2:
                return "compact"
            if variant == "none" and r == 1:
                return "compact"
        return base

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
        recipe = recipe_id
        ordinary = clone(Staged.prepare, Prepared=Reg)
        prepare = collected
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
            kw["policy"] = policy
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


same = factory("default")
compact = factory("force", recipe_id=0)
order = factory("force", recipe_id=1)
ordered = factory("force")
block = factory("force", recipe_id=1024)
allread = factory("single")
r2 = factory("ratio")
r1 = factory("none")
