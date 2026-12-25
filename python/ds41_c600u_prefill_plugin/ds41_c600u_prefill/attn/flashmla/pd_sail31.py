"""Dispatch metadata validation using local work, independent of the batch label.
For short chunks, complete the existing, checked pass before attention. For
large chunks retain the overlap and exact post-check of pd_leadchecked31.
"""

from .pd_leadchecked31 import (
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
)
from .pd_nimble31 import Tight


class QuickLaunch(Launch):
    issue = Tight.issue


def factory(strategy="tight", aliases=True, mode=1, limit=128, light=False):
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
        __call__ = clone(Rapid.__call__, BoundReader=Reader)

    prod = (
        clone(choose, prepared=clone(prepared, build=build))(Fast)
        if packed
        else choose(Fast)
    )
    return clone(make, direct=inline)(prod)


sync = factory()
quick = factory(light=True)
late = factory(limit=0, light=True)
wide = factory(limit=256, light=True)
