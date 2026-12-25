"""Reuse launch geometry only within an immutable group of CP8 P layers.
No Q, output, sink or workspace pointers can be shared across P batches.
"""

from functools import partial, lru_cache
from .pd_scan31 import Panel, Rows, panels, image, repair, layout
from .pd_amort31 import Compact, torch
from .pd_ventry31 import dispatch, selected
from .pd_ragplan31 import clone
from .pd_gatherv31 import gather, gather_swizzled


class BoundReader:
    def __init__(self, b, mask, v, q, s):
        dev = q.device.index
        self.v = v
        self.key = (id(b.maps.get(0)), v.data_ptr(), v.shape[0])
        self.graph = None
        self.clean = mask
        if mask:
            plan = b.maps[0]
            ((a, j, n, w, ix, l, words, src),) = plan.slabs
            if src is not None or a or j != len(q) or n != j:
                raise ValueError("invalid reader")
            self.plan = plan
            if w == 640:
                self.clean = False
        else:
            ix, l = b.combined[:, None], b.lens
        self.ix, self.length = ix, l
        z = q, v, ix, s, l
        if self.clean:
            op = (
                Panel(z, words, panels(dev))
                if words
                else Rows(z, -w // 32, image(dev, -w // 32))
            )
        else:
            layout(*z)
            op = b.cls(*z, "direct3")
        self.op = op
        self.first = True

    def __call__(self, q, s):
        op = self.op
        z = q, self.v, self.ix, s, self.length
        if self.first:
            self.first = False
        else:
            op.out = (torch.empty_like(q), op.out[1], op.out[2])
            if self.clean:
                op.z = z
            else:
                op.inputs = z
        y, m, h = op()
        if self.clean:
            repair(z, y, m, h, self.plan.counter)
            op.z = None
        else:
            op.inputs = None
        op.out = (None, m, h)
        return y


class Rapid(Compact):
    vector = False

    def __call__(self, q, k, r, fb, p, m, s):
        if (
            r == 2
            and self.reuse_groups
            and 2 < k < 20
            and (k - 2) % 6
            and 0 < self.n <= 2048
            and self.real == self.n
            and self.pool is p
            and self.cache is self.b.forward_metadata.sparse_prefill_cache
        ):
            piece = self.pieces[0]
            b = piece.plans.get(2)
            if b is not None and len(b.entries) == 1 and b.saved is not None:
                a, j, nc, mask, v = b.entries[0]
                plan = b.maps.get(0)
                if (
                    a == 0
                    and j == self.n
                    and (not mask or (plan is not None and len(plan.slabs) == 1))
                ):
                    pools = b.check((q, k, r, fb, p, m, s))
                    if pools is not None:
                        sw, ex, raw, table = pools
                        src = p.source_layer_of(k)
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
                        if b.saved == (key, k) and src == 2 + 6 * ((k - 2) // 6):
                            if self.vector and not (sw.stride(0) | sw.data_ptr()) % 16:
                                gather(sw, b.wi, 256, v[nc:], (1, 8, 1, 0))
                            else:
                                gather_swizzled(sw, b.wi, 256, v[nc:], standard=True)
                            x = q[:, 0]
                            run = getattr(b, "runner", None)
                            if run is None:
                                b.runner = run = BoundReader(b, mask, v, x, s)
                            if run.key != (id(plan), v.data_ptr(), v.shape[0]):
                                raise ValueError("reader view changed")
                            output = run(x, s)
                            b.saved = (key, k + 1)
                            b.rawref = m, ex, raw, table
                            b.hits += 1
                            piece.hits += 1
                            self.hits += 1
                            b.last = piece.last = self.last = (
                                b.pick + ("_masked" if mask else "_full") + "_reader"
                            )
                            return output
        # An invalidated read has to refresh the data even if the source ID did
        # not change. Discard any previous binding before that can happen.
        for part in self.pieces:
            prev = part.plans.get(2)
            if prev is not None:
                prev.runner = None
        return super().__call__(q, k, r, fb, p, m, s)


class Vector(Rapid):
    vector = True


def make(candidate):
    @lru_cache(None)
    def fixed(device):
        return partial(candidate, core=selected(device)["winner"], choice="panel")

    return clone(dispatch, fixed=fixed)


rapid = make(Rapid)
vector = make(Vector)
