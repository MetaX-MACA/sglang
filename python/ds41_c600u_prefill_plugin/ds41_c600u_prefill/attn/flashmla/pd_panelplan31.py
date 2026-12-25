"""P-only per-request scheduling. Use bounded, prevalidated length masks."""

from functools import lru_cache
from .pd_counts31 import strategy as make, Counts, clone
from .pd_panelmap31 import Panel, assembly, encode, widths


def table(f):
    rank_pos = f.cache.query_pos[: len(f.args[0])].cpu().tolist()
    r = f.ratio
    counts = [min(128, p + 1) + min(512, (p + 1) // r) for p in rank_pos]
    words = encode(counts)
    bound = widths(words, len(counts))
    if not all(x <= y for x, y in zip(counts, bound)):
        raise ValueError("invalid panel capacity")
    return words, sum(bound)


class Variable(Counts):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        if self.geom is None or not self.ratio:
            return
        self.schedule, self.mmas = table(self)

        def op(z, t, c):
            return Panel(z, self.schedule, c)

        self.mla = clone(Counts.execute, Rows=op).__get__(self)


def strategy(provider, policy, key="natural", tracker=None, cls=None):
    return clone(make, Counts=Variable)(provider, policy, key, tracker, cls)
