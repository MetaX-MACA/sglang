"""Frozen Prefill-only policy for full and partly filled first chunks.

No timing or autotuning in the row selection. The plan and its contiguous
request layout remain bound to the original workspace and stream.
"""

from functools import lru_cache
from types import FunctionType
from .pd_packets31 import Packets
from .pd_fast31 import chunk, Guarded


class First(Packets):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        if self.mode == "native":
            return
        n = len(self.args[0])
        bs = self.cache.num_reqs
        # For r=2 the larger short packets cost two copies of Q. Keep
        # each contiguous and group only the full suffix. For small r=1
        # batches two short launches are cheaper than moving rows.
        self.strategy = (
            "many" if self.ratio == 2 or (self.ratio == 1 and bs <= 2) else "join"
        )
        if self.mode == "window":
            if n < 512 or (n < 2048 and n < 128 * bs):
                self.mla = Guarded.handle.__get__(self)


@lru_cache(None)
def first(key, tracker=None, cls=None):
    base = chunk(key, tracker, cls=cls)
    fn = base.__call__

    class Instance(base):
        __call__ = FunctionType(
            fn.__code__,
            dict(fn.__globals__, CheckedPrefill=First),
            fn.__name__,
            fn.__defaults__,
            fn.__closure__,
        )

    return Instance
