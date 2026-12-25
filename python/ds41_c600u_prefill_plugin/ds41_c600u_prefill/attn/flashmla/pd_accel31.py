"""P extension for immutable page layouts and a checked standard V4 gather.

No global monkey-patching. Each generator creates classes that are private
to that factory. All shapes still require the established geometry checks.
"""

from functools import lru_cache
from .pd_gatherv31 import gather, gather_swizzled
from .pd_live31 import Live, CAP
from .pd_livemix31 import Sparse
from .pd_panelplan31 import strategy
from .pd_router31 import configured as base
from .pd_adaptive31 import panels, clone
from .pd_safe31 import _factory


def aligned(cache, ids, ps, out, standard=False):
    if (
        standard
        and len(ids) >= 32768
        and ps in (128, 256)
        and ((cache.stride(0) | cache.data_ptr() | out.data_ptr()) & 15) == 0
    ):
        return gather(cache, ids, ps, out, (1, 8, 1, 0))
    return gather_swizzled(cache, ids, ps, out, standard=standard)


class Active(Sparse):
    gather = clone(Live.refresh, gather_swizzled=aligned)

    def refresh(self, ex, raw, table, a, b):
        if not self.unique and (b - a) * 512 + self.nw > CAP:
            mid = (a + b) // 2
            self.refresh(ex, raw, table, a, mid)
            self.refresh(ex, raw, table, mid, b)
        else:
            self.gather(ex, raw, table, a, b)


def fast(provider, policy, key="natural", tracker=None, cls=None):
    original = strategy(provider, policy, key, tracker, cls)
    guard = original.__base__
    fn = guard.__call__
    if "gather_swizzled" not in fn.__code__.co_names:
        raise RuntimeError("unrecognized producer implementation")

    class Producer(guard):
        __call__ = clone(fn, gather_swizzled=aligned)

    reuse = clone(_factory, first=lambda *args: Producer)
    return reuse(key, tracker, cls)


configured = lru_cache(None)(
    clone(base.__wrapped__, Sparse=Active, strategy=fast, policy=panels)
)
