"""P12 experiments. Apply a full 640-way BF16 probability matrix
to the same checked layouts as P11. No change to masked execution or
any stream, repair kernel, reduction tree or page mapping.
"""

from .pd_kwarm31 import plan, make, paired, clone, host
from functools import lru_cache

reader = clone(plan, make=lambda pair, implementation: implementation)(1, 1)


def replace(op, q, provider):
    n = op.n
    if op.masked:
        return op
    if not (
        op.ix.shape == (n, 1, 640)
        and op.ix.is_contiguous()
        and op.l.shape == (n,)
        and op.l.is_contiguous()
        and op.params.hint == op.l.data_ptr()
        and not op.params.lens
        and op.params.ix == op.ix.data_ptr()
        and op.params.k == 640
        and op.params.n == n
        and op.params.ir == 640
        and op.params.ih == 640
        and len(op.launch) == 2
    ):
        raise ValueError("expected a validated 640-wide reader")
    args = op.launch[0][2]
    if args[1:8] != (min(n, 28), 1, 1, 512, 1, 1, 131072):
        raise ValueError("expected the 28-CTA steady plan")
    rt, mod, fn = provider(q.device.index)
    op.launch[0] = (rt, rt.mcModuleLaunchKernel, (fn,) + args[1:])
    return op


def produce(provider):
    def read(b, q, s, v, spec, nc, stream, mask):
        return replace(reader(b, q, s, v, spec, nc, stream, mask), q, provider)

    return make(paired, read)


# Isolated experiments pin the exact machine code from the paired graph
# checks. Only choices passing every layer and repeated checks may run.
