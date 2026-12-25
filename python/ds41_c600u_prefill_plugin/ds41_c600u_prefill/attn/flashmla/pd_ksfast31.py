"""P10 SWA and physical-tail candidates. Install only for a checked
single piece formed by kmap.build. Every full window has an affine
128-token address range inside its own packed window, regardless of
the boundaries or original physical KV pages. Keep the guard launch.
"""

from .pd_kzero31 import Quick, WindowLaunch as base, clone, compact, _dispatcher, guard
from .pd_lane31 import validate
from .pd_ksload31 import assembly
from functools import lru_cache


@lru_cache(None)
def load(device):
    code = assembly(dict(grid=28, cut=64, early=0, addr=True))
    return validate(
        code,
        "9fc7f2e562d666702feb9423c47e632bd3851f5b59be36f6d96fc8e583da390b",
        "fdb3ef97e71b75347911cb2c5f546a897ead3ccb9b1d6b55e04f704c1fa5de65",
        device,
    )


def window(part, q, s, stream):
    op = base(part, q, s, stream)
    if not op.masked:
        w = part.window
        n = op.n
        if not (
            w.useful == 128 * n
            and w.padded == 128 * n
            and len(w.slabs) == 1
            and w.slabs[0][3] == 128
            and op.wi is part.wi
            and op.v is part.v
            and op.plan is w
            and op.ix.data_ptr() == w.ix.data_ptr()
            and op.ix.is_contiguous()
            and op.ix.shape == (n, 1, 128)
            and len(op.launch) == 2
        ):
            raise ValueError("expected a contiguous full SWA plan")
        rt, mod, fn = load(q.device.index)
        old = op.launch[0][2]
        if old[1] != min(n, 28):
            raise ValueError("expected a 28-CTA schedule")
        op.launch[0] = (rt, rt.mcModuleLaunchKernel, (fn,) + old[1:])
    return op


fast = clone(_dispatcher, Quick=Quick, compact=clone(compact, WindowLaunch=window))()
