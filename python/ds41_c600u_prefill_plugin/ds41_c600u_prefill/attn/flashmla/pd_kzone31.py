"""P12 measured fill and tail policies. One physical buffer and one
checked per-row plan. A repeated unpredicated block has no work to
remove if every row stays inside the first eight panels.
"""

from .pd_kwarm31 import make, plan, select, paired, clone
from .pd_kpacket31 import bands
from .pd_kjoint31 import wider
from .pd_kfull31 import replace
from .pd_ksplice31 import assembly
from .pd_lane31 import validate
from functools import lru_cache

CONFIG = dict(
    grid=28,
    lead=3,
    pace=2,
    priority=1,
    norm=dict(begin=8, pg=3, perm=32, mix=1, addr=0, move=32),
)


@lru_cache(None)
def machine(dev):
    return validate(
        assembly(CONFIG),
        "9a7847638d140f6c2d3b9fd292711528cf0a04af96c69838d1182e072e6221a9",
        "1934bcb580c3a9219adbb065fb2089138b199dca52d98af56e79ba4419b97ebe",
        dev,
    )


def choose(lo, provider=machine, constructor=make):
    def keep(b, q, s, v, spec, nc, stream, mask):
        n = len(q)
        # The selected packer has already checked each count. Preserve
        # its panel partitions for very low average occupancy.
        if spec.padded <= 256 * n or spec.useful < lo * n:
            return wider(b, q, s, v, spec, nc, stream, mask)
        return bands(b, q, s, v, spec, nc, stream, mask)

    cut = clone(select, bands=keep)
    base = clone(plan, select=cut, make=lambda pair, read: read)(1, 1)
    if provider is None:
        return constructor(paired, base)

    def read(b, q, s, v, spec, nc, stream, mask):
        op = base(b, q, s, v, spec, nc, stream, mask)
        return op if op.masked else replace(op, q, provider)

    return constructor(paired, read)


fill = choose(0, None)
mean = choose(272, None)
tail = choose(352, None)
hot = choose(272)
