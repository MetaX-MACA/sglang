"""P11 live forward with a separate terminal instruction stream on the
last row assigned to each CTA. General and work-list variants both read the
current row's own count and use the same numerical repair and tail kernel.
"""

from .pd_kjoint31 import clone, make, paired, select, host, guard, decode
from .pd_kserve31 import assign as original
from .pd_kdepart31 import assembly
from .pd_lane31 import validate
from functools import lru_cache

DIGEST = {
    0: (
        "b4f5fd1b60f76707b1e45efa0f57c1cf604d018a14928f4a77455d4a42c37a30",
        "68ec600978c8eeada38456aacc8b685facef591eaed80a651a8ba6eabe8216b2",
    ),
    1: (
        "b5328755f50d385ca5084d31a71f53177eddd21f135ad117bf1ee773f4f5ef1c",
        "999ef5fe38790465523b6dbf44e931e476a8835a325d39fa8de824f629283708",
    ),
    2: (
        "6eae58a484d23f46bd2168e7fd8c2b94b2463c43991eba5b4e5def9abc74a52f",
        "acbd42385d572a57e468983d0ff4f994e49f50e0911068acd2fb0b1b4e4cbc89",
    ),
}


@lru_cache(None)
def image(device, mode):
    code = assembly(
        dict(levels=6, chain=mode != 0, cut=4 if mode == 2 else 5, vector=False)
    )
    return validate(code, *DIGEST[mode], device)


def plan(mode, start):
    def pick(device, levels):
        assert levels == 6
        return image(device, mode)

    assign = clone(original, kernel=pick)
    base = clone(select, make=lambda pair, fn: fn, assign=assign)(0.08, True)

    def read(b, q, s, v, spec, nc, stream, mask):
        op = base(b, q, s, v, spec, nc, stream, mask)
        if (
            mask
            and start <= op.n <= 160
            and getattr(spec, "kind", None) in ("mid", "slim", "row6")
            and getattr(b, "short_arena", False)
            and spec is b.prepared
            and len(spec.slabs) == 1
            and op.masked
            and op.plan is spec
            and len(op.launch) == 1
            and op.ix.shape == (op.n, 1, 640)
            and op.l.shape == (op.n,)
            and op.params.lens == op.params.hint == op.l.data_ptr()
            and op.l.is_contiguous()
            and op.ix.is_contiguous()
        ):
            rt, mod, fn = image(q.device.index, 0)
            args = op.launch[0][2]
            assert args[1] == min(op.n, 28)
            op.launch = [(rt, rt.mcModuleLaunchKernel, (fn,) + args[1:])]
            spec.kind = "drain6"
        return op

    return make(paired, read)


fast = plan(1, 65)
broad = plan(1, 1)
chain = plan(2, 161)
