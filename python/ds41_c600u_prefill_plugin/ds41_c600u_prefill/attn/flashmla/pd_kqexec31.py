"""P11 work lists. Select from a valid signature, use the list only
inside one short ratio-2 masked bank, without changing repair or tail work.
"""

from functools import lru_cache
from .pd_kpacket31 import bands, burst, make, paired, guard, host
from .pd_kqueue31 import assembly
from .pd_kqhost31 import pack
from .pd_lane31 import validate, mla31
import torch

HASH = {
    6: (
        "50795ccd109ebd623d5e67f94f9b1f2b9512a8096e8edb92ece975a54dbbe8ab",
        "f8b778a406467d35d0db48d4c8b53385b06a70ec0a6eca02265cda621399296e",
    ),
    9: (
        "4968ce9413d187356bcddda1943828eeb614b4857f863f965fec1fa49e7d3479",
        "f955f268ba760407ae1c3c395863ed9a98e077f2148c8e72a588ca35f733099e",
    ),
}


@lru_cache(None)
def kernel(dev, levels):
    assert mla31.Params.lens.offset == 80 and mla31.Params.hint.offset == 64
    return validate(assembly(dict(levels=levels)), *HASH[levels], dev)


def policy(levels, bias, mode, threshold, cut=48, packet=True):
    def read(b, q, s, v, plan, nc, stream, mask):
        n = len(q)
        if packet and n < cut:
            return burst(b, q, s, v, plan, nc, stream, mask)
        op = bands(b, q, s, v, plan, nc, stream, mask)
        if not (
            cut <= n <= 160
            and b.r == 2
            and mask
            and plan is not None
            and getattr(b, "short_arena", False)
            and not getattr(b, "retry", False)
            and getattr(plan, "kind", None) in ("row6", "mid", "slim")
            and plan is b.prepared
            and type(plan.signature) is bytes
            and len(plan.signature) == n * 4
            and op.masked
            and op.plan is plan
            and len(op.launch) == 1
            and len(plan.slabs) == 1
            and op.l.data_ptr() == op.params.hint
            and op.l.data_ptr() == op.params.lens
            and op.ix.shape == (n, 1, 640)
            and op.ix.is_contiguous()
            and op.l.is_contiguous()
            and op.l.shape == (n,)
        ):
            return op
        data, w0, w1, total = pack(plan.signature, bias, levels, mode)
        if w0 - w1 <= threshold * w0 or total < plan.useful:
            return op
        rt, mod, fn = kernel(q.device.index, levels)
        chain = torch.frombuffer(data, dtype=torch.int32).to(
            q.device, non_blocking=True
        )
        assert chain.numel() == n and chain.data_ptr() % 16 == 0
        rec = op.launch[0][2]
        assert rec[1] == 28 and op.n == n
        op.chain = chain
        op.params.lens = chain.data_ptr()
        op.launch = [(rt, rt.mcModuleLaunchKernel, (fn,) + rec[1:])]
        plan.kind = "chain" + str(levels)
        plan.padded = total
        op.chain_stats = (w0, w1)
        return op

    return make(paired, read)


six = policy(6, 96, 1, 0)
nine = policy(9, 96, 1, 0)
smooth = policy(6, 160, 2, 0)
