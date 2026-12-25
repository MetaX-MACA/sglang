"""P11 test for 640-pitch masks. Choose only from actual row lengths.
Lengths always come from the validated packer. The direct 640 kernel for
full rows and the original P10 kernels continue to handle other segments.
"""

from .pd_khead31 import make, paired, wider, guard
from .pd_kplain31 import assembly
from .pd_lane31 import validate
from functools import lru_cache
import numpy as np


@lru_cache(None)
def kernel(device):
    return validate(
        assembly(dict(grid=28, depth=12, slot=4)),
        "203121380f0604e9c3b9dd701d537c188f9bf36dd7eab3928f6cfbcb0e2182e9",
        "88cead93b5424d2e5ac1af3cc1f94de43f4adb8d978e5e840273593694a36a9e",
        device,
    )


def reader(broad=False):
    def read(b, q, s, v, plan, nc, stream, mask):
        op = wider(b, q, s, v, plan, nc, stream, mask)
        if not op.masked or not mask or len(op.launch) != 1 or len(plan.slabs) != 1:
            return op
        n = op.n
        if n < 64 or (
            not broad
            and (plan.useful > 576 * n or (n <= 160 and plan.useful < 288 * n))
        ):
            return op
        if (
            op.ix.shape != (n, 1, 640)
            or not op.ix.is_contiguous()
            or op.l.shape != (n,)
            or op.plan is not plan
        ):
            return op
        if getattr(plan, "kind", "") != "three":
            arr = np.frombuffer(plan.signature, dtype=np.int32)
            if not (
                arr.size == n
                and arr.min() >= 1
                and arr.max() <= 640
                and int(arr.sum()) == plan.useful
            ):
                raise ValueError("invalid 640-pitch lengths")
            work = int(
                256 * n
                + 192 * (np.count_nonzero(arr > 256) + np.count_nonzero(arr > 448))
            )
            if not broad and work > plan.padded * 1.13:
                return op
            plan.kind = "three"
            plan.padded = work
        rt, mod, fn = kernel(q.device.index)
        old = op.launch[0][2]
        assert old[1] == min(28, n)
        op.launch = [(rt, rt.mcModuleLaunchKernel, (fn,) + old[1:])]
        return op

    return read


def policy(broad=False):
    return make(paired, reader(broad))


fast = policy()
allwide = policy(True)
