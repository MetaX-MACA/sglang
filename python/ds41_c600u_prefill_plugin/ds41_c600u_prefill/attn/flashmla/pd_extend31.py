"""One buffer for all selected keys and the sliding window on a CP8 shard.
Bounded to 2048*512 selected rows and at most 32768 window rows, full rows only.
The model length limit, logical table validation and all partial kernels are unchanged.
"""

from types import SimpleNamespace as Obj
from functools import lru_cache
from .pd_accel31 import Active, clone, aligned
from .pd_live31 import Live, torch, CAP, NW, mla31
from .pd_livemix31 import Sparse
from .pd_kept31 import configured as kept

LIMIT = CAP + NW
assert LIMIT == 1081344 and LIMIT * 1024 - 1 < 2**31


def layout(q, v, i, s, l):
    if len(v) <= CAP:
        return mla31._check_layout(q, v, i, s, l)
    n = len(q)
    if not (
        1 <= n <= 2048
        and len(v) <= LIMIT
        and len(v) <= 512 * n + NW
        and q.is_cuda
        and torch.cuda.current_device() == q.device.index
        and "C600-U" in torch.cuda.get_device_name(q.device)
        and not torch.cuda.is_current_stream_capturing()
    ):
        raise ValueError("invalid extended geometry")
    for tensor, shape, dtype in [
        (q, (n, 64, 512), torch.bfloat16),
        (v, (len(v), 1, 512), torch.bfloat16),
        (i, (n, 1, 640), torch.int32),
        (s, (64,), torch.float32),
        (l, (n,), torch.int32),
    ]:
        if (
            tensor.device != q.device
            or tensor.dtype != dtype
            or tensor.shape != shape
            or not tensor.is_contiguous()
            or tensor.data_ptr() % 16
            or (tensor.storage_offset() + tensor.numel()) * tensor.element_size()
            > tensor.untyped_storage().nbytes()
        ):
            raise ValueError("invalid tensor layout")


def validate(*z):
    layout(*z)
    q, v, i, s, l = z
    if not bool((l == 640).all() & (i >= 0).all() & (i < len(v)).all()):
        raise ValueError("invalid full-width indices")


class Expanded(Active):
    extend = clone(Live.refresh, CAP=LIMIT, gather_swizzled=aligned)
    __call__ = clone(Sparse.__call__, mla31=Obj(_check_layout=layout))

    def refresh(self, ex, raw, table, a, b):
        if (b - a) * 512 + self.nw <= CAP:
            return self.gather(ex, raw, table, a, b)
        self.extend(ex, raw, table, a, b)
        entry = self.entries[-1]
        if entry[3] and entry[2] + self.nw > CAP:
            # Opaque holes must still use the checked masked path, with each
            # workspace inside its original address envelope.
            self.entries.pop()
            mid = a + (b - a) // 2
            self.gather(ex, raw, table, a, mid)
            self.gather(ex, raw, table, mid, b)


configured = lru_cache(None)(clone(kept.__wrapped__, Sparse=Expanded))
