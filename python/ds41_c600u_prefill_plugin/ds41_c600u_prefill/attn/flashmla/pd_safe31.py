"""Protect the partial P source before any new compressed gather.

Physical slot vectors, page layouts and request positions must stay immutable
throughout a chunk. A grouped reader consumes the source's own private copy.
"""

from types import FunctionType
from functools import lru_cache
from .pd_plan31 import torch, triton, tl
from .pd_first31 import First, first
from .pd_firstreuse31 import reuse


@triton.jit
def _check(raw, pos, window, counts, flags, nk, R: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, 512)
    p = tl.load(pos + row)
    x = tl.load(raw + row * 512 + j)
    bad = tl.max(((x < -1) | (x >= (p + 1) // R)).to(tl.int32), axis=0)
    sw = tl.load(window + row * 128 + tl.arange(0, 128))
    n = tl.load(counts + row)
    swbad = tl.max(((sw < -1) | (sw >= nk)).to(tl.int32), axis=0)
    tl.store(flags + row, bad | swbad | (n < 0).to(tl.int32) | (n > 128).to(tl.int32))


class Protected(First):
    def __call__(self, *new):
        args = new or self.args
        q, k, r, fb, p, m, s = args
        if self.mode == "segments" and self.ratio == r:
            c = self.cache
            if (
                c is not self.b.forward_metadata.sparse_prefill_cache
                or q.device != self.v.device
                or q.shape != self.args[0].shape
                or torch.cuda.current_device() != q.device.index
                or torch.cuda.is_current_stream_capturing()
                or torch.cuda.current_stream().cuda_stream != self.stream
            ):
                return self.fallback(args)
            n = len(q)
            raw = m.sparse_raw_indices(r)
            sw, l, pos = c.c0_combined_indices, c.c0_combined_lens, c.query_pos
            if (
                raw is None
                or raw.ndim != 2
                or len(raw) < n
                or raw.shape[1] != 512
                or sw.shape != (n, 128)
                or pos.numel() < n
                or l.numel() != n
                or any(
                    t.device != q.device
                    or t.dtype != torch.int32
                    or not t.is_contiguous()
                    for t in (raw, sw, l, pos)
                )
            ):
                return self.fallback(args)
            if not hasattr(self, "bad"):
                self.bad = torch.empty(n, device=q.device, dtype=torch.int32)
            _check[(n,)](raw, pos, sw, l, self.bad, len(self.wi), r, num_warps=2)
            if self.bad.cpu().numpy().any():
                self.last = "invalid"
                raise ValueError("invalid partial request-local or window indices")
        return super().__call__(*args)


def checked(key, tracker, cls):
    base = first(key, tracker, cls)
    f = base.__call__

    class Guard(base):
        __call__ = FunctionType(
            f.__code__,
            dict(f.__globals__, CheckedPrefill=Protected),
            f.__name__,
            f.__defaults__,
            f.__closure__,
        )

    return Guard


_factory = reuse.__wrapped__
safe = lru_cache(None)(
    FunctionType(
        _factory.__code__,
        dict(_factory.__globals__, first=checked),
        "safe",
        _factory.__defaults__,
        _factory.__closure__,
    )
)
