"""Disjoint masked P grid for equal, cold CP8 requests.

For each row, sanitize every memory address before launch. The QK stage
suppresses the inactive columns before max, exponent or PV. Verify length,
slots and finite max before returning O. The original masked operation is
retained for non-full masks and extreme scores.
"""

from types import FunctionType
from functools import lru_cache
import math
from .pd_ragged31 import shape, assembly
from .pd_ragop31 import Mask
from .pd_safe31 import Protected, checked, _factory, torch, triton, tl


@triton.jit
def _sanitize(
    ix,
    counts,
    dst,
    status,
    mac,
    mask,
    first,
    nk,
    R: tl.constexpr,
    W: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0)
    pos = (i & mask) * 8 + first
    length = tl.load(counts + i)
    expect = tl.minimum(pos, 128)
    if R != 0:
        expect += tl.minimum(pos // R, 512)
    j = tl.arange(0, B)
    k = tl.load(ix + i * W + j, j < W, other=0)
    enabled = (j < length) & (j < W)
    bad = enabled & ((k < -1) | (k >= nk))
    absent = enabled & (k < 0)
    valid = enabled & ~bad & ~absent
    status1 = tl.max(tl.where(bad, 2, tl.where(absent, 1, 0)), axis=0)
    status2 = tl.where(
        (length < 0) | (length > W),
        2,
        tl.where((length != expect) | (expect > mac), 1, 0),
    )
    tl.store(dst + i * W + j, tl.where(valid, k, 0), j < W)
    tl.store(status + i, tl.maximum(status1, status2))


@triton.jit
def _finite(mx, status, n):
    tile = tl.program_id(0)
    j = tile * 1024 + tl.arange(0, 1024)
    v = tl.load(mx + j, j < 64 * n, other=0.0)
    tl.store(
        status + n + tile, tl.max(tl.where((v != v) | (tl.abs(v) > 64.0), 1, 0), axis=0)
    )


class Ragged(Protected):
    # Lab: a provider must be supplied by a checked subclass.
    provider = None
    policy = None

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.ragged = 0
        self.rejected = 0
        self.geom = None
        if self.mode not in ("window", "segments"):
            return
        n = len(self.args[0])
        c = self.cache
        bs = c.num_reqs
        if not (
            1 <= bs <= 32
            and 16 <= n <= 2048
            and n % bs == 0
            and self.inv is None
            and getattr(c, "swa_indices", None) is None
        ):
            return
        b = n // bs
        if not self.policy(n, b, self.ratio) or b not in (
            16,
            32,
            64,
            128,
            256,
            512,
            1024,
            2048,
        ):
            return
        if any(k != 8 * b for k in c.seq_lens_cpu):
            return
        # Long-lived request and slot layout is bound by CheckedPrefill.
        if c.query_start_loc.cpu().tolist() != list(range(0, n + 1, b)):
            return
        pos = c.query_pos.cpu().tolist()
        rank = pos[0]
        if (
            not 0 <= rank < 8
            or len(pos) != n
            or any(p != rank + (j % b) * 8 for j, p in enumerate(pos))
        ):
            return
        from flash_mla import flash_mla_sparse_fwd

        self.original_mla = flash_mla_sparse_fwd
        self.geom = b, rank, shape(b, self.ratio)
        self.code = self.provider(self.v.device.index, self.ratio, self.geom[2])
        self.ranges = [(0, n, False)]
        if self.ratio:
            self.need.zero_()
        self.mla = self.execute
        self.warn = torch.empty(
            n + (n + 15) // 16, device=self.v.device, dtype=torch.int32
        )
        self.clean = torch.empty(
            (n, 1, 640 if self.ratio else 128), device=self.v.device, dtype=torch.int32
        )

    def execute(self, *, q, kv, indices, sm_scale, d_v, attn_sink, topk_length):
        def native():
            self.rejected += 1
            self.last = "masked_original"
            return self.original_mla(
                q=q,
                kv=kv,
                indices=indices,
                sm_scale=sm_scale,
                d_v=d_v,
                attn_sink=attn_sink,
                topk_length=topk_length,
            )

        n = len(q)
        w = self.clean.shape[2]
        b, rank, tiles = self.geom
        if (
            not math.isclose(sm_scale, 512**-0.5, rel_tol=1e-7)
            or d_v != 512
            or indices.shape != self.clean.shape
            or topk_length.shape != (n,)
            or any(
                t.dtype != torch.int32 or t.device != q.device or not t.is_contiguous()
                for t in [indices, topk_length]
            )
        ):
            return native()
        _sanitize[(n,)](
            indices,
            topk_length,
            self.clean,
            self.warn,
            tiles * 32,
            b - 1,
            rank + 1,
            len(kv),
            self.ratio,
            w,
            1024 if self.ratio else 128,
            num_warps=4 if self.ratio else 1,
        )
        f = Mask(
            (q, kv, self.clean, attn_sink, topk_length), b, self.ratio, rank, self.code
        )
        out, mx, _ = f()
        _finite[((n + 15) // 16,)](mx, self.warn, n, num_warps=4)
        status = int(self.warn.cpu().numpy().max())
        if status > 1:
            self.last = "invalid"
            raise ValueError("invalid P-side slot or length")
        if status:
            return native()
        self.last = f"masked_{tiles}"
        self.ragged += 1
        return (out,)


def clone(fn, **replace):
    return FunctionType(
        fn.__code__,
        dict(fn.__globals__, **replace),
        fn.__name__,
        fn.__defaults__,
        fn.__closure__,
    )


def strategy(provider, policy, key="natural", tracker=None, cls=None):
    class Masked(Ragged):
        pass

    Masked.provider = staticmethod(provider)
    Masked.policy = staticmethod(policy)
    factory = clone(_factory, first=clone(checked, Protected=Masked))
    return factory(key, tracker, cls)
