"""Per-query masking for arbitrary P-side request boundaries.
The original implementation still handles holes and unrecognized layouts.
"""

import math
from functools import lru_cache
from .pd_safe31 import Protected, _factory, checked, torch, triton, tl
from .pd_ragplan31 import clone
from .pd_rows31 import Rows, assembly


@triton.jit
def _sanitize(
    ix,
    lens,
    pos,
    dst,
    lengths,
    warn,
    nk,
    R: tl.constexpr,
    W: tl.constexpr,
    KEYS: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0)
    j = tl.arange(0, B)
    end = tl.load(pos + i) + 1
    want = tl.minimum(end, 128)
    if R != 0:
        want += tl.minimum(end // R, 512)
    l = tl.load(lens + i)
    v = tl.load(ix + i * W + j, j < W, other=0)
    use = (j < l) & (j < W)
    bad = use & ((v < -1) | (v >= nk))
    flags = tl.max(tl.where(bad, 2, tl.where(use & (v < 0), 1, 0)), axis=0)
    flags = tl.maximum(
        flags,
        tl.where(
            (l < 0) | (l > W), 2, tl.where((l != want) | (l > KEYS) | (l == 0), 1, 0)
        ),
    )
    tl.store(dst + i * W + j, tl.where(use & (v >= 0) & (v < nk), v, 0), j < W)
    tl.store(lengths + i, tl.maximum(1, tl.minimum(KEYS, l)))
    tl.store(warn + i, flags)


@triton.jit
def _finite(mx, lse, warn, n):
    k = tl.program_id(0)
    j = k * 1024 + tl.arange(0, 1024)
    m = tl.load(mx + j, j < 64 * n, other=0.0)
    h = tl.load(lse + j, j < 64 * n, other=0.0)
    bad = (m != m) | (tl.abs(m) > 64.0) | (h != h) | (tl.abs(h) > 75.0)
    tl.store(warn + n + k, tl.max(bad.to(tl.int32), axis=0))


class Counts(Protected):
    policy = provider = None

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.geom = None
        self.ragged = self.rejected = 0
        if self.mode not in ("window", "segments") or self.inv is not None:
            return
        c = self.cache
        n = len(self.args[0])
        bs = c.num_reqs
        dev = self.v.device
        r = self.ratio
        if not (
            1 <= bs <= 32
            and 1 <= n <= 2048
            and getattr(c, "swa_indices", None) is None
            and len(c.seq_lens_cpu) == bs
            and c.query_pos.numel() >= n
            and c.query_pos.is_contiguous()
            and c.query_pos.device == dev
            and c.query_pos.dtype == torch.int32
        ):
            return
        longest = int(max(c.seq_lens_cpu))
        shortest = int(min(c.seq_lens_cpu))
        if not self.policy(n, bs, r, shortest, longest):
            return
        cap = min(128, longest) + (min(512, longest // r) if r else 0)
        tiles = next(t for t in ((8, 14, 20) if r else (4,)) if cap <= 32 * t)
        from flash_mla import flash_mla_sparse_fwd

        self.original_mla = flash_mla_sparse_fwd
        self.geom = (shortest, longest, tiles)
        self.code = self.provider(dev.index, tiles)
        self.ranges = [(0, n, False)]
        if r:
            self.need.zero_()
        self.mla = self.execute
        self.flags2 = torch.empty(n + (n + 15) // 16, device=dev, dtype=torch.int32)
        self.clean = torch.empty(
            (n, 1, 640 if r else 128), device=dev, dtype=torch.int32
        )
        self.clipped = torch.ones(2048, device=dev, dtype=torch.int32)

    def execute(self, *, q, kv, indices, sm_scale, d_v, attn_sink, topk_length):
        def native():
            self.last = "row_native"
            self.rejected += 1
            return self.original_mla(
                q=q,
                kv=kv,
                indices=indices,
                sm_scale=sm_scale,
                d_v=d_v,
                attn_sink=attn_sink,
                topk_length=topk_length,
            )

        n, _, w = self.clean.shape
        tiles = self.geom[-1]
        if (
            indices.shape != self.clean.shape
            or topk_length.shape != (n,)
            or len(q) != n
            or not math.isclose(sm_scale, 512**-0.5, rel_tol=1e-7)
            or d_v != 512
            or any(
                t.dtype != torch.int32 or not t.is_contiguous() or t.device != q.device
                for t in (indices, topk_length)
            )
        ):
            return native()
        _sanitize[(n,)](
            indices,
            topk_length,
            self.cache.query_pos,
            self.clean,
            self.clipped,
            self.flags2,
            len(kv),
            self.ratio,
            w,
            tiles * 32,
            1024 if self.ratio else 128,
            num_warps=4 if self.ratio else 1,
        )
        f = Rows((q, kv, self.clean, attn_sink, self.clipped[:n]), tiles, self.code)
        y, m, l = f()
        _finite[((n + 15) // 16,)](m, l, self.flags2, n, num_warps=4)
        status = int(self.flags2.cpu().numpy().max())
        if status > 1:
            self.last = "invalid"
            raise ValueError("invalid row length or KV slot")
        if status:
            return native()
        self.ragged += 1
        self.last = f"rows_{tiles}"
        return (y,)


def strategy(provider, policy, key="natural", tracker=None, cls=None):
    class WithRows(Counts):
        pass

    WithRows.provider = staticmethod(provider)
    WithRows.policy = staticmethod(policy)
    factory = clone(_factory, first=clone(checked, Protected=WithRows))
    return factory(key, tracker, cls)
