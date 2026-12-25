"""Test a row-preserving CP8 suffix projection onto a bounded BF16 scratch.
Combine two independently clipped sets, retaining multiplicity and order.
Optional deduplication picks one output slot per page token in a first pass.
The second kernel reads the final slot number across all such occurrences.
Aliases never race on a KV store. No host count read or sentinel dereference.
"""

import torch, triton
import triton.language as tl
from . import p22_padded


@triton.jit
def _slots(W, L, E, J, Raw, Owner, Bad, SW, EX, D: tl.constexpr):
    r = tl.program_id(0)
    j = tl.arange(0, 1024)
    sw = tl.load(L + r)
    ex = tl.load(J + r)
    a = tl.load(W + 128 * r + j, (j < 128) & (j < sw), -1)
    b = tl.load(E + 512 * r + j - 128, (j >= 128) & (j < 640) & (j < 128 + ex), -1)
    k = tl.where(j < 128, a, b)
    limit = tl.where(j < 128, SW, EX)
    v = (k >= 0) & (k < limit)
    key = tl.where(v, tl.where(j < 128, k, k + SW), -1)
    bad = (
        (sw < 0)
        | (sw > 128)
        | (ex < 0)
        | (ex > 512)
        | (tl.max(((k < -1) | (k >= limit)).to(tl.int32), axis=0) != 0)
    )
    if bad:
        tl.atomic_add(Bad, 1)
    slot = r * 640 + j
    tl.store(Raw + slot, key, j < 640)
    if D:
        tl.atomic_xchg(Owner + tl.maximum(key, 0), slot, mask=v, sem="relaxed")


@triton.jit
def _pack(Raw, Owner, Ids, Lens, Bad, D: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, 1024)
    key = tl.load(Raw + i * 640 + j, j < 640, -1)
    bit = (key >= 0).to(tl.int32)
    size = tl.sum(bit, axis=0)
    if D:
        ix = tl.load(Owner + tl.maximum(key, 0), key >= 0, 0)
    else:
        ix = i * 640 + j
    if size == 640:
        tl.store(Ids + i * 640 + j, ix, j < 640)
    else:
        spare = tl.min(tl.where(bit != 0, ix, 2147483647), axis=0)
        spare = tl.where(size > 0, spare, 0)
        at = tl.cumsum(bit, axis=0)
        col = tl.where(bit != 0, at - 1, size + j - at)
        tl.store(Ids + i * 640 + col, tl.where(bit != 0, ix, spare), j < 640)
    tl.store(Lens + i, tl.maximum(1, size))
    if size < 1:
        tl.atomic_add(Bad, 1)


@triton.jit
def _gather(
    F8, U, H, KV, Slots, Owner, Base, P: tl.constexpr, G: tl.constexpr, D: tl.constexpr
):
    t = tl.program_id(0) * G
    slot = t // P * 640 + 640 - P + tl.arange(0, G) + t % P
    if P == 128:
        slot = t // 128 * 640 + tl.arange(0, G) + t % 128
    key = tl.load(Slots + slot)
    active = key >= 0
    if D:
        best = tl.load(Owner + tl.maximum(0, key), mask=active, other=-1)
        active = active & (best == slot)
    if tl.max(active.to(tl.int32), axis=0) == 0:
        return
    row = tl.maximum(0, key - Base)
    page = (row // 256).to(tl.int64) * (256 * 585)
    p = page + (row % 256) * 576
    s = page + 256 * 576 + (row % 256) * 8
    d = tl.arange(0, 512)
    v = tl.load(
        F8 + p[:, None] + d[None, :],
        mask=active[:, None] & (d[None, :] < 448),
        other=0.0,
    ).to(tl.float32)
    rope = tl.load(
        H + p[:, None] // 2 + 224 + d[None, :] % 64,
        mask=active[:, None] & (d[None, :] >= 448),
        other=0.0,
    ).to(tl.float32)
    exp = tl.load(
        U + s[:, None] + d[None, :] // 64,
        mask=active[:, None] & (d[None, :] < 448),
        other=0,
    ).to(tl.int32)
    scale = tl.where(exp == 0, 0x00400000, exp << 23).to(tl.float32, bitcast=True)
    y = tl.where(d[None, :] < 448, v * scale, rope)
    tl.store(
        KV + slot[:, None] * 512 + d[None, :], y.to(tl.bfloat16), mask=active[:, None]
    )


class Tile:
    def __init__(self, q, sw, ex, kind="b6c5d8", dedup=True, group=4):
        self.d = dedup
        self.g = group
        self.n = n = len(q)
        assert 1 <= n <= 512 and group in (1, 2, 4, 8)
        self.cs, self.ce = len(sw) * 256, len(ex) * 256

        def ints(*s):
            return torch.empty(s, dtype=torch.int32, device=q.device)

        self.seq = ints(n * 640)
        self.ids = ints(n, 1, 640)
        self.owners = ints(self.cs + self.ce) if dedup else self.seq
        self.stats = ints(2).zero_()
        self.bad = self.stats[:1]
        self.repairs = self.stats[1:]
        self.l = ints(2048).zero_()[:n]
        self.kv = q.new_empty((n * 640, 1, 512))
        self.plan = p22_padded.Plan(q.device.index, n, 640, kind)

    def gather(self, sw, ex, w, l, e, j, fresh=True):
        n, d, g = self.n, self.d, self.g
        assert len(sw) * 256 == self.cs and len(ex) * 256 == self.ce
        if fresh:
            _slots[(n,)](
                w,
                l,
                e,
                j,
                self.seq,
                self.owners,
                self.bad,
                self.cs,
                self.ce,
                d,
                num_warps=4,
            )
            _pack[(n,)](
                self.seq, self.owners, self.ids, self.l, self.bad, d, num_warps=4
            )

        def load(page, width, delta):
            _gather[(n * width // g,)](
                page.view(torch.float8_e4m3fn),
                page.view(torch.uint8),
                page.view(torch.bfloat16),
                self.kv,
                self.seq,
                self.owners,
                delta,
                width,
                g,
                d,
                num_warps=min(4, g),
                num_stages=1,
            )

        load(sw, 128, 0)
        if fresh:
            load(ex, 512, self.cs)

    def read(self, q, s):
        return self.plan.run(q, self.kv, self.ids, s, self.l, self.repairs, None)
