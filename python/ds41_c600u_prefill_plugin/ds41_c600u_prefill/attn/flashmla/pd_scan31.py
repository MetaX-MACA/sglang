"""Scan the masked rows together before scheduling numerical repairs. Repair only groups of
heads whose maximum score or normalizer failed the numerical guard.
The inputs and output belong to the checked Rows or Panel launcher."""

from .pd_qplan31 import Quick, Bundle, FastPiece, Prepared, clone
from .pd_union31 import Bank, Piece, Union
from .pd_runmap31 import (
    torch,
    triton,
    tl,
    Schedule,
    Panel,
    Rows,
    image,
    panels,
    layout,
    Short,
)


@triton.jit
def _scan(
    q,
    kv,
    ix,
    sink,
    lens,
    y,
    mx,
    lse,
    counter,
    n,
    ROWS: tl.constexpr,
    PITCH: tl.constexpr,
    HEADS: tl.constexpr,
    TILE: tl.constexpr,
    RESIDUAL: tl.constexpr,
):
    pid = tl.program_id(0)
    z = tl.arange(0, ROWS * 64)
    start = pid * ROWS
    j = start * 64 + z
    m = tl.load(mx + j, j < 64 * n, other=0.0)
    h = tl.load(lse + j, j < 64 * n, other=0.0)
    alert = (m != m) | (h != h) | (tl.abs(m) > 64.0) | (tl.abs(h) > 75.0)
    if tl.max(alert.to(tl.int32), 0) != 0:
        group = tl.arange(0, ROWS * 64 // HEADS)
        bad = tl.max(tl.reshape(alert.to(tl.int32), (ROWS * 64 // HEADS, HEADS)), 1)
        count = tl.sum(bad, 0)
        tl.atomic_add(counter, count, sem="relaxed")
        for step in tl.range(0, count, num_stages=1):
            first = tl.min(tl.where(bad > 0, group, ROWS * 64 // HEADS), 0)
            row = start + first // (64 // HEADS)
            head = (first % (64 // HEADS)) * HEADS + tl.arange(0, HEADS)
            bad = tl.where(group == first, 0, bad)
            d = tl.arange(0, 512)
            cols = tl.arange(0, TILE)
            offsets = (row * 64 + head[:, None]) * 512 + d[None, :]
            qv = tl.load(q + offsets)
            length = tl.load(lens + row)
            running = tl.full([HEADS], -float("inf"), tl.float32)
            den = tl.full([HEADS], 0.0, tl.float32)
            out = tl.full([HEADS, 512], 0.0, tl.float32)
            for tile_id in tl.range(0, tl.cdiv(length, TILE), num_stages=1):
                col = tile_id * TILE + cols
                index = tl.load(ix + row * PITCH + col, col < length, other=0)
                vv = tl.load(
                    kv + index[:, None] * 512 + d[None, :],
                    col[:, None] < length,
                    other=0.0,
                )
                dot = tl.dot(qv, tl.trans(vv)) * 0.04419417382415922
                dot = tl.where(col[None, :] < length, dot, -float("inf"))
                new = tl.maximum(running, tl.max(dot, 1))
                scale = tl.exp(running - new)
                p = tl.exp(dot - new[:, None])
                den = den * scale + tl.sum(p, 1)
                hi = p.to(tl.bfloat16)
                out = out * scale[:, None] + tl.dot(hi, vv)
                if RESIDUAL:
                    lo = (p - hi.to(tl.float32)).to(tl.bfloat16)
                    out += tl.dot(lo, vv)
                running = new
            s = tl.load(sink + head)
            final = tl.maximum(s, running)
            factor = tl.exp(running - final)
            # +inf sink contributes all the mass, including for extreme query rows.
            w = tl.where(
                s == float("inf"), 0.0, factor / (den * factor + tl.exp(s - final))
            )
            tl.store(y + offsets, out * w[:, None])


def repair(z, y, m, h, counter, *, heads=16, tile=32, residual=True, warps=4, rows=16):
    q, v, i, s, l = z
    if (
        heads not in (16, 32)
        or tile not in (16, 32)
        or warps not in (4, 8)
        or i.size(-1) not in (128, 640)
        or q.size(0) > 2048
        or len(v) > 1048576
    ):
        raise ValueError("unexpected masked launch")
    if rows not in (1, 2, 4, 8, 16, 32):
        raise ValueError("invalid scan block")
    _scan[(triton.cdiv(len(q), rows),)](
        q,
        v,
        i,
        s,
        l,
        y,
        m,
        h,
        counter,
        len(q),
        rows,
        i.shape[-1],
        heads,
        tile,
        residual,
        num_warps=warps,
        num_stages=1,
    )


class Device:
    def __init__(self, *args):
        super().__init__(*args)
        self.counter = torch.zeros(1, device=self.dev, dtype=torch.int32)

    def __call__(self, q, v, s):
        multi = len(self.slabs) > 1
        if multi:
            out = torch.empty_like(q)
        for a, b, m, w, ix, l, words, src in self.slabs:
            n = b - a
            x = q.index_select(0, src) if src is not None else q[a:b]
            if m != n:
                x = torch.cat((x, x[-1:].expand(m - n, -1, -1)))
            z = x, v, ix, s, l
            if w == 640:
                layout(*z)
                y = self.core(*z, "direct3")()[0]
            elif w == 128:
                y = Short(*z)()[0]
            else:
                op = (
                    Panel(z, words, panels(self.dev.index))
                    if words
                    else Rows(z, -w // 32, image(self.dev.index, -w // 32))
                )
                y, mx, lse = op()
                repair(z, y, mx, lse, self.counter)
            if not multi:
                return y[:n]
            if src is not None:
                out.index_copy_(0, src, y[:n])
            else:
                out[a:b].copy_(y[:n])
        return out

    def inspect(self):
        self.repairs = int(self.counter.item())
        return super().inspect()


class Checked(Device, Schedule):
    pass


class Regular(Device, Prepared):
    pass


class AsyncBank(Bundle):
    refresh = clone(Bundle.refresh, Prepared=Regular)
    __call__ = clone(Bank.__call__, Schedule=Checked)


class AsyncPiece(FastPiece):
    run = clone(Piece.run, Bank=AsyncBank, Schedule=Checked)


class ScanPlan(Quick):
    __init__ = clone(Union.__init__, Piece=AsyncPiece)
    __init__.__kwdefaults__ = dict(Union.__init__.__kwdefaults__)
