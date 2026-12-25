"""One checked mapping pass for an entire active history. Precompute row
counts and bounds along with the gather. Holes take the general compact route.
No dependence on the number, alignment, rank or relative sizes of requests."""

import numpy as np
from .pd_union31 import (
    Union,
    Piece,
    Bank,
    route,
    Schedule,
    _pages,
    torch,
    triton,
    tl,
    aligned,
)
from .pd_ragplan31 import clone


@triton.jit
def _pack_map(
    raw,
    window,
    counts,
    starts,
    base,
    pos,
    seq,
    out,
    lengths,
    flags,
    nr,
    nw,
    nc,
    R: tl.constexpr,
    NB: tl.constexpr,
):
    row = tl.program_id(0)
    lo = 0
    hi = nr
    for _ in tl.static_range(NB):
        mid = (lo + hi + 1) // 2
        cut = tl.load(starts + mid)
        lo = tl.where(cut <= row, mid, lo)
        hi = tl.where(cut <= row, hi, mid - 1)
    req = tl.minimum(lo, nr - 1)
    t = tl.load(pos + row) + 1
    size = tl.load(seq + req)
    limit = tl.maximum(0, tl.minimum(t, size) // R)
    offset = tl.load(base + req)
    j = tl.arange(0, 512)
    idx = tl.load(raw + row * 512 + j)
    valid = (idx >= 0) & (idx < limit)
    invalid = tl.max(((idx < -1) | (idx >= limit)).to(tl.int32), 0)
    width = tl.minimum(limit, 512)
    holes = tl.max((valid != (j < width)).to(tl.int32), 0)
    k = tl.arange(0, 128)
    w = tl.load(window + row * 128 + k)
    l = tl.load(counts + row)
    length = tl.minimum(128, tl.maximum(l, 0))
    bad = tl.max(((k < length) & ((w < 0) | (w >= nw))).to(tl.int32), 0)
    # Layout for width c and length w is [min(64,c), w, 512-min(64,c), 128-w].
    # Each address is written once, including all inactive positions.
    first = tl.minimum(64, width)
    dst = j + tl.where(j < first, 0, length)
    tl.store(out + row * 640 + dst, tl.where(valid, offset + idx, 0))
    dstw = tl.where(k < length, first + k, 512 + k)
    tl.store(
        out + row * 640 + dstw, tl.where((k < length) & (w >= 0) & (w < nw), w + nc, 0)
    )
    count = length + width
    invalid = (
        (invalid > 0)
        | (l <= 0)
        | (l > 128)
        | (t <= 0)
        | (t > size)
        | (bad > 0)
        | (lo >= nr)
    )
    tl.store(lengths + row, count)
    tl.store(flags + row, tl.where(invalid, 4096, tl.where(holes != 0, 2048, count)))


def partition(counts, choice="auto"):
    n = len(counts)
    mx = int(counts.max())
    mn = int(counts.min())
    if mn < 1 or mx > 640 or n > 2048:
        raise ValueError("bad count")
    if mn == 640:
        return [(0, n, 640, None, n * 640)]
    if mx <= 256:
        return [(0, n, -256, None, n * 256)]
    if choice == "single":
        w = 448 if mx <= 448 else 640
        return [(0, n, -w, None, n * w)]
    groups = counts[: n // 16 * 16].reshape(-1, 16)
    ends = groups.max(1) if len(groups) else np.empty(0, np.int32)
    full = groups.min(1) == 640 if len(groups) else np.empty(0, np.bool_)
    if n % 16:
        ends = np.append(ends, counts[n // 16 * 16 :].max())
        full = np.append(full, counts[n // 16 * 16 :].min() == 640)
    # Long contiguous full runs use the replay-enabled full kernel.
    if choice in ("auto", "runs") and n >= 256 and int(full.sum()) * 16 >= n * 0.55:
        cuts = [0, *((np.flatnonzero(full[1:] != full[:-1]) + 1) * 16).tolist(), n]
        if len(cuts) <= 5 or choice == "runs":
            return [
                (a, b, 640, None, (b - a) * 640)
                if full[a // 16]
                else (a, b, *partition(counts[a:b], "panel")[0][2:])
                for a, b in zip(cuts, cuts[1:])
            ]
    above = ends > 256
    high = ends > 448
    if high.all():
        return [(0, n, -640, None, n * 640)]
    if above.all() and not high.any():
        return [(0, n, -448, None, n * 448)]
    words = np.zeros((4, 2), dtype="<u4")
    for j, mask in enumerate((above, high)):
        slots = np.packbits(mask, bitorder="little")
        words.view(np.uint8).reshape(4, 2, 4).transpose(1, 0, 2)[j].flat[
            : len(slots)
        ] = slots
    sizes = 256 + 192 * above.astype(np.int32) + 192 * high.astype(np.int32)
    work = int(sizes.sum()) * 16 - int(sizes[-1]) * ((-n) % 16)
    return [(0, n, 0, words.view("<i4").reshape(-1).tolist(), work)]


class Prepared(Schedule):
    def __init__(self, ix, lengths, counts, core, choice):
        self.core = core
        self.dev = ix.device
        self.n, self.w = ix.shape
        self.ix = ix
        self.lengths = lengths
        self.repairs = 0
        self.grouped = False
        self.signature = counts.tobytes()
        self.status = torch.empty(
            self.n + (self.n + 15) // 16, device=self.dev, dtype=torch.int32
        )
        self.slabs = []
        self.useful = int(counts.sum())
        self.padded = 0
        for a, b, width, words, work in partition(counts, choice):
            if a % 4 or a < 0 or b > self.n or a >= b:
                raise ValueError("invalid segment")
            self.padded += work
            self.slabs.append(
                (a, b, b - a, width, ix[a:b, None], lengths[a:b], words, None)
            )


class Bundle(Bank):
    def __init__(self, *args):
        super().__init__(*args)
        self.prepared = None
        self.special = 0
        self.holes = 0
        if self.pick == "whole":
            self.counts = torch.ones(4096, device=self.dev, dtype=torch.int32)

    def refresh(self, ex, raw, table, a, b):
        if (
            self.pick != "whole"
            or self.choice not in ("auto", "panel", "runs", "single")
            or self.align > 1
        ):
            return super().refresh(ex, raw, table, a, b)
        self.maps.clear()
        c = self.cache
        nc = self.nc
        key = (table.data_ptr(), table.stride(), table.shape, len(ex))
        rebuild = nc > 0 and self.page_key != key
        if rebuild:
            _pages[((nc + 255) // 256,)](
                table,
                c.query_start_loc,
                self.base,
                self.ids,
                self.flags[self.n :],
                c.num_reqs,
                nc,
                table.stride(0),
                table.shape[1],
                len(ex),
                self.ps,
                c.num_reqs.bit_length(),
                num_warps=2,
            )
        _pack_map[(self.n,)](
            raw,
            c.c0_combined_indices,
            c.c0_combined_lens,
            c.query_start_loc,
            self.base,
            c.query_pos,
            c.seq_lens,
            self.combined,
            self.counts,
            self.flags,
            c.num_reqs,
            self.nw,
            nc,
            self.r,
            c.num_reqs.bit_length(),
            num_warps=2,
        )
        check = (self.flags if rebuild else self.flags[: self.n]).cpu().numpy()
        counts = check[: self.n]
        highest = int(counts.max())
        if highest > 2048 or (rebuild and check[self.n :].max() != 0):
            raise ValueError("invalid causal position, page number or window")
        if rebuild:
            self.page_key = key
        if highest > 640:
            self.holes += 1
            return super().refresh(ex, raw, table, a, b)
        if nc:
            aligned(ex, self.ids, self.ps, self.v[:nc], standard=True)
        if counts.min() < 640:
            if self.prepared is None or self.prepared.signature != counts.tobytes():
                self.prepared = Prepared(
                    self.combined, self.counts, counts, self.cls, self.choice
                )
            self.maps[0] = self.prepared
        self.special += 1
        self.entries.append((0, self.n, nc, int(bool(self.maps)), self.v))

    def details(self):
        return dict(super().details(), packed=self.special, irregular=self.holes)


class FastPiece(Piece):
    run = clone(Piece.run, Bank=Bundle)


class Quick(Union):
    __init__ = clone(Union.__init__, Piece=FastPiece)
    __init__.__kwdefaults__ = dict(Union.__init__.__kwdefaults__)
