"""Share the decoded physical pages of immutable prefix aliases. Use per-page
coverage, a private prefix sum, then a once-per-source checked address map.
For nonuniform per-row maps or holes use the guarded selected-key path.
"""

from .pd_phys31 import factory, clone, torch, triton, tl, CAP, pair


@triton.jit
def _claim(
    starts,
    seq,
    table,
    used,
    failed,
    np,
    width,
    pitch,
    cols,
    R: tl.constexpr,
    PS: tl.constexpr,
):
    pid = tl.program_id(0)
    r = pid // cols
    first = tl.load(starts + r)
    last = tl.load(starts + r + 1)
    length = tl.load(seq + r) // R
    j = (pid % cols) * 128 + tl.arange(0, 128)
    amt = tl.maximum(tl.minimum(length - j * PS, PS), 0)
    active = (last > first) & (amt > 0)
    pg = tl.load(table + first.to(tl.int64) * pitch + j, active & (j < width), other=-1)
    valid = (pg >= 0) & (pg < np)
    tl.atomic_max(
        used + tl.where(valid, pg, 0), amt, mask=active & valid, sem="relaxed"
    )
    tl.store(failed + pid, tl.max((active & (~valid)).to(tl.int32), 0))


@triton.jit
def _ranges(used, remap, count, np):
    p = tl.program_id(0) * 512 + tl.arange(0, 512)
    n = tl.load(used + p, p < np, other=0)
    s = tl.sum(n, 0)
    base = tl.atomic_add(count, s, sem="relaxed")
    loc = base + tl.cumsum(n, 0) - n
    tl.store(remap + p, loc, p < np)


@triton.jit
def _scatter(
    table,
    used,
    remap,
    starts,
    raw,
    window,
    lengths,
    seq,
    pos,
    ids,
    out,
    failed,
    total,
    nr,
    n,
    nw,
    width,
    pitch,
    np,
    slots,
    PS: tl.constexpr,
    R: tl.constexpr,
    NB: tl.constexpr,
):
    i = tl.program_id(0)
    if i < n:
        lo = 0
        hi = nr
        for _ in tl.static_range(NB):
            mid = (hi + lo + 1) // 2
            x = tl.load(starts + mid)
            lo = tl.where(x <= i, mid, lo)
            hi = tl.where(x <= i, hi, mid - 1)
        req = tl.minimum(nr - 1, lo)
        t = tl.load(pos + i) + 1
        size = tl.load(seq + req)
        limit = tl.minimum(t, size) // R
        j = tl.arange(0, 512)
        k = tl.load(raw + i * 512 + j)
        good = (k >= 0) & (k < limit) & (k // PS < width)
        page = tl.load(table + i.to(tl.int64) * pitch + k // PS, good, other=-1)
        ok = good & (page >= 0) & (page < np)
        loc = tl.load(remap + page, ok, other=0)
        count = tl.load(used + page, ok, other=0)
        missing = (~ok) | (k % PS >= count)
        loc = tl.where(missing, 0, loc + k % PS)
        tl.store(out + i * 640 + j + tl.where(j < 64, 0, 128), loc)
        nc = tl.load(total)
        m = tl.arange(0, 128)
        idx = tl.load(window + i * 128 + m)
        length = tl.load(lengths + i)
        valid = (m < length) & (idx >= 0) & (idx < nw)
        tl.store(out + i * 640 + 64 + m, tl.where(valid, nc + idx, 0))
        bad = tl.max(missing.to(tl.int32), 0) | tl.max((~valid).to(tl.int32), 0)
        bad = bad | ((t > size) | (t <= 0) | (lo >= nr) | (length != 128)).to(tl.int32)
        tl.store(failed + i, bad)
    else:
        pgid = i - n
        amount = tl.load(used + pgid)
        if amount > 0:
            start = tl.load(remap + pgid)
            col = tl.arange(0, PS)
            tl.store(
                ids + start + col,
                pgid * PS + col,
                (col < amount) & (start + col < slots),
            )


def pages(self, sw, ex, raw, table):
    if self.pick != "compact":
        return self.ordinary(sw, ex, raw, table)
    self.maps.clear()
    c = self.cache
    n = self.n
    nr = c.num_reqs
    width = table.shape[1]
    pitch = table.stride(0)
    np = len(ex)
    cols = (max(c.seq_lens_cpu) // self.r + self.ps * 128 - 1) // (self.ps * 128)
    blocks = nr * cols
    cap = min(n * 512, CAP - self.nw)
    used = self.owner[:np]
    remap = self.remap[:np]
    if not hasattr(self, "_report"):
        self._report = torch.empty(n + blocks + 1, dtype=torch.int32, device=self.dev)
    status = self._report
    count = status[-1:]
    key = (table.data_ptr(), pitch, width, np)
    fresh = getattr(self, "_table", None) != key or self._ref is not table
    if fresh:
        used.zero_()
        count.zero_()
        _claim[(blocks,)](
            c.query_start_loc,
            c.seq_lens,
            table,
            used,
            status[n:],
            np,
            width,
            pitch,
            cols,
            self.r,
            self.ps,
            num_warps=1,
        )
        _ranges[((np + 511) // 512,)](used, remap, count, np, num_warps=4)
    _scatter[(n + (np if fresh else 0),)](
        table,
        used,
        remap,
        c.query_start_loc,
        raw,
        c.c0_combined_indices,
        c.c0_combined_lens,
        c.seq_lens,
        c.query_pos,
        self.ids,
        self.combined,
        status,
        count,
        nr,
        n,
        self.nw,
        width,
        pitch,
        np,
        cap,
        self.ps,
        self.r,
        nr.bit_length(),
        num_warps=2,
    )
    host = status.cpu().numpy()
    nc = int(host[-1])
    if not 0 < nc <= cap or host[:-1].max() != 0:
        self._ref = self._table = None
        return self.ordinary(sw, ex, raw, table)
    self._table = key
    self._ref = table
    if self.v is None:
        room = min(n * 512, np * self.ps) + self.nw
        self.v = torch.empty(
            ((room + 511) // 512 * 512, 1, 512), device=self.dev, dtype=torch.bfloat16
        )
    v = self.v[: nc + self.nw]
    pair(sw, ex, self.ps, self.wi, self.ids[:nc], v)
    self.special += 1
    self.entries.append((0, n, nc, 0, v))
    return True


alias = clone(factory, collected=pages)("force", recipe_id=1)
