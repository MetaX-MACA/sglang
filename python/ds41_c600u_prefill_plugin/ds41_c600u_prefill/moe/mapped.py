import torch

import triton

import triton.language as tl


@triton.jit
def histogram(ids, hist, count, chunk: tl.constexpr):
    c = tl.program_id(0)
    ix = c * chunk + tl.arange(0, chunk)
    ex = tl.load(ids + ix, ix < count, 511).to(tl.int32)
    h = tl.histogram(ex, 512)
    expert = tl.arange(0, 512)
    tl.store(hist + c * 384 + expert, h, expert < 384)


@triton.jit
def scan_chunks(hist, offset, total, chunks, chunkcap: tl.constexpr):
    expert = tl.program_id(0)
    i = tl.arange(0, chunkcap)
    v = tl.load(hist + i * 384 + expert, i < chunks, 0)
    tl.store(offset + i * 384 + expert, tl.cumsum(v) - v, i < chunks)
    tl.store(total + expert, tl.sum(v))


@triton.jit
def ranges(counts, table, sizes, mapping, owner, group: tl.constexpr):
    ex = tl.arange(0, 512)
    count = tl.load(counts + ex, ex < 384, 0)
    native = tl.cdiv(count, 64)
    rest = count % 128
    full = count // 128 + (rest > 32).to(tl.int32)
    short = tl.where(rest <= 32, tl.cdiv(rest, 16), 0)
    mine = tl.load(mapping + ex, ex < 384, 0) % group == owner
    mf = tl.where(mine, full, 0)
    ms = tl.where(mine, short, 0)
    tl.store(table + ex, tl.cumsum(native) - native, ex < 384)
    tl.store(table + 384 + ex, tl.cumsum(full) - full, ex < 384)
    tl.store(table + 768 + ex, tl.cumsum(short) - short, ex < 384)
    tl.store(table + 1152 + ex, tl.cumsum(mf) - mf, ex < 384)
    tl.store(table + 1536 + ex, tl.cumsum(ms) - ms, ex < 384)
    tl.store(sizes, tl.sum(native) * 64)
    tl.store(sizes + 1, tl.sum(full) * 128)
    tl.store(sizes + 2, tl.sum(short) * 16)
    tl.store(sizes + 3, tl.sum(mf) * 128)
    tl.store(sizes + 4, tl.sum(ms) * 16)


@triton.jit
def write_rows(
    ids,
    offset,
    counts,
    table,
    nt,
    ft,
    st,
    mft,
    mst,
    count,
    mapping,
    owner,
    group: tl.constexpr,
    chunk: tl.constexpr,
):
    p = tl.program_id(0)
    x = tl.arange(0, chunk)
    ix = p * chunk + x
    e = tl.load(ids + ix, ix < count, 511).to(tl.int32)
    key = tl.sort(e * chunk + x)
    ex = key // chunk
    source = p * chunk + key % chunk
    prev = tl.gather(ex, tl.maximum(0, x - 1), 0)
    first = tl.associative_scan(tl.where((x == 0) | (prev != ex), x, 0), 0, _maximum)
    ok = ex < 384
    start = tl.load(offset + p * 384 + ex, ok, 0)
    pos = start + x - first
    n = tl.load(counts + ex, ok, 0)
    full = n // 128 * 128 + tl.where(n % 128 > 32, n % 128, 0)
    big = ok & (pos < full)
    small = ok & ~big
    mine = tl.load(mapping + ex, ex < 384, 0) % group == owner
    pos0 = tl.load(table + ex, ok, 0) * 64 + pos
    pos1 = tl.load(table + 384 + ex, big, 0) * 128 + pos
    pos2 = tl.load(table + 768 + ex, small, 0) * 16 + pos - full
    pos3 = tl.load(table + 1152 + ex, big & mine, 0) * 128 + pos
    pos4 = tl.load(table + 1536 + ex, small & mine, 0) * 16 + pos - full
    tl.store(nt + pos0, source, ok)
    tl.store(ft + pos1, source, big)
    tl.store(st + pos2, source, small)
    tl.store(mft + pos3, source, big & mine)
    tl.store(mst + pos4, source, small & mine)


@triton.jit
def _maximum(a, b):
    return tl.maximum(a, b)


@triton.jit
def finish_meta(
    counts,
    table,
    nt,
    ne,
    ft,
    fe,
    st,
    se,
    mft,
    mfe,
    mst,
    mse,
    count,
    mapping,
    owner,
    group: tl.constexpr,
):
    e = tl.program_id(0)
    shard = tl.load(mapping + e)
    n = tl.load(counts + e)
    nb = tl.cdiv(n, 64)
    rem = n % 128
    fb = n // 128 + (rem > 32).to(tl.int32)
    sb = tl.where(rem <= 32, tl.cdiv(rem, 16), 0)
    whole = n // 128 * 128 + tl.where(rem > 32, rem, 0)
    native = tl.load(table + e)
    full = tl.load(table + 384 + e)
    small = tl.load(table + 768 + e)
    mfull = tl.load(table + 1152 + e)
    msmall = tl.load(table + 1536 + e)
    lane = tl.arange(0, 128)
    for tile in range(tl.cdiv(nb, 128)):
        j = tile * 128 + lane
        tl.store(ne + native + j, e, j < nb)
        tl.store(fe + full + j, e, j < fb)
        tl.store(mfe + mfull + j, shard // group, (shard % group == owner) & (j < fb))
    tl.store(se + small + lane, e, lane < sb)
    tl.store(
        mse + msmall + lane, shard // group, (shard % group == owner) & (lane < sb)
    )
    tl.store(nt + native * 64 + n + lane, count, n + lane < nb * 64)
    tl.store(ft + full * 128 + whole + lane, count, whole + lane < fb * 128)
    tl.store(
        mft + mfull * 128 + whole + lane,
        count,
        (shard % group == owner) & (whole + lane < fb * 128),
    )
    tail = n - whole
    tl.store(st + small * 16 + tail + lane, count, tail + lane < sb * 16)
    tl.store(
        mst + msmall * 16 + tail + lane,
        count,
        (shard % group == owner) & (tail + lane < sb * 16),
    )


class StableLayout:
    def __init__(self, ids, group, chunk=512):
        self.group = group
        self.chunk = chunk
        n = ids.numel()
        nchunk = triton.cdiv(n, chunk)
        self.hist = ids.new_empty((nchunk, 384))
        self.offset = torch.empty_like(self.hist)
        self.counts = ids.new_empty(384)
        self.table = ids.new_empty((5, 384))
        self.sizes = ids.new_empty(5)
        blocks = triton.cdiv(n, 128) + 384

        def alloc(size, m, i):
            return ids.new_empty(size * m), ids.new_empty(size), self.sizes[i : i + 1]

        self.native = alloc(triton.cdiv(n, 64) + 384, 64, 0)
        self.full = {128: alloc(blocks, 128, 1), 16: alloc(770, 16, 2)}
        self.mine = {
            128: alloc(blocks, 128, 3),
            16: alloc((384 // group + 1) * 2, 16, 4),
        }

    def build(self, ids, rank, mapping):
        count = ids.numel()
        # Size launches from the current batch, not the largest allocation.
        nchunk = triton.cdiv(count, self.chunk)
        assert 0 < nchunk <= len(self.hist)
        owner = rank % self.group
        histogram[(nchunk,)](ids, self.hist, count, self.chunk, num_warps=4)
        scan_chunks[(384,)](
            self.hist,
            self.offset,
            self.counts,
            nchunk,
            triton.next_power_of_2(nchunk),
            num_warps=4,
        )
        ranges[(1,)](
            self.counts, self.table, self.sizes, mapping, owner, self.group, num_warps=4
        )
        a, b = self.full, self.mine
        write_rows[(nchunk,)](
            ids,
            self.offset,
            self.counts,
            self.table,
            self.native[0],
            a[128][0],
            a[16][0],
            b[128][0],
            b[16][0],
            count,
            mapping,
            owner,
            self.group,
            self.chunk,
            num_warps=4,
        )
        finish_meta[(384,)](
            self.counts,
            self.table,
            *self.native[:2],
            *a[128][:2],
            *a[16][:2],
            *b[128][:2],
            *b[16][:2],
            count,
            mapping,
            owner,
            self.group,
            num_warps=4,
        )
