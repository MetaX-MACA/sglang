"""Match the mctlassEx FP4/BF16 accumulation used by the 1214 native
layer for 128..504 local rows. All experts, ranks and distributions use
the same M per forward. No host reads of GPU counts.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _range(counts, sums, sizes, mapping, rank, B: tl.constexpr):
    e = tl.arange(0, 512)
    n = tl.load(counts + e, e < 384, 0)
    part = tl.load(mapping + e, e < 384, 0)
    tiles = tl.cdiv(n, B)
    mine = tl.where(part % 4 == rank, tiles, 0)
    tl.store(sums + e, tl.cumsum(tiles) - tiles, e < 384)
    tl.store(sums + 384 + e, tl.cumsum(mine) - mine, e < 384)
    tl.store(sizes, tl.sum(tiles) * B)
    tl.store(sizes + 3, tl.sum(mine) * B)


@triton.jit
def _high(a, b):
    return tl.maximum(a, b)


@triton.jit
def _permute(
    ids, offset, sums, nt, mt, N, mapping, rank, B: tl.constexpr, C: tl.constexpr
):
    p = tl.program_id(0)
    x = tl.arange(0, C)
    ix = p * C + x
    e = tl.load(ids + ix, ix < N, 511).to(tl.int32)
    key = tl.sort(e * C + x)
    ex = key // C
    token = p * C + key % C
    prev = tl.gather(ex, tl.maximum(0, x - 1), 0)
    start = tl.associative_scan(tl.where((x == 0) | (prev != ex), x, 0), 0, _high)
    ok = ex < 384
    pos = tl.load(offset + p * 384 + ex, ok, 0) + x - start
    mine = ok & (tl.load(mapping + ex, ok, 0) % 4 == rank)
    i0 = tl.load(sums + ex, ok, 0) * B + pos
    i1 = tl.load(sums + 384 + ex, mine, 0) * B + pos
    tl.store(nt + i0, token, ok)
    tl.store(mt + i1, token, mine)


@triton.jit
def _finish(counts, sums, nt, ne, mt, me, N, mapping, rank, B: tl.constexpr):
    e = tl.program_id(0)
    ex = tl.load(mapping + e)
    n = tl.load(counts + e)
    tiles = tl.cdiv(n, B)
    mine = ex % 4 == rank
    i0 = tl.load(sums + e)
    i1 = tl.load(sums + 384 + e)
    j = tl.arange(0, 64)
    for tile in range(tl.cdiv(tiles, 64)):
        k = tile * 64 + j
        tl.store(ne + i0 + k, e, k < tiles)
        tl.store(me + i1 + k, ex // 4, mine & (k < tiles))
    tl.store(nt + i0 * B + n + j, N, n + j < tiles * B)
    tl.store(mt + i1 * B + n + j, N, mine & (n + j < tiles * B))


def pack(layout, ids, rank, mapping):
    from ds41_c600u_prefill.moe.mapped import histogram, scan_chunks

    count = ids.numel()
    assert (
        128 * 48 <= count <= 504 * 48
        and count % (48 * 8) == 0
        and layout.group == 4
        and layout.chunk == 512
    )
    tile = 16 if count < 256 * 48 else 64
    cap = 256 * 48 if tile == 16 else 512 * 48

    def view(args, pad):
        limit = cap // tile + pad
        x, y, n = args
        assert x.numel() >= tile * limit and y.numel() >= limit
        return (x[: tile * limit], y[:limit], n)

    all_ids = view(layout.native, 384)
    mine = view(layout.mine[128], 96)
    chunks = cap // 512
    owner = rank % 4
    histogram[(chunks,)](ids, layout.hist, count, 512, num_warps=4)
    scan_chunks[(384,)](
        layout.hist,
        layout.offset,
        layout.counts,
        chunks,
        triton.next_power_of_2(chunks),
        num_warps=4,
    )
    _range[(1,)](
        layout.counts, layout.table, layout.sizes, mapping, owner, tile, num_warps=4
    )
    _permute[(chunks,)](
        ids,
        layout.offset,
        layout.table,
        all_ids[0],
        mine[0],
        count,
        mapping,
        owner,
        tile,
        512,
        num_warps=4,
    )
    _finish[(384,)](
        layout.counts,
        layout.table,
        *all_ids[:2],
        *mine[:2],
        count,
        mapping,
        owner,
        tile,
        num_warps=4,
    )
    layout.short_all = all_ids
    layout.short_mine = mine
    layout.up_key = "16X256X256" if tile == 16 else "64X128X256"
    layout.down_key = "16X128X128_2STAGE" if tile == 16 else "64X128X384_LOOPN"
