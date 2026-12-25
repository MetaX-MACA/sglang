"""Walk the full suffix of many equal-length first-chunk requests in one launch.

All positions are CP-local. Each original request begins with one short
packet of exactly 16 rows. Process those separately. No data permutation,
padding of query rows or duplicate computation for the main loop.
"""

import re
from .pd_short31 import program, g, STABLE

STEPS = (64, 128, 256, 512, 1024, 2048)


def itinerary(span, n, skip=16, grid=28):
    assert span in STEPS and span - skip >= grid and n % span == 0 and n <= 2048
    paths = []
    for i in range(grid):
        k = i + skip
        chain = []
        while k < n:
            assert k % span >= skip
            chain.append(k)
            k += grid + skip * (((k & (span - 1)) + grid) >> (span.bit_length() - 1))
        paths.append(chain)
    actual = sorted(sum(paths, []))
    assert actual == [j for j in range(n) if j % span >= skip]
    assert max(map(len, paths)) - min(map(len, paths)) <= 1
    return paths


def schedule(a, span, skip=16, grid=28, keys=128):
    assert (
        span in STEPS and span - skip >= grid and skip % 16 == 0 and keys in (128, 640)
    )
    # QK and PV both have a free uniform register s38 during the entire
    # loop. Data-independent row numbers are uniform even across workgroups'
    # two roles. The pointer clamp remains active at the tail.
    assert not any(re.search(r"\bs38\b", s) for s in a)
    init = [f"sadd_co_u32 s4, {skip}, s4"]
    change = [
        f"sand_b32 s38, {span - 1:#x}, s4",
        f"sadd_co_u32 s38, {grid}, s38",
        f"sshr_b32 s38, {span.bit_length() - 1}, s38",
        f"sshl_b32 s38, {skip.bit_length() - 1}, s38",
        f"sadd_co_u32 s38, {grid}, s38",
        "snop 5",
        "mov_b32 r253, s38",
        "add_u32 r252, s38, r252",
    ]
    assert skip & (skip - 1) == 0
    write = f"sadd_co_u32 s4, {grid}, s4"
    stride = keys * 4
    last = stride - 128
    setstep = f"add_u32 r252, {grid}, r252"
    ix = f"add_u32 r253, {grid * stride - last:#x}, r245"
    q = f"add_u32 r252, {grid * 65536:#x}, r247"
    replace = {
        write: ["sadd_co_u32 s4, s38, s4"],
        setstep: change,
        ix: ["shl_add_u32 r252, 16, r253, r247"],
        q: [
            f"mul_u32 r253, {stride:#x}, r253",
            "snop 4",
            "add_u32 r253, r253, r245",
            f"add_u32 r253, {(1 << 32) - last:#x}, r253",
        ],
    }
    for s in replace:
        assert a.count(s) == 2, (s, a.count(s))
    for start, end in [
        ("QKLrow:", "bra_smsks QKLrow"),
        ("PVLrow:", "bra_smsks PVLrow"),
    ]:
        pos = a.index(start)
        stop = a.index(end, pos)
        ins = [
            a.index(v, pos, stop)
            for v in (
                setstep,
                "cmp_gt_u32 s36, s5, r252",
                ix,
                q,
                "csel_b32 r245, r253, r245, s36",
                "csel_b32 r247, r252, r247, s36",
                write,
            )
        ]
        assert sorted(ins) == ins
    return init + sum((replace.get(t, [t]) for t in a), [])


def assembly(span):
    a = schedule(program(dict(grid=28, stores=16)), span)
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(a))


if __name__ == "__main__":
    for b in STEPS:
        for n in range(b, 2049, b):
            itinerary(b, n)
        print(b, len(assembly(b)))
