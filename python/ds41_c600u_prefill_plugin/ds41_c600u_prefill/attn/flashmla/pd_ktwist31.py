"""P12. Move G2S address, memory issue and/or K preload within a
single score panel, jointly with the measured V and row transition.
All dot products, probability operations, fences and LDS order for K
are unchanged. This is a timing experiment, not the runtime selection.
"""

from .pd_vector31 import start, STABLE, g
from .pd_ksplice31 import tune
from collections import Counter

BEST = dict(
    lead=3,
    pace=2,
    priority=1,
    norm=dict(begin=8, pg=3, perm=32, mix=1, addr=0, move=32),
)


def slide(a, c):
    a = a[:]
    assert a[-3:] == ["arrive gvmcnt(5)", "arrive bsmcnt(0)", "barrier"]
    mm = lambda t: t.startswith("mma_")
    isg = lambda t: t.startswith(
        (
            "shl_add_u32 r224, 10,",
            "add_u32 r225, 0x100,",
            "add_u32 r226, 0x200,",
            "add_u32 r227, 0x300,",
            "ldg_b32 ",
            "ldg_b128 ",
            "smov_b32 md,",
        )
    )
    isk = lambda t: t.startswith("lds_b128 ")
    q = [t for t in a if mm(t)]
    mv = [t for t in a if isg(t)]
    ks = [t for t in a if isk(t)]
    assert len(q) == 64 and len(mv) == 14 and len(ks) == 16
    assert (
        mv[0].startswith("shl_add_u32 r224")
        and mv[4].startswith("ldg_b32")
        and mv[-1] == "smov_b32 md, s19"
    )
    assert all(
        mv[k].startswith("smov_b32") and mv[k + 1].startswith("ldg_b128")
        for k in (5, 7, 9, 11)
    )
    gap = c.get("gap")
    op = c.get("first", 2)
    if gap is None:
        where = []
    elif gap == 0:
        where = [op + v for v in [0, 2, 4, 6, 8, 10, 14, 16, 20, 22, 26, 28, 32, 34]]
    else:
        where = [op + gap * i for i in range(14)]
    if where:
        assert where[-1] <= 63 and where[1] - where[0] >= 1
        # The per-row index read clobbers the old pointer. It can be
        # issued only after the address for the four following loads.
        assert where[4] - where[0] >= 4
    extra = c.get("late", 0)
    entries = []
    out = []
    n = 0
    for t in a:
        if where and isg(t):
            entries.append((where[mv.index(t)], t))
        elif extra and isk(t):
            # Every overwritten K vector is already dead. Move only
            # toward the final fence and retain the 128-bit load order.
            if extra > 0:
                step = min(59, n + extra)
            else:
                step = max(n, 56 + (len(ks) - 1 - ks.index(t)) * extra)
            assert n <= step <= 59
            entries.append((step, t))
        else:
            out.append(t)
        if mm(t):
            n += 1
    ids = [i for i, t in enumerate(out) if mm(t)]
    for pos, t in reversed(sorted(entries, key=lambda x: x[0])):
        out.insert(ids[pos], t)
    assert Counter(a) == Counter(out)
    assert [t for t in out if isg(t)] == mv
    assert [t for t in out if isk(t)] == ks
    assert [t for t in out if not isg(t) and not isk(t)] == [
        t for t in a if not isg(t) and not isk(t)
    ]
    return out


def assembly(c):
    a, o = start(c)
    a = tune(a, o, {**BEST, **c.get("override", {})})
    i = a.index("QKLAsteady:") + 1
    for k in range(6):
        j = a.index("barrier", i) + 1
        if k % 2 == c.get("odd", k % 2):
            a[i:j] = slide(a[i:j], c)
        i = j
    assert a[i] == "sadd_co_i32 s18, -1, s18"
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(a))
