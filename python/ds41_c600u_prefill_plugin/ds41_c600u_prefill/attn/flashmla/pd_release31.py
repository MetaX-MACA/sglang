"""Release the KV ring earlier on the last PV transition.

At this point the only remaining operations touch wave-private O scratch and
the row's output address. The next-row QK waves can start immediately.
"""

from collections import Counter
from .pd_cross31 import start, fold_q, crossing, STABLE, g


def release(a, c):
    e = a.index("bra_smsks PVLrow")
    j = e - 6
    assert a[j : j + 3] == g.back(21)
    hi = max(k for k in range(j) if a[k] == "barrier")
    tail = a[hi + 1 : j]
    before = tail[:]
    n = c.get("point", 0)
    assert n in (0, 1, 2, 3)
    waits = [i for i, t in enumerate(tail) if t == "arrive bsmcnt(0)"][-4:]
    if n == 0:
        # All old values of r208:223 were consumed by quarter 1.
        left = waits[1] - 4
        assert tail[left].startswith("lds_b64_trans_4x16 r216,")
        mv = tail[left : waits[1]]
        assert len(mv) == 4
        del tail[left : waits[1]]
        k = waits[0] - 4 if c.get("mix", False) else waits[0]
        assert tail[k - 1].startswith(("lds_b64_trans", "sts_st_"))
        tail[k:k] = mv
    target = [i for i, t in enumerate(tail) if t == "arrive bsmcnt(0)"][-4 + n]
    assert tail[target] == "arrive bsmcnt(0)"
    assert sum(t.startswith("lds_b64_trans") for t in tail[:target]) == 16
    late = tail[target + 1 :]
    assert all(
        t.startswith(("stg_b128 s2,", "sts_st_b64x2 ", "lds_b128 ", "arrive bsmcnt(0)"))
        for t in late
    )
    assert all(", r46, " in t for t in late if t.startswith("lds_b128"))
    assert all(
        t.split()[1][:-1] in ("r48", "r49", "r50", "r51")
        for t in late
        if t.startswith("sts_st_")
    )
    num = sum(t.startswith("stg_b128") for t in late)
    assert num in [4, 8] and Counter(tail) == Counter(before)
    # To release slot 0, C21's gather must be complete. Leave room only
    # for the C22 read transactions and the already issued output stores.
    part = tail[:target] + g.back(21 - num) + late
    return a[: hi + 1] + part + a[j + 3 :]


def assembly(c):
    a, o = start(c)
    if c.get("fold"):
        a = fold_q(a, c)
    if c.get("cross"):
        a = crossing(a, c)
    if c.get("point") is not None:
        a = release(a, c)
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(a))


def population(family):
    if family == "probe":
        return [
            dict(grid=28, point=p, cross=x, stop=0, mix=m)
            for x in [False, True]
            for p, m in [
                (None, False),
                (0, False),
                (0, True),
                (1, False),
                (2, False),
                (3, False),
            ]
        ]
    if family == "scan":
        return [
            dict(
                grid=28,
                point=p,
                mix=m,
                cross=x,
                stop=t,
                fold=f,
                args=dict(lead=i, gap=j),
            )
            for f in [False, True]
            for x, t in [(False, 0), (True, 0), (True, 8), (True, 16)]
            for p, m in [(0, False), (0, True), (1, False)]
            for i, j in [(10, 0), (4, 6), (0, 0), (8, 8), (12, 4), (14, 2)]
        ]
    raise KeyError(family)


if __name__ == "__main__":
    for c in population("probe"):
        print(c, len(assembly(c)))
