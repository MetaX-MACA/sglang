"""Independent loop periods for QK and PV. Only QK rotates scalar descriptors."""

from .pd_vector31 import g, start, STABLE
import re


def unfold(block, trip):
    # Simulate the new pointer transfers and recover the exact old dataflow.
    S = {j: j for j in range(20, 32)}
    V = {j: j for j in range(232, 235)}
    out = []
    for _ in range(trip):
        for t in block:
            m = re.fullmatch("smov_b(32|64) s([0-9]+), s([0-9]+)", t)
            if m:
                dst, src = map(int, m.groups()[1:])
                for j in range(int(m[1]) // 32):
                    S[dst + j] = S[src + j]
                continue
            m = re.fullmatch("mov_b32 r([0-9]+), r([0-9]+)", t)
            if m:
                dst, src = map(int, m.groups())
                V[dst] = V[src]
                continue
            m = re.fullmatch("smov_b32 md, s([0-9]+)", t)
            if m and int(m[1]) != 19:
                t = "smov_b32 md, s" + str(S[int(m[1])])
            if t.startswith(("lds_b128 ", "xor_b32 ")):
                t = re.sub(r"r(23[234])\b", lambda m: "r" + str(V[int(m[1])]), t)
            out.append(t)
    assert all(S[k] == k for k in range(20, 32)) and all(
        V[k] == k for k in (232, 233, 234)
    )
    return out


def fold_q(a, c):
    lo = a.index("QKLAsteady:") + 1
    hi = a.index("sadd_co_i32 s18, -1, s18", lo)
    seq = a[lo:hi]
    assert seq.count("barrier") == 6
    assert not any(re.search(r"\b(r250|s34|s35|s36|s37)\b", t) for t in seq)
    j = seq.index("barrier") + 1
    end = seq.index("barrier", j) + 1
    u, v = seq[:j], seq[j:end]
    unit = c.get("unit", 2)

    def mv(dst, src):
        return [f"smov_b{unit * 32} s{dst + j}, s{src + j}" for j in range(0, 4, unit)]

    # After the two steps, the next K readers need slot 0,1 instead of
    # 1,2. The G2S writers need 2,0 instead of 0,1. Every 3 pairs reset.
    early = ["mov_b32 r250, r232", "mov_b32 r232, r234"] + mv(34, 20) + mv(20, 28)
    late = mv(28, 24) + mv(24, 34)
    k = c.get("gap", 1)
    n = c.get("place", 0)
    for x, pack in ((u, early), (v, late)):
        p = x.index("smov_b32 md, s19") + 1 + n
        for i, t in enumerate(pack):
            assert p < len(x) - 3
            x.insert(p, t)
            p += k + 1
    v[-3:-3] = ["mov_b32 r234, r233", "mov_b32 r233, r250"]
    now = u + v
    assert unfold(now, 6) == seq * 2
    pos = a.index("QKLrow:") + 1
    assert a[pos] == "smov_b32 s18, 2"
    a[pos] = "smov_b32 s18, 6"
    a[lo:hi] = now
    return a


def assembly(c):
    a, o = start(c)
    if c.get("fold", True):
        a = fold_q(a, c)
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(a))


def population(family):
    if family == "probe":
        return [
            dict(grid=m, fold=f, gap=2, unit=2) for m in (28, 56) for f in (False, True)
        ]
    if family == "timing":
        return [
            dict(grid=28, gap=k, place=p, unit=r, args=dict(lead=i, gap=h))
            for k, p, r in [(1, 0, 2), (3, 0, 2), (2, 8, 2), (2, 0, 1)]
            for i in (0, 4, 8, 10, 12, 14)
            for h in (0, 4, 8, 12, 16, 20)
        ]
    raise KeyError(family)
