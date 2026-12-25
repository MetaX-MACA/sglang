"""Use the first completed probability columns before their peers.
Each old V pair is dead before the transposed read into it. The two
depth slices retain exactly the same order for every accumulator.
"""

from .pd_vector31 import start, STABLE, g
from .pd_khandoff31 import dest, src, order
from .pd_kpriority31 import front
from collections import Counter


def skew(a, c):
    i = a.index("arrive bsmcnt(4)")
    j = a.index("arrive bsmcnt(8)")
    loads = [t for t in a[:i] if t.startswith("lds_b64 ")]
    assert len(loads) == 8
    u = a.index(loads[0])
    assert a[u : u + 8] == loads
    op = a[u + 8 : i]
    assert len(op) == 20 and all(
        t.startswith(("add_", "xor_", "shl_", "smov_", "snop", "ldg_")) for t in op
    )
    m = [t for t in a[i + 1 : j] if t.startswith("mma_")]
    v = [t for t in a[i + 1 : j] if t.startswith("lds_")]
    assert len(m) == 32 and len(v) == 8
    ids = [dest(t) for t in loads]
    assert [src(t)[1] for t in m] == ids[:4] * 8
    assert [src(t)[0] for t in m] == [dest(t) for t in v for _ in range(4)]
    w = c["lanes"]
    n = c["block"]
    lead = c["start"]
    step = c["pace"]
    out = a[: u + 8] + op[:lead]
    rest = op[lead:]
    assert 1 <= w <= 4 and 1 <= n <= 8
    # Order P operands by column for n output tiles. Keep V loads in order.
    seen = 0
    for lo in range(0, 4, w):
        cols = range(lo, min(lo + w, 4))
        out += ["arrive bsmcnt(%d)" % (8 - cols.stop)]
        for r in range(n):
            for d in cols:
                if rest:
                    out += rest[:step]
                    rest = rest[step:]
                out.append(m[4 * r + d])
                seen += 1
                if seen == c.get("flush", 99):
                    out += rest
                    rest = []
            if cols.stop == 4:
                out += rest
                rest = []
                out.append(v[r])
    for r in range(n, 8):
        out += m[r * 4 : r * 4 + 4] + [v[r]]
    out += a[j:]
    for p in ("ldg_", "lds_", "smov_"):
        assert [t for t in a if t.startswith(p)] == [t for t in out if t.startswith(p)]
    trim = lambda t: Counter(x for x in t if not x.startswith("arrive bsm"))
    assert trim(a) == trim(out) and order(out) == order(a)
    return out


def assembly(c):
    a, o = start(c)
    if c.get("priority"):
        e = a.index("bra_smsks PVLrow")
        bs = [j for j in range(e) if a[j] == "barrier"][-9:]
        i, j = bs[2] + 1, bs[3]
        a[i:j] = front(a[i:j], 0, 0, 6, 1, 0)
    i = a.index("PVLAsteady:") + 1
    j = a.index("sadd_co_i32 s18, -1, s18", i)
    out = []
    for k in range(3, 9):
        t = g.flex(k, dict(o, early=8, group=1))
        assert t == a[i : i + len(t)]
        out += skew(t, c)
        i += len(t)
    assert i == j
    a[a.index("PVLAsteady:") + 1 : j] = out
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(a))
