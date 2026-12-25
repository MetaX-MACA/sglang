"""P11 probability load priority and early register-only PV issue
for the Q lookahead and row transition, keeping both LDS/GVM streams
in program order. Never consume either group of probabilities too early.
"""

from .pd_vector31 import start, g, STABLE
from .pd_khandoff31 import src, dest
from collections import Counter
import re


def front(a, cut, extra, early, limit, slot):
    init = a.index("mov_b32 r234, r255") + 1
    i = a.index("arrive bsmcnt(4)")
    m = [t for t in a if t.startswith("mma_")]
    assert len(m) == 64 and all(t.startswith("lds_b64 ") for t in a[i - 2 : i])
    loads = [t for t in a[:i] if t.startswith("lds_b64 ")]
    assert len(loads) == 8
    prem = a[:init]
    ops = [t for t in a[init:i] if t not in loads]
    lead = loads[:early]
    tail = loads[early:]
    # Future Q/K addresses and the P/V registers must be disjoint.
    regs = {r for t in lead for r in (dest(t), dest(t) + 1)}
    assert not any(int(j) in regs for t in ops for j in re.findall(r"\br(\d+)\b", t))
    assert all(src(t)[1] in regs for t in m[:32])
    # All four operands of each accumulator remain live before their
    # corresponding transposed load. The latter is not moved earlier.
    assert not any(t.startswith("mma_") for t in a[:i])
    assert 0 <= cut <= 32 and 4 <= early <= 6
    if cut:
        j = min(len(ops), extra)
        seq = prem + lead + ops[:j] + ["arrive bsmcnt(%d)" % (early - 4)]
        for n, t in enumerate(m[:cut]):
            b = slot if n == 0 else limit
            t0 = ops[j : j + b]
            j += len(t0)
            seq += t0 + [t]
        seq += ops[j:] + tail
        k = 0
        for t in a[i + 1 :]:
            if t.startswith("mma_") and k < cut:
                assert t == m[k]
                k += 1
                continue
            seq.append(t)
    else:
        seq = prem + lead + ops + tail + a[i:]
    assert [t for t in seq if t.startswith("mma_")] == m
    for p in ("lds_", "ldg_", "smov_b32 md", "arrive gvm"):
        assert [t for t in a if t.startswith(p)] == [t for t in seq if t.startswith(p)]
    assert Counter(t for t in seq if not t.startswith("arrive bsm")) == Counter(
        t for t in a if not t.startswith("arrive bsm")
    )
    return seq


def assembly(c):
    a, o = start(c)
    e = a.index("bra_smsks PVLrow")
    bs = [j for j in range(e) if a[j] == "barrier"][-9:]
    for k in range(19, 14, -1):
        cfg = c.get("d" + str(k))
        if not cfg:
            continue
        i, j = bs[k - 15] + 1, bs[k - 14]
        a[i:j] = front(a[i:j], *cfg)
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(a))
