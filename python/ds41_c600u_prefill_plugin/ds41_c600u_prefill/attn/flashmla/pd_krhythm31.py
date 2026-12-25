"""640-wide PV. Extend the two-address schedule to PV0. Select
the first depth of PV0 or the internal PV loop independently. Keep
the score dot-products, all group fences and LDS issue order unchanged.
"""

from .pd_kstride31 import weave, four
from .pd_ktwist31 import BEST, slide as qk
from .pd_ksplice31 import start, tune, g, STABLE
from .pd_khop31 import slide
from .pd_khandoff31 import dest, src
from collections import Counter
import re

ROLL = {16: (24, 12, 2), 17: (8, 3, 2), 18: (8, 3, 2), 19: (8, 3, 2), 20: (8, 3, 2)}


def early(a, c, first):
    i = a.index("arrive bsmcnt(4)")
    v = a[:i]
    lead = [t for t in v if t.startswith("lds_b64 ")]
    assert len(lead) == 8
    if first:
        base = v[:1] + [
            "mov_b32 r234, r255",
            "shl_b64 r124, 0, 0",
            "shl_b64 r126, 0, 0",
        ]
        assert base[0] == "smov_b32 s18, 2"
        assert v[1:3] == ["xor_b32 r250, 64, r235", "xor_b32 r251, 64, r236"]
        assert v[4:10] == [
            "add_u32 r245, 0x80, r245",
            "shl_add_u32 r224, 10, r247, r246",
            "add_u32 r225, 0x100, r224",
            "add_u32 r226, 0x200, r224",
            "add_u32 r227, 0x300, r224",
            "ldg_b32 r247, s44, r245, 0x80",
        ]
        assert v[23:31] == lead and len(v) == 33 and v[-2:] == base[2:]
        # Exactly the four original sector offsets. Issue the two base
        # offsets, reuse each retired register only after its load.
        u = (
            four(
                [
                    v[4],
                    "shl_add_u32 r250, 10, r247, r246",
                    "add_u32 r251, 0x100, r250",
                    "snop 2",
                    v[9],
                ],
                2,
                42,
                False,
            )
            + v[1:3]
        )
        assert [t.split(", r")[0] for t in v if t.startswith("ldg_b128")] == [
            t.split(", r")[0] for t in u if t.startswith("ldg_b128")
        ]
    else:
        k = v.index(lead[0])
        base = v[:k]
        assert (
            base in ([], ["mov_b32 r234, r255"])
            and v[k : k + 8] == lead
            and i == 28 + k
        )
        u = v[8 + k :]
    take, gap, pace, arr = c
    assert 0 <= take <= 32 and pace > 0 and 0 <= arr <= 4
    m = [t for t in a[i + 1 :] if t.startswith("mma_")]
    assert len(m) == 64 and {src(t)[1] for t in m[:32]} == {dest(t) for t in lead[:4]}
    regs = {dest(t) for t in lead}
    used = (
        regs
        | {r + 1 for r in regs}
        | {r + j for t in m for r in [src(t)[0]] for j in (0, 1)}
    )
    assert all(not (used & {int(q) for q in re.findall(r"\br(\d+)\b", t)}) for t in u)
    ret = base + lead + u[:gap] + [f"arrive bsmcnt({arr})"]
    rem = u[gap:]
    for t in m[:take]:
        ret += rem[:pace] + [t]
        rem = rem[pace:]
    ret += rem
    issued = 0
    for t in a[i + 1 :]:
        if issued < take and t.startswith("mma_"):
            assert m[issued] == t
            issued += 1
        else:
            ret.append(t)
    for p in ("mma_", "lds_", "smov_b32 md", "ldg_b32 ", "arrive gvmcnt"):
        assert [t for t in ret if t.startswith(p)] == [t for t in a if t.startswith(p)]
    if not first and arr == 4:
        assert Counter(a) == Counter(ret)
    return ret


def body(c):
    a, o = start(c)
    b = BEST.copy()
    if c.get("mid"):
        del b["lead"]
    a = tune(a, o, b)
    if c.get("roll", 1):
        e = a.index("bra_smsks PVLrow")
        bs = [j for j in range(e) if a[j] == "barrier"][-9:]
        for k in range(20, 15, -1):
            x, y = bs[k - 15] + 1, bs[k - 14]
            a[x:y] = weave(a[x:y], k, ROLL[k])
    if c.get("q"):
        i = a.index("QKLAsteady:") + 1
        for _ in range(6):
            j = a.index("barrier", i) + 1
            a[i:j] = qk(a[i:j], c["q"])
            i = j
    if c.get("mid"):
        i = a.index("PVLAsteady:") + 1
        for _ in range(6):
            j = a.index("barrier", i) + 1
            u = early(a[i:j], c["mid"], False)
            a[i:j] = u
            i += len(u)
        assert a[i] == "sadd_co_i32 s18, -1, s18"
    if c.get("first"):
        i = a.index("PVLrow:") + 1
        j = a.index("PVLAsteady:")
        a[i:j] = early(a[i:j], c["first"], True)
    if c.get("hop"):
        n, s = c["hop"]
        a = slide(a, dict(cut=n, math=s))
    return a, o


def assembly(c):
    a, o = body(c)
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(a))
