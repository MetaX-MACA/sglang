"""Advance P reads during next-Q gather transitions. Use two rolling
address registers instead of the four occupied by the high P fragments.
All global instructions retain a zero immediate and all MMA, GVM,
BSM load/wait and store orders are checked before assembly.
"""

from .pd_ktwist31 import BEST
from .pd_ksplice31 import tune, start, STABLE, g
from .pd_khandoff31 import src, dest
import re

setbase = "smov_b32 md, s19"


def four(head, s, ps, q):
    seq = head[:]

    def read(i, where):
        return [
            g.setmd(s, i),
            "snop 0",
            f"ldg_b128 r0, s{ps}, r{where}, 0x0 ret0_en bsm",
        ]

    inc = "0x80" if q else "0x200"
    for j in range(4):
        reg = 250 + (j & 1)
        t = read(j, reg)
        if j >= 1 and j <= 2:
            t[1] = "add_u32 r%d, %s, r%d" % (501 - reg, inc, 501 - reg)
        seq += t
    return seq + [setbase]


def gv(a, k):
    base = a[:2]
    assert all(t.startswith("xor_b32 r25") for t in base)
    assert a.count("mov_b32 r234, r255") == 1
    if k == 16:
        # Four KV19 loads to slot 1. PV still consumes V14.
        u = four(
            ["shl_add_u32 r250, 10, r247, r246", "add_u32 r251, 0x100, r250", "snop 2"],
            1,
            42,
            False,
        )
        x = a.index("and_b32 r247, 60, r255")
        y = a.index("ldg_b32 r248, s44, r245, 0x0") + 1
        z = g.rename(a[x:y], lambda r: {255: 234, 252: 250, 253: 251}.get(r, r))
        u += z
        # Three Q panels. The first offset wraps back to 0x8000.
        u += [
            "and_b32 r250, 4, r249",
            "shl_add_u32 r250, 7, r250, r247",
            "add_u32 r251, 0x81c0, r250",
            "add_u32 r250, 0x8000, r250",
            "snop 4",
            "smov_b32 md, s14",
            "snop 0",
            "ldg_b128 r0, s40, r251, 0x0 ret0_en bsm",
            "smov_b32 md, s15",
            "add_u32 r251, 0x40, r250",
            "ldg_b128 r0, s40, r250, 0x0 ret0_en bsm",
            "smov_b32 md, s16",
            "snop 0",
            "ldg_b128 r0, s40, r251, 0x0 ret0_en bsm",
            setbase,
        ]
    elif k == 17:
        u = four(
            [
                "and_b32 r250, 4, r249",
                "shl_add_u32 r250, 7, r250, r247",
                "add_u32 r251, 0x8100, r250",
                "add_u32 r250, 0x80c0, r250",
                "snop 4",
            ],
            2,
            40,
            True,
        )
    else:
        ix = [t for t in a if t.startswith("ldg_b32 ")]
        assert len(ix) == 1 + (k == 20)
        u = four(
            [
                "add_u32 r245, 0x80, r245",
                "shl_add_u32 r250, 10, r248, r246",
                "add_u32 r251, 0x100, r250",
                "snop 2",
            ]
            + ix,
            k - 18,
            42,
            False,
        )

    # Check the two rolling-address deltas against the original distinct
    # immediate-free address arithmetic. The suffix uses V read addresses.
    def proof(seq):
        bank = {245: 0, 246: 0, 247: 0, 248: 0}
        cur = -1
        out = []
        for t in seq:
            if t.startswith("smov_b32 md,"):
                cur = int(t.rsplit("s", 1)[1])
            if t.startswith(("shl_add_u32 ", "add_u32 ")):
                reg = dest(t)
                if reg in [224, 225, 226, 227, 250, 251]:
                    ins = t.split(", ")
                    if t.startswith("shl_add_u32 "):
                        bank[reg] = 0
                    else:
                        bank[reg] = bank[int(ins[2][1:])] + int(ins[1], 0)
            if t.startswith("ldg_b128 "):
                x = t.split(", ")
                out.append((cur, x[1], bank[int(x[2][1:])]))
        return out

    assert proof(a) == proof(u), (k, proof(a), proof(u))
    return u + base


def weave(a, k, c):
    i = a.index("arrive bsmcnt(4)")
    lead = [t for t in a[:i] if t.startswith("lds_b64 ")]
    assert len(lead) == 8
    u = gv(a[:i], k)
    b = a[i + 1 :]
    take, gap, pace = c
    assert 0 <= take <= 32 and pace >= 1
    ms = [t for t in b if t.startswith("mma_")]
    assert len(ms) == 64
    regs = {dest(t) for t in lead}
    assert all(src(t)[1] in regs for t in ms)
    assert {src(t)[1] for t in ms[:32]} == {dest(t) for t in lead[:4]}
    used = (
        regs
        | {r + 1 for r in regs}
        | {r + j for t in ms for r in [src(t)[0]] for j in (0, 1)}
    )
    assert all(not (used & {int(q) for q in re.findall(r"\br(\d+)\b", t)}) for t in u)
    out = ["mov_b32 r234, r255"] + lead + u[:gap] + [a[i]]
    extra = u[gap:]
    for t in ms[:take]:
        out += extra[:pace] + [t]
        extra = extra[pace:]
    out += extra
    passed = 0
    for t in b:
        if t.startswith("mma_") and passed < take:
            assert t == ms[passed]
            passed += 1
        else:
            out.append(t)
    for p in ["mma_", "lds_", "arrive ", "smov_b32 md,", "ldg_b32 "]:
        assert [t for t in out if t.startswith(p)] == [t for t in a if t.startswith(p)]
    return out


def assembly(c):
    a, o = start(c)
    a = tune(a, o, BEST)
    e = a.index("bra_smsks PVLrow")
    bs = [j for j in range(e) if a[j] == "barrier"][-9:]
    for k in range(20, 15, -1):
        cfg = c.get("d" + str(k))
        if not cfg:
            continue
        i, j = bs[k - 15] + 1, bs[k - 14]
        a[i:j] = weave(a[i:j], k, cfg)
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(a))
