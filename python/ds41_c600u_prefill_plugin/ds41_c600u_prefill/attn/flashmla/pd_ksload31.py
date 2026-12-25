"""Issue part of the next Q fetch earlier, leveraging both MMA roles.
Keep the V4 byte layout, head mapping and G2S destinations unchanged.
"""

from .pd_short31 import program, STABLE, g, forward
from .pd_vector31 import start


def assembly(c):
    base = dict(grid=28, stores=16)
    a = program(base)
    src, o = start(base)
    for role in ("QK", "PV"):
        pv = role == "PV"
        i = a.index(role + "Lrow:") + 1
        j = a.index("barrier", i)
        ahead = forward(src, o, pv)
        if pv:
            # P reads to r228..233 and r242 are disjoint from the prologue.
            q = g.avaddr(2, o) + g.pvdepth(2, dict(o, early=c["early"]), ahead)
        else:
            cut = min(len(ahead), c["cut"])
            q = g.remap(3, o)[0][:1] + ahead[:cut] + g.weave(g.wq(2, o), ahead[cut:], 1)
        a[i:j] = q + g.back(0)[:-1]
        if c.get("addr"):
            end = a.index("bra_smsks " + role + "Lrow")
            taps = [k for k in range(i, end) if a[k] == "ldg_b32 r248, s44, r245, 0x0"]
            assert len(taps) == 4
            for k in taps[1:]:
                a[k] = "add_u32 r248, 32, r248"
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(a))
