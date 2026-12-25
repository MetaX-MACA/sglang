"""P12. Independently combine the incoming row work, PV rolling
addresses and output sectors. The scratch exchange remains entirely
inside one wave. All CTA row barriers and numerical guards remain live.
"""

from .pd_krhythm31 import body, g, STABLE
from .pd_kqtr31 import transpose
from .pd_kdepart31 import build


def program(c):
    a, o = body(c)
    if c.get("out"):
        e = a.index("bra_smsks PVLrow")
        l, r = [i for i in range(e) if a[i] == "barrier"][-2:]
        assert a[r - 2 : r] == ["arrive gvmcnt(21)", "arrive bsmcnt(0)"]
        a[l + 1 : r - 2] = transpose(a[l + 1 : r - 2], c["out"])
    if c.get("cut"):
        assert not c.get("hop")
        a = build(a, c)
    return a, o


def assembly(c):
    a, o = program(c)
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(a))
