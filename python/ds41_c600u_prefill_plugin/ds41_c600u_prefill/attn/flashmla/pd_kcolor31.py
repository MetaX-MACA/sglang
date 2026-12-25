"""P12 controlled layout experiment. The clocked loop bodies, computed
row addresses, memory order and resource counts remain identical. Separate
startup prefixes permit independent alignment of the two resident roles.
"""

from .pd_kreserve31 import BASE, program, shift, g, STABLE


def assembly(c):
    a, _ = program(BASE[c["preset"]])
    if c.get("place"):
        a = shift(a, c)
    r = a.index("bra_smskz PVLrow") + 1
    p = a.index("PVLrow:")
    u = a.index("QKLrow:")
    assert a[r:u] == ["snop 0"] * 10 and a[p - 1] == "endk"
    assert 0 <= c.get("left", 0) <= 160 and 0 <= c.get("right", 0) <= 160
    # The PV-only prefix is unreachable. The QK prefix executes only
    # once per workgroup, before entering the persistent row loop.
    b = (
        a[:u]
        + ["snop 0"] * c.get("left", 0)
        + a[u:p]
        + ["snop 0"] * c.get("right", 0)
        + a[p:]
    )
    assert (
        a[u:p] == b[b.index("QKLrow:") : b.index("QKLrow:") + p - u]
        and a[p:] == b[b.index("PVLrow:") :]
    )
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(b))
