"""C600-U SWA128. Issue the next K2,K3 transfers within the shadow
of value normalization. Every original GVM barrier, active index and
MMA order is preserved. No read of the next request across CP padding.
"""

from .pd_kfinish31 import sw
from .pd_ktwist31 import BEST
from .pd_ksplice31 import start, tune, STABLE, g
from .pd_kdepart31 import build
from collections import Counter
import re


def earlier(x, d, r, s):
    base = 196 if d == 5 and r == "PV" else 224
    grp = [f"add_u32 r245, 0x80, r245"] if d == 5 else []
    grp += [f"shl_add_u32 r{base}, 10, r248, r246"]
    grp += [f"add_u32 r{base + k}, {k * 256:#x}, r{base}" for k in range(1, 4)]
    if d == 5:
        grp += ["add_u32 r248, 32, r248"]
    for i in range(4):
        grp.extend(
            [
                g.setmd(2 if d == 5 else 0, i),
                f"ldg_b128 r0, s42, r{base + i}, 0x0 ret0_en bsm",
            ]
        )
    grp += ["smov_b32 md, s19"]
    assert [t for t in x if t in grp] == grp, ([t for t in grp if t not in x], d, r)
    body = [t for t in x if t not in grp]
    anchor = body.index("arrive gvmcnt(4)") + 1 if d == 5 else 1
    limit = anchor + (len(grp) - 1) * s
    assert limit < len(body) - 2
    for reg in [*range(base, base + 4), 245, 248]:
        assert not any(re.search(r"\br%d\b" % reg, t) for t in body[: limit + 1]), (
            reg,
            d,
            r,
        )
    ret = body[:]
    for i in reversed(range(len(grp))):
        ret.insert(anchor + i * s, grp[i])
    assert Counter(ret) == Counter(x)
    for prefix in ("mma_", "ldg_", "stg_", "lds_", "arrive", "smov_b32 md"):
        assert [t for t in ret if t.startswith(prefix)] == [
            t for t in x if t.startswith(prefix)
        ]
    return ret


def assembly(c):
    a = sw(c)
    _, o = start(c)
    if c.get("norm"):
        a = tune(a, o, dict(norm=BEST["norm"]))
    for r in ["QK", "PV"]:
        e = a.index("bra_smsks " + r + "Lrow")
        first, mid, last = [j for j in range(e) if a[j] == "barrier"][-3:]
        for d, i, j in ((5, first, mid), (6, mid, last)):
            key = r + str(d)
            if c.get(key):
                a[i + 1 : j] = earlier(a[i + 1 : j], d, r, c[key])
    if c.get("cut"):
        a = build(a, c)
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(a))
