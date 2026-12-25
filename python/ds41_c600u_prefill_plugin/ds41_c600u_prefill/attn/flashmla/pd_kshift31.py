"""SWA128. Stage V1 while the final products of this row retire.
Only registers 200,201 are used for the two temporary LDS bases once
the stats address is complete. Never change the 128 consecutive indices.
"""

from .pd_kswing31 import earlier, sw, start, tune, BEST, STABLE, g, build
from .pd_kqtr31 import transpose
from collections import Counter
import re


def overlap(v, c):
    assert len(v) == 231
    assert (
        v[-2:] == g.back(0)[:2]
        and v[132] == "arrive bsmcnt(4)"
        and v[201] == "arrive bsmcnt(0)"
    )
    assert v[210:213] == ["xor_b32 r250, 64, r237", "xor_b32 r251, 64, r238", "snop 5"]
    assert (
        v[190].startswith("lds_b64_trans_4x16 r158,")
        and v[191] == "cmp_eq_u32 s54, 0, r249"
    )
    assert all(t.startswith("lds_b64_trans_4x16 ") for t in v[213:229])
    assert not any(re.search(r"\br(?:16\d|17\d|18\d|19[01])\b", t) for t in v[:210])
    assert not any(re.search(r"\br20[01]\b", t) for t in v[21:210])
    # Shift ONLY the younger V1 loads. The stats and their permutations
    # retire by the same original waits. V0 remains on r250/251.
    start, gap = c["v1"]
    assert start >= 133 and 0 <= gap <= 4
    orig = v[:210]
    begin = c.get("begin", 35)
    assert 29 <= begin < 110
    conv = lambda r: 200 + r - 250 if r in (250, 251) else r
    addr = g.rename(v[210:212], conv)
    reads = g.rename(v[213:229], conv)
    for j, t in reversed(list(enumerate(reads))):
        orig.insert(min(start + gap * j, 191), t)
    for k in [1, 0]:
        orig.insert(begin + 2 * k, addr[k])
    ret = orig + v[-2:]
    assert [t for t in v if t.startswith(("mma_", "arrive ", "ldg_", "stg_"))] == [
        t for t in ret if t.startswith(("mma_", "arrive ", "ldg_", "stg_"))
    ]
    assert len(ret) == len(v) - 1
    return ret


def sectors(v, c):
    # The 640 version advances the index after this drain and fetches
    # a new page slot. SWA has already produced the final affine
    # address. Non-emitting markers let both use the same scheduling
    # routine. Neither marker may survive assembly generation.
    assert v[:3] == [
        "xor_b32 r250, 64, r239",
        "xor_b32 r251, 64, r240",
        "shl_add_u32 r224, 10, r248, r246",
    ]
    assert not any(t.startswith("ldg_b32") or t.startswith("add_u32 r245") for t in v)
    p = "add_u32 r245, SKIP"
    q = "ldg_b32 SKIP"
    u = v[:2] + [p] + v[2:6] + [q] + v[6:]
    x = transpose(u, c)
    x.remove(p)
    x.remove(q)
    same = lambda t: Counter(z for z in t if not z.startswith("arrive bsmcnt"))
    assert same(x) == same(v) and not any("SKIP" in t for t in x)
    return x


def assembly(c):
    a = sw(c)
    _, o = start(c)
    a = tune(a, o, dict(norm=BEST["norm"]))
    e = a.index("bra_smsks PVLrow")
    f, m, l = [i for i in range(e) if a[i] == "barrier"][-3:]
    if "out" in c:
        a[m + 1 : l - 2] = sectors(a[m + 1 : l - 2], c["out"])
    if "v1" in c:
        a[f + 1 : m] = overlap(a[f + 1 : m], c)
    e = a.index("bra_smsks QKLrow")
    f, m, l = [i for i in range(e) if a[i] == "barrier"][-3:]
    if c.get("q", 1):
        a[f + 1 : m] = earlier(a[f + 1 : m], 5, "QK", 3)
        a[m + 1 : l] = earlier(a[m + 1 : l], 6, "QK", 1)
    if c.get("cut", 5):
        a = build(a, dict(cut=c.get("cut", 5), lean=1))
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(a))
