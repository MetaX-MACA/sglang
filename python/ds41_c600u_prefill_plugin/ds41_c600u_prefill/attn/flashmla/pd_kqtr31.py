"""PV output exchange. Convert one 32-head sector at a time.
The first sector releases the low-address calculation registers. The
paired global writes still touch every 16-byte vector exactly once.
The high output sectors use only registers retired by low conversion.
"""

from .pd_ktwist31 import BEST
from .pd_ksplice31 import start, tune, STABLE, g
from collections import Counter
import re


def transpose(v, c):
    n = next(i for i, t in enumerate(v) if t.startswith("sts_st_b64x2 "))
    x = v[:n]
    tail = v[n:]
    assert x[:2] == ["xor_b32 r250, 64, r239", "xor_b32 r251, 64, r240"]
    ldidx = lambda t: t.startswith(
        (
            "add_u32 r245,",
            "shl_add_u32 r224,",
            "add_u32 r225,",
            "add_u32 r226,",
            "add_u32 r227,",
            "smov_b32 md,",
            "ldg_",
        )
    )
    glob = [t for t in x if ldidx(t)]
    a = [t for t in x[2:] if not ldidx(t)]
    assert len(glob) == 15 and glob[-1] == "smov_b32 md, s19"
    assert all(t.startswith("add_u32 ") and "0x8000" in t for t in a[:32])
    assert all(t.startswith("cvt_") for t in a[32:64])
    addr = a[64:]
    assert addr[0].startswith("and_b32 r56,") and len(addr) == 30
    assert not any(re.search(r"\br(?:[0-9]|[12][0-9]|3[01])\b", t) for t in addr)

    def grab(prefix):
        return [t for t in tail if t.startswith(prefix)]

    high, st, rd, wr, vl = [
        grab(x)
        for x in [
            ("pk_", "cvt_", "add_u32 "),
            "sts_st_",
            "lds_b128 ",
            "stg_b128 ",
            "lds_b64_trans",
        ]
    ]
    assert [len(high), len(st), len(rd), len(wr), len(vl)] == [96, 16, 16, 16, 16]
    assert all(t.startswith("pk_") for t in high[:32])
    assert all(t.startswith("add_u32 ") for t in high[32:64])
    assert all(t.startswith("cvt_") for t in high[64:])
    h = [high[i * 16 : 16 * (i + 1)] for i in range(6)]
    # Dependencies H0,H2,H4 -> sector 2 and H1,H3,H5 -> sector 3.
    assert h[0][0].startswith("pk_fma_f32 r64,") and h[1][0].startswith(
        "pk_fma_f32 r96,"
    )
    assert h[2][0].startswith("add_u32 r0,") and h[3][0].startswith("add_u32 r16,")
    assert h[4][0].startswith("cvt_f32tobf16 r0,") and h[5][0].startswith(
        "cvt_f32tobf16 r16,"
    )
    first = c["first"]
    sectors = [first, 1 - first, 2, 3]
    seq = a[:64] if not first else a[16:32] + a[48:64]
    x = seq + addr
    cut = c.get("stride", 3)
    assert 2 <= cut <= 4
    for i, t in reversed(list(enumerate(glob))):
        x.insert(1 + i * cut, t)
    # The first fragment of V2 may replace only the low sector that
    # has already been sent. No movement of Q, QK, or normalization.
    periods = [[] for _ in range(8)]

    def issue(t, n):
        periods[n] += t

    if first:
        issue(a[:16], 0)
        issue(a[32:48], 1)
    schedule = c["timeline"]
    assert len(schedule) == 6 and max(schedule) <= 5
    p, s, b, d, e, f = schedule
    assert p <= b <= e <= 3 and s <= d <= f <= 5
    if first:
        assert min(b, d) >= 2
    for t, slot in zip(h, schedule):
        issue(t, slot)
    # Make V loads visible before restoring their registers. Limit each
    # wait to exactly the number of young non-aliasing V moves.
    lay = c.get("lds", 0)
    parts = [
        [0, 0, 0, 0, 3, 3, 5, 5],
        [0, 0, 0, 0, 0, 0, 8, 8],
        [0, 0, 0, 0, 4, 4, 4, 4],
        [0, 0, 0, 0, 0, 0, 16, 0],
        [0, 0, 0, 0, 0, 4, 8, 4],
        [0, 0, 0, 0, 4, 8, 4, 0],
    ][lay]
    assert sum(parts) == 16
    u = 0
    for i, k in enumerate(sectors):
        r = slice(4 * k, 4 * k + 4)
        for j, part in enumerate((st, rd)):
            w = 2 * i + j
            count = parts[w]
            x += part[r] + periods[w] + vl[u : u + count]
            u += count
            x += [f"arrive bsmcnt({min(count, 8) if c['keep'] else 0})"]
        x += wr[r]
    out = v[:2] + x
    trim = lambda s: Counter(t for t in s if not t.startswith("arrive bsmcnt"))
    assert trim(v) == trim(out)
    assert [t for t in out if ldidx(t)] == glob
    return out


def assembly(c):
    a, o = start(c)
    a = tune(a, o, BEST)
    if c.get("timeline"):
        e = a.index("bra_smsks PVLrow")
        l, r = [i for i in range(e) if a[i] == "barrier"][-2:]
        assert a[r - 2 : r] == ["arrive gvmcnt(21)", "arrive bsmcnt(0)"]
        a[l + 1 : r - 2] = transpose(a[l + 1 : r - 2], c)
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(a))
