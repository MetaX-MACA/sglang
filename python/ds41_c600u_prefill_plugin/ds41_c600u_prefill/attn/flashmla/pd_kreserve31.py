"""P12. Use the free end of the V ring in PV18 to form the
eight stats addresses and later output bases in advance. Only scalar
and per-lane address arithmetic moves. No vector load or memory fence
is permitted to cross an earlier barrier or its original memory peer.
"""

from .pd_kmerge31 import program, g, STABLE
import re

BASE = {
    "t": {
        "grid": 28,
        "q": {"gap": 1, "first": 38, "late": 3},
        "first": [20, 10, 1, 4],
        "hop": [16, 1],
        "out": {
            "timeline": [0, 1, 2, 3, 3, 4],
            "first": 1,
            "lds": 1,
            "keep": 1,
            "stride": 3,
        },
    },
    "m": {
        "grid": 28,
        "q": {"gap": 1, "first": 38, "late": 3},
        "first": [4, 3, 1, 4],
        "hop": [16, 1],
        "out": {
            "timeline": [0, 1, 2, 3, 3, 4],
            "first": 1,
            "lds": 1,
            "keep": 1,
            "stride": 3,
        },
    },
    "n": {
        "grid": 28,
        "q": {"gap": 1, "first": 38, "late": 3},
        "first": [12, 0, 1, 4],
        "hop": [28, 0],
        "out": {
            "timeline": [0, 1, 2, 3, 3, 4],
            "first": 1,
            "lds": 1,
            "keep": 1,
            "stride": 3,
        },
    },
    "u": {
        "grid": 28,
        "out": {
            "timeline": [0, 1, 2, 3, 3, 4],
            "first": 1,
            "lds": 1,
            "keep": 1,
            "stride": 3,
        },
        "hop": [16, 1],
    },
}


def shift(a, c):
    e = a.index("bra_smsks PVLrow")
    m, i, j, k = [x for x in range(e) if a[x] == "barrier"][-4:]
    old = a[m + 1 : k]
    d20, d21, d22 = a[m + 1 : i], a[i + 1 : j], a[j + 1 : k]
    assert [len(d20), len(d21), len(d22)] == [115, 212, 281]
    assert d20[0] == d21[2] == "mov_b32 r234, r255"
    assert d20[-3] == "mov_b32 r255, r234"
    assert not any(re.search(r"\b(r19[2-9]|r2[01]\d|r22[0-3]|s4)\b", t) for t in d20)
    # r160:191 is the sole last V panel. No V read in [192,224)
    # until the output exchange has ended two barriers later.
    assert all(int(t.split(", ")[1][1:]) < 160 for t in d20 if t.startswith("mma_"))
    head = d21[11:21]
    stats = d21[29:32]
    assert head[0] == "and_b32 r200, 63, r234"
    assert head[-1] == "shl_b32 r207, 2, r201"
    assert stats[-1] == "add_u32 r194, 0xc0, r207"
    assert all(t.startswith("lds_b64 ") for t in d21[21:29])
    rest = d21[:11] + d21[21:29] + d21[32:]
    assert not any(re.search(r"\b(r195|r200|r201|r202|r204|r205)\b", t) for t in rest)
    assert all(int(t.split(", ")[1][1:]) < 192 for t in d21 if t.startswith("mma_"))
    # All per-lane bases are for this row. r234 is the saved thread
    # index, so the old r255 may be reused for the P fragment as before.
    plan = head + stats
    if c.get("trim"):
        plan.remove("snop 5")
    count = c.get("count", 0)
    if count:
        assert count in (1, 2, 3)
        assert d22[44] == "cvt_f32tobf16 r223, r62"
        glob = lambda t: t.startswith(("smov_b32 md,", "ldg_b128 "))
        addr = [t for t in d22[45:72] if not glob(t)]
        assert len(addr) == 23 and addr[:2] == [
            "and_b32 r56, 63, r255",
            "and_b32 r57, 15, r255",
        ]
        assert (
            addr[11] == "shl_add_u32 r48, 3, r42, r41"
            and addr[-1] == "shl_add_u32 r32, 16, s4, r41"
        )
        assert len([t for t in addr if "r255" in t]) == 2
        assert head[1] == "and_b32 r201, 15, r200"
        move = {
            56: 200,
            57: 201,
            40: 208,
            41: 209,
            42: 210,
            43: 211,
            44: 212,
            45: 213,
            48: 202,
            49: 204,
            50: 205,
            51: 195,
            46: 201,
            32: 200,
        }
        stop = [0, 15, 19, 23][count]
        regs = (
            [48, 49, 50, 51]
            + ([46] if count >= 2 else [])
            + ([32] if count == 3 else [])
        )
        # If only the ST bases move, keep all state for remaining
        # calculations local by rebuilding the smaller address suffix.
        if count == 1:
            regs = [48, 49, 50, 51]
            late = addr[:4] + [addr[8]] + addr[15:]
        elif count == 2:
            late = addr[:2] + [addr[8], addr[15]] + addr[19:]
        else:
            late = []
        plan += g.rename(addr[2:stop], lambda r: move.get(r, r))
        restore = ["mov_b32 r%d, r%d" % (r, move[r]) for r in regs]
        moves = [t for t in d22[45:72] if glob(t)]
        assert len(moves) == 4
        suffix = restore + late
        for v, s in reversed(list(enumerate(moves))):
            suffix.insert(min(v * 2, len(suffix)), s)
        d22[45:72] = suffix
    assert d20[0] == "mov_b32 r234, r255"
    pos, step = c["place"]
    assert 1 <= pos < 112
    front = d20[:-3]
    for h, t in reversed(list(enumerate(plan))):
        front.insert(min(pos + step * h, 112), t)
    d20 = front + d20[-3:]
    # The two intervening waits retain their original ordering.
    if c.get("space"):
        rest[11:11] = ["snop 5"] * c["space"]
    new = d20 + ["barrier"] + rest + ["barrier"] + d22
    for op in (
        "mma_",
        "ldg_",
        "lds_",
        "sts_",
        "stg_",
        "smov_b32 md,",
        "arrive ",
        "pk_",
        "cvt_",
        "barrier",
    ):
        assert [t for t in old if t.startswith(op)] == [
            t for t in new if t.startswith(op)
        ]
    return a[: m + 1] + new + a[k:]


def assembly(c):
    a, o = program(BASE[c["preset"]])
    if c.get("place"):
        a = shift(a, c)
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(a))
