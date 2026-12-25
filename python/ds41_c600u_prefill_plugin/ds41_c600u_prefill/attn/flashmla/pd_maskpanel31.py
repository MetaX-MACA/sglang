"""Lab: mask the final incomplete key panel inside each QK wave.
The index stride stays 640. The caller supplies in-range dummy slots to
the unmasked G2S loads. No numerical-replay image reads this new layout.
"""

from .pd_vector31 import start, g, STABLE
import re


def base(tiles):
    a, o = start(dict(grid=28))
    assert tiles in (8, 14, 20)
    for role in ("PV", "QK"):
        i = a.index(role + "Lrow:") + 1
        assert a[i] == "smov_b32 s18, 2"
        k = a.index(role + "LAsteady:")
        j = a.index("sadd_co_i32 s18, -1, s18", k)
        e = a.index("bra_smsks " + role + "LAsteady", j)
        if tiles != 20:
            a[k : e + 1] = a[k + 1 : j] * ((tiles - 8) // 6)
            a.pop(i)
    for before, after in [
        (
            f"add_u32 r253, {28 * 2560 - 19 * 128:#x}, r245",
            f"add_u32 r253, {28 * 2560 - (tiles - 1) * 128:#x}, r245",
        ),
        (
            "add_u32 r245, 0xfffff680, r245",
            f"add_u32 r245, {2**32 - (tiles - 1) * 128:#x}, r245",
        ),
    ]:
        assert a.count(before) == 2
        a = [after if t == before else t for t in a]
    return a


def begin(c, nextrow):
    b = c["span"]
    ratio = c["ratio"]
    rank = c["rank"]
    assert b in (16, 32, 64, 128, 256, 512, 1024, 2048)
    assert ratio in (1, 2) and 0 <= rank < 8
    # QK-private lane and head decomposition. Use the persistent address
    # of the probability exchange: 0x1a000 + wave*512 + lane*8.
    s = [
        f"sadd_co_u32 s38, {28 if nextrow else 0}, s4",
        f"sand_b32 s38, {b - 1:#x}, s38",
        "sshl_b32 s38, 3, s38",
        f"sadd_co_u32 s38, {rank + 1}, s38",
        "smin_u32 s39, 128, s38",
    ]
    if ratio == 2:
        s += ["sshr_b32 s38, 1, s38"]
    s += ["smin_u32 s38, 512, s38", "sadd_co_u32 s38, s38, s39"]
    s += [
        "shr_b32 r242, 7, r243",
        "and_b32 r244, 16, r242",
        "and_b32 r242, 3, r242",
        f"shl_add_u32 r244, {2 if c['block'] else 0}, r242, r244",
        "snop 5",
        "sub_i32 r244, s38, r244",
        "mov_b32 r242, 0xff800000",
        "snop 5",
    ]
    return s


def masks(c, r):
    flags = [34, 54, 56, 38]
    checks = [
        f"cmp_le_i32 s{f}, r244, {i if c['block'] else i * 4}"
        for i, f in enumerate(flags)
    ]
    sel = [
        f"csel_b32 r{r + j + i}, r242, r{r + j + i}, s{f}"
        for i, f in enumerate(flags)
        for j in (0, 4)
    ]
    return checks + ["snop 5"] + sel + ["add_u32 r244, 0xffffffe0, r244", "snop 5"]


def produce(c):
    span, r = c["span"], c["ratio"]
    limit = min(128, 8 * span) + min(512, 8 * span // r)
    tiles = c.get("tiles", next(i for i in (8, 14, 20) if i * 32 >= limit))
    assert limit <= tiles * 32
    a = base(tiles)
    e = a.index("bra_smsks QKLrow")
    pos = [
        j
        for j, t in enumerate(a[:e])
        if t in ("max_f32 r209, r209, r192", "max_f32 r209, r209, r200")
    ]
    assert len(pos) == min(14, tiles) + 1
    assert not any(re.search(r"\br(242|244)\b", t) for t in a[pos[0] : e])
    assert not any(
        re.search(r"\bs(34|35|38|39|54|55|56|57)\b", t) for t in a[pos[0] : e]
    )
    for j, i in reversed(list(enumerate(pos))):
        k = int(a[i].rsplit("r", 1)[1])
        assert k == 192 + j % 2 * 8
        part = begin(c, j > 0) if j in (0, len(pos) - 1) else []
        a[i:i] = part + masks(c, k)
    return a


def assembly(c):
    return (
        (STABLE / "envelope.s.in")
        .read_text()
        .replace("@MAIN_BODY@", g.emit(produce(c)))
    )
