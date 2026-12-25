"""P only. Replace the wave-local output transpose with a vector store."""

from .pd_tiles31 import STABLE, g


def start(cfg):
    key = cfg.get("base", "direct3")
    opt = g.opts(dict(g.schedules()[key], **cfg.get("args", {})), cfg.get("grid", 28))
    a = g.xcode(opt)
    if opt.get("rot"):
        a = g.stage8(a, dict(opt, early=8))
    if opt.get("std"):
        a = g.plainoutput(g.qbankinput(a, opt))
    return a, opt


def end(a, o, c):
    # Clear the sub-vector exchange only on V's transposed reads. K/Q and
    # dot-product order are unchanged. Each lane now owns 8 adjacent BF16.
    i = a.index("shl_add_u32 r235, 4, r3, r1")
    j = a.index("and_b32 r4, 1, r3", i - 14, i)
    assert a[j + 1] == "shl_add_u32 r1, 3, r4, r1"
    a[j] = "and_b32 r4, 0, r3"
    e = a.index("bra_smsks PVLrow")
    l, r = [k for k, t in enumerate(a[:e]) if t == "barrier"][-2:]
    assert a[l + 1 : l + 3] == g.avaddr(1, o)
    assert a[r - 2 : r] == ["arrive gvmcnt(21)", "arrive bsmcnt(0)"]
    vals = g.dualpack(o)[1]
    assert all(t in a[l:r] for t in vals)
    head = [
        "and_b32 r56, 63, r255",
        "and_b32 r57, 15, r255",
        "and_b32 r32, 0x30, r56",
        "shl_add_u32 r32, 7, r249, r32",
        "shl_add_u32 r32, 10, r57, r32",
        "shl_add_u32 r32, 16, s4, r32",
    ]
    head += [f"add_u32 r{32 + j}, {16384 * j:#x}, r32" for j in range(1, 4)]

    def stores(s):
        b = 0 if s else 192
        return [
            f"stg_b128 s2, r{32 + h}, {128 * s + 64 * k:#x}, r{b + 8 * h + 4 * k} devc"
            for h in range(4)
            for k in range(2)
        ]

    rest = vals[96:]
    v = g.vregs(2, o)
    first = vals[:96] + head
    gv = g.doubler(1, o)
    seq = g.avaddr(1, o) + g.scatter(first, gv, c.get("step", 4))
    pos = c.get("gap", 12)
    seq += rest[:pos] + stores(0)
    off = c.get("off", 0)
    seq += g.scatter(rest[pos:], v, c.get("ve", 3), off)
    seq += ["snop 5"] + stores(1)
    return a[: l + 1] + seq + a[r - 2 :]


def assembly(c):
    a, o = start(c)
    if c.get("format", "v") == "v":
        a = end(a, o, c)
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(a))


def population(family):
    if family == "vector":
        return [
            dict(grid=grid, step=step, gap=gap, ve=ve)
            for grid in (28, 56)
            for step in (2, 3, 4, 5)
            for gap in (4, 12, 20, 28)
            for ve in (1, 2, 3, 4)
        ]
    if family == "vquick":
        return [
            dict(grid=grid, step=3, gap=12, ve=3, format=k)
            for grid in (28, 56)
            for k in ("v", "base")
        ]
    raise KeyError(family)
