"""Keep the fast V bank mapping and undo its half-vector swap at writeback.
Four 16-head groups, two 128-byte halves per wave, four lane groups per vector.
No communication through the exchange scratch is needed by the output.
"""

from .pd_vector31 import start, STABLE, g


def proof():
    seen = set()
    for rank in range(4):
        for lane in range(64):
            low = lane & 15
            x = lane // 16
            for h in range(4):
                for half in (0, 1):
                    for b in range(4):
                        a = (
                            1024 * (low + 16 * h)
                            + 256 * rank
                            + 128 * half
                            + 16 * x
                            + 64 * (b // 2)
                            + 8 * ((b ^ x) & 1)
                        )
                        assert a not in seen and 0 <= a < 65536 and a % 8 == 0
                        seen.add(a)
    assert len(seen) == 8192


def finish(a, o, c):
    e = a.index("bra_smsks PVLrow")
    l, r = [k for k, t in enumerate(a[:e]) if t == "barrier"][-2:]
    assert a[l + 1 : l + 3] == g.avaddr(1, o)
    assert a[r - 2 : r] == ["arrive gvmcnt(21)", "arrive bsmcnt(0)"]
    vals = g.dualpack(o)[1]
    assert all(t in a[l:r] for t in vals)
    mode = c.get("mode", "pair")
    head = [
        "and_b32 r56, 63, r255",
        "and_b32 r57, 15, r255",
        "and_b32 r32, 0x30, r56",
        "and_b32 r58, 16, r56",
        "shl_add_u32 r32, 7, r249, r32",
        "shl_add_u32 r32, 10, r57, r32",
        "shl_add_u32 r32, 16, s4, r32",
    ]
    if mode == "pair":
        head += ["shr_b32 r58, 1, r58", "add_u32 r32, r58, r32"]
    else:
        head += ["cmp_eq_u32 s34, 0, r58"]
    head += [f"add_u32 r{32 + j}, {16384 * j:#x}, r32" for j in range(1, 4)]
    if mode == "pair":
        head += [f"xor_b32 r{36 + j}, 8, r{32 + j}" for j in range(4)]

    # r192..223 are occupied by the incoming V2 panel after the first
    # store batch. The second pair uses retired high accumulators.
    def swap(half):
        src = 0 if half else 192
        dst = 64 if half else 0
        return [
            f"csel_b32 r{dst + j}, r{src + j}, r{src + (j ^ 2)}, s34" for j in range(32)
        ]

    def stores(half):
        if mode == "pair":
            base = 0 if half else 192
            return [
                f"stg_b64 s2, r{32 + h + 4 * (k % 2)}, {128 * half + 64 * (k // 2):#x}, r{base + 8 * h + 2 * k} devc"
                for h in range(4)
                for k in range(4)
            ]
        base = 64 if half else 0
        return [
            f"stg_b128 s2, r{32 + h}, {128 * half + 64 * k:#x}, r{base + 8 * h + 4 * k} devc"
            for h in range(4)
            for k in range(2)
        ]

    v = g.vregs(2, o)
    first = vals[:96] + head
    gv = g.doubler(1, o)
    seq = g.avaddr(1, o) + g.scatter(first, gv, c.get("step", 4))
    pos = c.get("gap", 16)
    if mode == "pair":
        rest = vals[96:]
        seq += rest[:pos] + stores(0)
        seq += g.scatter(rest[pos:], v, c.get("ve", 3))
        seq += ["snop 5"] + stores(1)
    else:
        assert 8 <= pos <= 32
        seq += swap(0) + vals[96 : 96 + pos] + stores(0)
        seq += g.scatter(vals[96 + pos :] + ["snop 5"] + swap(1), v, c.get("ve", 3))
        seq += ["snop 5"] + stores(1)
    return a[: l + 1] + seq + a[r - 2 :]


def assembly(c):
    proof()
    a, o = start(c)
    a = finish(a, o, c)
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(a))
