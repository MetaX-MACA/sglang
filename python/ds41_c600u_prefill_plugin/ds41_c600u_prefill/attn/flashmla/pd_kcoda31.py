"""P12 D22, two disjoint 16-KiB exchange regions. Defer exactly one
or two 8-KiB G2S lines of K4/V4 until the next D2. Neither consumer can
read K4/V4 before D3. The final D2 fence drains those older transfers.
S27 uses 56..64 KiB. The other half is borrowed from 120..128 KiB
after the row's stats reduction has retired. No data above 128 KiB.
"""

from .pd_vector31 import g, start, STABLE
from .pd_ksplice31 import tune
import re


def proof(width):
    assert width in (1, 2)
    ranges = []
    for rank in range(4):
        base = 0x18000 + rank * 4096
        if width == 1:
            base += -0xA000 + 0x3800 * ((rank * 2) & 4)
        else:
            base ^= 0x14000
        assert 0x10000 - 0x2000 * width <= base <= 0xF000 or 0x1E000 <= base <= 0x1F000
        ranges += list(range(base, base + 4096, 8))
    assert len(set(ranges)) == 2048


def ping(v, c):
    pos = next(i for i, t in enumerate(v) if t.startswith("sts_st_b64x2"))
    pref = v[:pos]
    a = v[pos:]
    took = lambda f: [t for t in a if t.startswith(f)]
    st, rd, wr, hi, vec = map(
        took,
        [
            "sts_st_b64x2 ",
            "lds_b128 ",
            "stg_b128 ",
            ("pk_fma_f32 ", "add_u32 ", "cvt_f32tobf16 "),
            "lds_b64_trans_4x16 ",
        ],
    )
    assert [len(k) for k in [st, rd, wr, hi, vec]] == [16, 16, 16, 96, 16]
    assert all(
        t.startswith("arrive bsmcnt") for t in a if t not in st + rd + wr + hi + vec
    )
    assert not any(re.search(r"\br(?:47|5[2-5]|58)\b", t) for t in a)
    at = pref.index("shl_add_u32 r46, 4, r45, r41") + 1
    if c["width"] == 2:
        aux = [f"xor_b32 r{52 + i}, 0x14000, r{48 + i}" for i in range(4)] + [
            "xor_b32 r47, 0x14000, r46"
        ]
    else:
        # r58: no longer an accumulator, after the BF16 pack at entry.
        when = pref.index("and_b32 r56, 63, r255")
        assert all("r58," not in t and not t.endswith("r58") for t in pref[when:])
        for k, t in reversed(
            list(
                enumerate(
                    [
                        "and_b32 r58, 4, r249",
                        "mul_u32 r58, 0x3800, r58",
                        "add_u32 r58, 0xffff6000, r58",
                    ]
                )
            )
        ):
            pref.insert(when + 5 * k, t)
        at += 3
        aux = [f"add_u32 r{52 + i}, r58, r{48 + i}" for i in range(4)] + [
            "add_u32 r47, r58, r46"
        ]
    pref[at:at] = aux
    for k in (c.get("offset", 1), 2 + c.get("offset", 1)):
        for i in range(4 * k, 4 * k + 4):
            st[i] = g.rename([st[i]], lambda r: r + 4 if 48 <= r <= 51 else r)[0]
            rd[i] = rd[i].replace("r46,", "r47,")
    out = pref
    for side in range(2):
        s, l, w = [seq[8 * side : 8 * side + 8] for seq in [st, rd, wr]]
        rem = vec if side else hi
        # V2 loads consume r192..223 only after both lower sectors have
        # already issued their global stores. No BSM wait is weakened.
        x = (c["split"] if not side else c.get("splitv", 2)) * (4 if side else 16)
        y = rem[:x]
        z = rem[x:]
        mode = c["wait"]
        if mode == 0:
            out += s + y + ["arrive bsmcnt(0)"] + l + z + ["arrive bsmcnt(0)"] + w
        elif mode == 1:
            out += (
                s
                + y
                + ["arrive bsmcnt(4)"]
                + l[:4]
                + ["arrive bsmcnt(4)"]
                + l[4:]
                + z
                + ["arrive bsmcnt(0)"]
                + w
            )
        elif mode == 2:
            out += s + y + ["arrive bsmcnt(4)"] + l[:4] + ["arrive bsmcnt(4)"] + l[4:]
            out += ["arrive bsmcnt(4)"] + w[:4] + z + ["arrive bsmcnt(0)"] + w[4:]
        elif mode == 3:
            out += (
                s[:4]
                + y
                + s[4:]
                + ["arrive bsmcnt(4)"]
                + l[:4]
                + z
                + ["arrive bsmcnt(0)"]
                + l[4:]
            )
            out += ["arrive bsmcnt(4)"] + w[:4] + ["arrive bsmcnt(0)"] + w[4:]
        else:
            raise ValueError(mode)
    return out


def rewrite(a, o, c):
    width = c["width"]
    proof(width)
    full = g.doubler(1, o)
    late = full[-1 - 3 * width :]
    assert late[-1] == "smov_b32 md, s19" and late[0] == g.setmd(1, 4 - width)
    moved = [t for t in late[:-1] if t != "snop 0"]
    assert len(moved) == width * 2
    assert all(t.startswith(("smov_b32 md", "ldg_b128 r0, s42,")) for t in moved)

    def smaller(v, qty):
        assert [t for t in v if t in moved] == qty * moved
        code = [t for t in v if t not in moved]
        for reg in range(228 - width, 228):
            assert [t for t in code if re.search(r"\br%d\b" % reg, t)] == [
                f"add_u32 r{reg}, {(reg - 224) * 256:#x}, r224"
            ] * qty
        return code

    for role in ("QK", "PV"):
        end = a.index("bra_smsks " + role + "Lrow")
        i, j = [k for k in range(end) if a[k] == "barrier"][-2:]
        limit = 21 if role == "PV" else 5
        assert a[j - 2 : j] == [f"arrive gvmcnt({limit})", "arrive bsmcnt(0)"]
        v = smaller(a[i + 1 : j - 2], 1)
        assert v.index(g.setmd(1, 3 - width)) < v.index("smov_b32 md, s19")
        if role == "PV" and not c.get("single"):
            v = ping(v, c)
        a[j - 2] = f"arrive gvmcnt({limit - width})"
        a[i + 1 : j - 2] = v
        k = a.index(role + "Lrow:") + 2
        a[k:k] = late
        assert a[a.index("barrier", k) - 2] == "arrive gvmcnt(5)"
    p = a.index("LdoneSink:") + 1
    j = a.index("barrier", p)
    assert a[j - 2] == "arrive gvmcnt(5)"
    a[j - 2] = f"arrive gvmcnt({5 - width})"
    a[p:j] = smaller(a[p:j], 2)
    return a


def assembly(c):
    a, o = start(c)
    a = tune(a, o, c)
    if c.get("width"):
        a = rewrite(a, o, c)
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(a))
