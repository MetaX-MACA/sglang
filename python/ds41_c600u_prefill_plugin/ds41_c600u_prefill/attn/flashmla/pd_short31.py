"""Persistent C600-U SWA, 4x32 indexed keys, ordinary BF16 input and output.

Two stages of the following row are interleaved into the drained PV
accumulation and writeback. Shared Q panels occupy [64,112) and [120,128)
KiB after both consumers have finished reading V2 and K2. The row step is
clamped for the final iteration and no load reaches a fifth index slab.
"""

from .pd_window31 import g, STABLE, digest, drop_v
from .pd_vector31 import start
import re


def head(a, o):
    j = a.index("LdoneR0:") + 3
    b = a[:j]
    assert b[-1] == "barrier"
    b[b.index("mul_u32 r1, 0xa00, r1")] = "mul_u32 r1, 0x200, r1"
    warm = a[j : a.index("LdoneSink:") + 1]
    b += [t for t in warm if "s44, r245" not in t and t != "add_u32 r245, 0x80, r245"]
    b += (
        g.remap(2, o)[0][:1]
        + g.avaddr(1, o)
        + g.choose("SW1", g.wq(1, o), g.vregs(2, o), False)
        + g.back(0)
    )
    assert (
        sum("s44, r245" in t for t in b) == 4
        and b.count("add_u32 r245, 0x80, r245") == 3
    )
    return b


def forward(a, o, pv):
    # r247 is the bank-permuted Q base. r245 points to slab 3, 384 bytes
    # from the beginning of the 512-byte row. For the final iteration both
    # pointer updates are redirected to the beginning of the current row.
    j = a.index("and_b32 r247, 60, r255", a.index("PVLrow:"))
    e = a.index("ldg_b32 r248, s44, r245, 0x0", j)
    seq = a[j : e + 1]
    G = o["grid"]
    assert seq[14] == f"add_u32 r253, {G * 2560 - 19 * 128:#x}, r245"
    seq[14] = f"add_u32 r253, {G * 512 - 3 * 128:#x}, r245"
    assert seq[16] == "add_u32 r245, 0xfffff680, r245"
    seq[16] = "add_u32 r245, 0xfffffe80, r245"
    for _ in range(2):
        j = a.index("and_b32 r224, 4, r249", e)
        e = a.index("smov_b32 md, s19", j)
        part = a[j : e + 1]
        if not pv:
            part = [
                re.sub(r"0x8([0-9a-f]{3})", lambda m: hex(int(m[1], 16)), s)
                for s in part
            ]
        seq += part
    assert sum("s40," in t for t in seq) == 7 and len(seq) <= 64
    return seq


def stages(a, pv):
    e = a.index("bra_smsks " + ("PV" if pv else "QK") + "Lrow")
    v = [k for k, t in enumerate(a[:e]) if t == "barrier"][-5:]
    return [a[l + 1 : r - 2] for l, r in zip(v, v[1:])]


def retarget(seq):
    for j in range(4):
        s = g.setmd(1, j)
        assert seq.count(s) == 1
        seq[seq.index(s)] = g.setmd(0, j)
    return seq


def body(a, o, pv, cfg):
    name = "PV" if pv else "QK"
    b = [name + "Lrow:"]
    # Slab 2. The full next-row Q panel prefetch can coexist with V3 in
    # slot zero and P0/P1 in [112,120) KiB.
    future = forward(a, o, pv)
    if pv:
        b += g.avaddr(2, o) + g.pvdepth(2, dict(o, early=0), future)
    else:
        b += g.remap(3, o)[0][:1] + g.weave(g.wq(2, o), future, cfg.get("weave", 1))
    b += g.back(0)
    a3, a4, a5, a6 = stages(a, pv)
    # Slab 3 and next KV0. Finish all reads of the Q preload region.
    if pv:
        b += g.pgvm(1, o) + drop_v(3, o)
    else:
        b += retarget(a3)
    b += g.back(0 if pv else 4)
    # QK completes normalization. PV computes the third contribution.
    b += g.pgvm(20, o)
    if pv:
        b += drop_v(4, o)
    else:
        b += a4[a4.index("xor_b32 r254, 64, r232") :]
    b += g.back(0)
    # PV3 uses the first register block instead of the second. Read the next
    # V0 (and then V1) while the QK role starts a fresh accumulation.
    a5 = [
        s.replace("10, r247, r246", "10, r248, r246").replace(
            "ldg_b32 r247, s44, r245, 0x80", "ldg_b32 r248, s44, r245, 0x0"
        )
        for s in a5
    ]
    # In the 20-slab schedule stage 21 publishes KV3 to slot 0.
    # Here it publishes KV2. Keep V0 live for the simultaneous LDS.
    for j in range(4):
        md = g.setmd(0, j)
        assert a5.count(md) == 1
        a5[a5.index(md)] = g.setmd(2, j)
    if pv:
        a5 = g.rename(
            a5, lambda r: r - 32 if 160 <= r <= 191 else r - 2 if r in (237, 238) else r
        )
        assert all(s in a5 for s in g.vregs(0, o))
        a5 += g.avaddr(0, o) + ["snop 5"] + g.vregs(1, o)
    b += a5 + g.back(0)
    # Last PV stage publishes the old row while QK starts the second slab.
    # KV3 goes to slot zero. r245 already points to the last legal slab.
    a6.remove("add_u32 r245, 0x80, r245")
    a6.remove("ldg_b32 r248, s44, r245, 0x80")
    b += retarget(a6) + g.back(cfg.get("stores", 0) if pv else 0)
    b += [
        f"sadd_co_u32 s4, {o['grid']}, s4",
        "scmp_gt_u32 s5, s4",
        "snop 5",
        "bra_smsks " + name + "Lrow",
        "arrive 0",
        "endk",
    ]
    assert sum(t.startswith("mma_") for t in b) == 4 * 64
    assert b.count("barrier") == 5
    assert [t for t in b if "s44," in t] == ["ldg_b32 r248, s44, r245, 0x0"] * 4
    assert b.count("add_u32 r245, 0x80, r245") == 3
    assert sum("s42," in t and "bsm" in t for t in b) == 16
    return b


def program(cfg=None):
    c = cfg or {}
    a, o = start(c)
    o.update(early=8)
    h = head(a, o)
    q, p = [body(a, o, pv, c) for pv in (False, True)]
    return h + ["scmp_eq_u32 0, s32", "snop 5", "bra_smskz PVLrow"] + q + p


def assembly(c=None):
    return (
        (STABLE / "envelope.s.in")
        .read_text()
        .replace("@MAIN_BODY@", g.emit(program(c)))
    )


if __name__ == "__main__":
    for cfg in [dict(grid=i) for i in (28, 56)]:
        s = assembly(cfg)
        print(cfg, len(s), digest(s))
