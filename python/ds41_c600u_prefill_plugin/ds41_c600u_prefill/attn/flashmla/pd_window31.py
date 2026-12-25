"""Full 128-key SWA. One ordinary-layout row per 512-thread workgroup.

Four real 32-key slabs. No duplicate keys, no padding, no cross-row prefetch.
The last two PV updates drain independently of QK. The exceptional replay
keeps the four matching even/odd accumulator phases of the original guard.
"""

from .pd_tiles31 import g, STABLE, digest
import re


def replay(group):
    assert group in (1, 16)
    text = (STABLE / f"asm/standard{group}.s").read_text()
    lead = text[: text.index("LRsteady:")]
    tail = text[text.index("LRout:") : text.index("Ldone21:")]
    # Within the 6-step loop the point k=2 matches k=18 in every register
    # except the 3-stage KV slot. Positions 0 and 1 are already complete.
    remap = {
        232: 234,
        233: 232,
        234: 233,
        235: 239,
        236: 240,
        237: 235,
        238: 236,
        239: 237,
        240: 238,
    }

    def rotate(m):
        return "r" + str(remap[int(m[1])])

    tail = re.sub(r"\br(23[2-9]|240)\b", rotate, tail)
    for i in range(4):
        op = f"smov_b32 md, s{24 + i}"
        assert tail.count(op) == 1
        tail = tail.replace(op, f"smov_b32 md, s{20 + i}")
    assert "s44, r245" not in tail
    assert lead.count("mul_u32 r1, 0xa00, r1") == 1
    lead = lead.replace("mul_u32 r1, 0xa00, r1", "mul_u32 r1, 0x200, r1")
    assert lead.count("s44, r245") == 4 and lead.count("add_u32 r245, 0x80, r245") == 3
    return lead + tail + text[text.index("Ldone21:") :]


def drop_v(k, o):
    a = g.pvdepth(k, o, [])
    a = [v for v in a if not v.startswith("lds_b64_trans_")]
    assert a.count("arrive bsmcnt(8)") == 1
    return ["arrive bsmcnt(0)" if t == "arrive bsmcnt(8)" else t for t in a]


def finish(a, o):
    e = a.index("bra_smsks PVLrow")
    u, v, w = [k for k, t in enumerate(a[:e]) if t == "barrier"][-3:]
    block = a[u + 1 : v]
    start = block.index("mov_b32 r234, r255")
    front = block[start : block.index("arrive bsmcnt(8)") + 1]
    ps = [224, 226, 228, 230, 232, 242, 252, 254]
    mm = [s for s in g.next_mmas(128, ps, 21, g.vregs(1, o), o) if s.startswith("mma_")]
    stats = block[block.index("arrive bsmcnt(15)") : -2]
    stats[0] = "arrive bsmcnt(0)"
    assert stats[-1] == "mov_b32 r243, r199"
    pack = g.plainoutput(g.mpack(dict(o, off=0))[1])
    pack = [t for t in pack if not t.startswith("lds_b64_trans_")]
    assert sum(t.startswith("stg_b128") for t in pack) == 16 and len(mm) == 64
    return front + mm + stats + ["snop 5"] + pack


def assembly(c=None):
    o = g.opts(dict(g.schedules()["direct3"], early=8, **(c or {})))
    a = g.instructions("direct3")
    # At the end of R0, indices 0..3 have been fetched. Keep that prologue.
    end = a.index("LdoneR0:") + 3
    b = a[:end]
    assert b[-1] == "barrier" and b.count("mul_u32 r1, 0xa00, r1") == 1
    b[b.index("mul_u32 r1, 0xa00, r1")] = "mul_u32 r1, 0x200, r1"
    # Issue slab 3 and read V1 into registers. Remove future index requests.
    warm = a[end : a.index("LdoneSink:") + 1]
    b += [t for t in warm if "s44, r245" not in t and t != "add_u32 r245, 0x80, r245"]
    # Issue QK 1 and prefetch V2. K/V 3 must be ready after this stage.
    b += (
        g.remap(2, o)[0][:1]
        + g.avaddr(1, o)
        + g.choose("W1", g.wq(1, o), g.vregs(2, o), False)
        + g.back(0)
    )
    b += (
        g.remap(3, o)[0][:1]
        + g.avaddr(2, o)
        + g.choose("W2", g.wq(2, o), g.pvdepth(2, o, []), False)
        + g.back(0)
    )
    # No fifth slab. The ring update stops here.
    b += g.choose("W3", g.wq(3, o, False), drop_v(3, o), False) + g.back(0)
    stat = ["sts_b64 r243, 0x4000, r208", "sts_b64 r243, 0x4400, r210"]
    b += g.choose("W4", g.wsoft(4, o) + stat, drop_v(4, o), False) + g.back(0)
    b += g.choose("W5", [], finish(a, o), False) + ["arrive 0", "endk"]
    assert sum(t.startswith("mma_") for t in b) == 2 * 4 * 64
    assert sum("s44, r245" in t for t in b) == 4
    assert sum("s42," in t and "bsm" in t for t in b) == 16
    assert sum(t == "add_u32 r245, 0x80, r245" for t in b) == 3
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(b))


if __name__ == "__main__":
    for s in [assembly(), replay(1), replay(16)]:
        print(len(s.splitlines()), digest(s))
