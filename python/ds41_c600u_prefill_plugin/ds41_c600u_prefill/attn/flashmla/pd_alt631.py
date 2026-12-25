"""Six persistent row widths at a 640-key physical pitch. Lab only.
The 4+6*j and 8+6*j endings publish the same two preloaded slabs for the
following row. All int32 indices, including inactive ones, must be in bounds.
"""

from .pd_rows31 import program as masked, masks
from .pd_rowtrips31 import from_size, program, clone, g, STABLE
from .pd_vector31 import start
import re

WIDTHS = (128, 256, 320, 448, 512, 640)


def steps(x):
    assert 1 <= x <= 640
    reps = int(x > 256) + int(x > 448)
    short = x <= 128 or 256 < x <= 320 or 448 < x <= 512
    return reps - int(short and x > 128), short


def choose(role):
    # s58 holds a validated count in [1,640]. s59 chooses the drain.
    q = from_size(role)
    assert q[-1] == "sadd_co_u32 s18, s18, s59"
    return q + [
        "smov_b32 s59, 0",
        "scmp_gt_u32 129, s58",
        "snop 5",
        "bra_smsks " + role + "Tiny",
        "scmp_gt_u32 513, s58",
        "snop 5",
        "bra_smskz " + role + "Known",
        "scmp_gt_u32 449, s58",
        "snop 5",
        "bra_smskz " + role + "Reduced",
        "scmp_gt_u32 321, s58",
        "snop 5",
        "bra_smskz " + role + "Known",
        "scmp_gt_u32 257, s58",
        "snop 5",
        "bra_smsks " + role + "Known",
        role + "Reduced:",
        "smov_b32 s59, 1",
        "sadd_co_i32 s18, -1, s18",
        role + "Known:",
    ]


def add_slabs(o, pv):
    # The last five steps before the short drain. Conventional register
    # allocation leaves all three V slots in canonical order at step 8.
    t = []
    for k in range(3, 8):
        part = g.isolate(["Tmp:"] + g.whotstep(k, o), pv, o)[1:]
        if not pv:
            j = part.index("max_f32 r209, r209, r" + str(192 + 8 * ((k - 1) % 2)))
            assert not any(re.search(r"\br(242|244)\b", v) for v in part)
            part[j:j] = masks(dict(block=True), 192 + 8 * ((k - 1) % 2))
        assert sum(s.startswith("mma_") for s in part) == 64
        assert part[-3:] == g.back(5)
        if k == 7:
            part[-3:] = g.back(0)
        t += part
    return t


def short_part(src, o, role):
    pv = role == "PV"
    a = src.index(role + "Lrow:") + 1
    b = src.index("bra_smsks " + role + "Lrow") + 1
    assert src[b : b + 2] == ["arrive 0", "endk"]
    x = [s.replace("PVLrest", "PVLrestReduced") for s in src[a : b + 2]]
    first = x.index("barrier")
    if pv:
        # Resume the previous accumulation. Tiny rows supply explicit zeros.
        for t in ["shl_b64 r124, 0, 0", "shl_b64 r126, 0, 0"]:
            assert t in x[:first]
            x.remove(t)
        n = 0
        for i, t in enumerate(x[: first - 2]):
            if t.startswith("mma_") and n < 32:
                assert t.endswith(", r124")
                x[i] = t.rsplit(", ", 1)[0] + ", " + t.split()[1][:-1]
                n += 1
        assert n == 32
    # Canonical row pointer uses slab 19 in all paths.
    x[x.index("add_u32 r253, 0x3680, r245")] = "add_u32 r253, 0x10e80, r245"
    x[x.index("add_u32 r245, 0xfffffe80, r245")] = "add_u32 r245, 0xfffff680, r245"
    assert x.count("ldg_b32 r248, s44, r245, 0x0") == 4
    v = [i for i, t in enumerate(x) if t == "barrier"]
    assert len(v) == 5
    # Standard row entry already has tiles 0 through 4 in flight.
    # Prefetch tile 4 into the unused KV ring slot before the next row.
    # The two lookahead indices refer to slots 5 and 6 in a 640-slot row.
    assert not any("r247" in t for t in x[v[2] :])
    tail = v[3] + 1
    p = x.index("shl_add_u32 r224, 10, r248, r246", tail)
    assert not any("r245" in t or "r248" in t for t in x[p + 1 :])
    x[v[4] - 2] = "arrive gvmcnt(0)"
    x[p + 1 : p + 1] = ["add_u32 r245, 0x80, r245"]
    x[v[3] - 2 : v[3] - 2] = ["ldg_b32 r247, s44, r245, 0x80"]
    i = x.index("sadd_co_u32 s4, 28, s4")
    assert x[i - 3 : i] == g.back(0)
    gv = g.pgvm(20, o)
    assert gv[:2] == ["add_u32 r245, 0x80, r245", "shl_add_u32 r224, 10, r248, r246"]
    gv[1] = gv[1].replace("r248", "r247")
    j = gv.index("ldg_b32 r248, s44, r245, 0x0")
    gv[j : j + 1] = ["ldg_b32 r247, s44, r245, 0x0", "ldg_b32 r248, s44, r245, 0x80"]
    assert all(g.setmd(1, d) in gv for d in range(4))
    x[i:i] = gv + g.back(0)
    # Restore the low lane field and the active row including the final CTA.
    rebase = [
        "mov_b32 r252, s4",
        "and_b32 r245, 0x7f, r245",
        "shl_add_u32 r245, 11, r252, r245",
        "shl_add_u32 r245, 9, r252, r245",
        "add_u32 r245, 0x980, r245",
        "snop 5",
    ]
    small = [role + "Tiny:"] + g.back(0) + (g.zeros() if pv else [])
    prefix = [role + "ReducedTail:"] + add_slabs(o, pv) + ["bra " + role + "Drain"]
    assert sum(t.startswith("mma_") for t in x) == 4 * 64
    return prefix + small + [role + "Drain:"] + rebase + x


def sequence():
    for i in range(1, 641):
        r, short = steps(i)
        assert (4 if i <= 128 else (10 if short else 8)) * 32 + 192 * r == next(
            t for t in WIDTHS if i <= t
        )
    _, o = start(dict(grid=28))
    assert o["ke"] == 2 and not o["ve"]
    seq = clone(program, trips=choose)({})
    src = masked(dict(tiles=4))
    for role in ("QK", "PV"):
        t = seq.index(role + "Ltail:") + 1
        seq[t:t] = ["scmp_ne_u32 0, s59", "snop 5", "bra_smsks " + role + "ReducedTail"]
        seq += short_part(src, o, role)
    labs = [s[:-1] for s in seq if s.endswith(":")]
    assert len(set(labs)) == len(labs)
    assert all(t.split()[-1] in labs for t in seq if t.startswith("bra"))
    return seq


def assembly():
    return (
        (STABLE / "envelope.s.in")
        .read_text()
        .replace("@MAIN_BODY@", g.emit(sequence()))
    )
