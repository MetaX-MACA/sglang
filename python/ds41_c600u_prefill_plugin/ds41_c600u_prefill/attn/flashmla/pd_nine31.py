"""Additional two-slab prefix for a 6,12,18-tile ending. Laboratory version.
Canonical stride 640. All physical indices are sanitized before launching.
"""

from .pd_alt631 import (
    short_part,
    add_slabs,
    from_size,
    program,
    masked,
    masks,
    g,
    start,
    clone,
    STABLE,
)
import re

WIDTHS = tuple(range(128, 641, 64))


def choose(role):
    ops = from_size(role) + ["smov_b32 s59, 0"]
    for limit, branch in zip(
        WIDTHS,
        ("Tiny", "MidTiny", "Known", "Reduced", "Middle", "Known", "Reduced", "Middle"),
    ):
        ops += [
            "scmp_gt_u32 " + str(limit + 1) + ", s58",
            "snop 5",
            "bra_smsks " + role + branch,
        ]
    return ops + [
        "bra " + role + "Known",
        role + "Middle:",
        "smov_b32 s59, 2",
        "bra " + role + "Decrement",
        role + "Reduced:",
        "smov_b32 s59, 1",
        role + "Decrement:",
        "sadd_co_i32 s18, -1, s18",
        role + "Known:",
    ]


def middle(role, o, src):
    # Consume two further tiles. K3/V3 are read before slot zero is used for
    # the final KV5. K4/V4 are read from slot one. No live KV occupies the Q
    # preload region. Both roles then resume a four-tile ending with KV5 in 0.
    pv = role == "PV"
    ops = (
        [role + "MidTiny:"]
        + (g.zeros() if pv else [])
        + ["bra " + role + "Two", role + "MidTail:"]
    )
    ops += add_slabs(o, pv) + [role + "Two:"] + g.back(0)
    fetch = g.pgvm(20, o)
    assert fetch[0] == "add_u32 r245, 0x80, r245"
    fetch = [
        n.replace("r248", "r247") for n in fetch[1:] if not n.startswith("ldg_b32")
    ]
    for j in range(4):
        assert fetch.count(g.setmd(1, j)) == 1
        fetch[fetch.index(g.setmd(1, j))] = g.setmd(0, j)
    assert fetch[0] == "shl_add_u32 r224, 10, r247, r246"
    for k in (8, 9):
        gv = [] if k == 8 else list(fetch)
        if pv:
            part = g.avaddr(k, o) + g.pvdepth(k, dict(o, early=4), gv)
        else:
            part = g.remap(k + 1, o)[0][:1] + gv + g.wq(k, o)
            reg = 192 + 8 * ((k - 1) % 2)
            i = part.index(f"max_f32 r209, r209, r{reg}")
            assert not any(re.search(r"\br(242|244)\b", v) for v in part)
            part[i:i] = masks(dict(block=True), reg)
        assert sum(t.startswith("mma_") for t in part) == 64
        ops += part + g.back(0)
    x = short_part(src, o, role)
    tail = x[x.index(role + "Drain:") + 1 :]
    if pv:
        # Rotate V2,V3,V4. The PV4 stage transfers V5 to the free V3 bank
        # before r192:r223 become normalization and output scratch.
        i = [n for n, t in enumerate(tail) if t == "barrier"]
        assert len(i) == 6
        for j in range(i[2]):
            if tail[j].startswith(("mma_", "lds_b64_trans_")):
                off = 64 if j < i[0] else -32
                tail[j] = g.rename(
                    [tail[j]], lambda r: r + off if 128 <= r <= 223 else r
                )[0]
        for k in range(3):
            p = tail[0 if not k else i[k - 1] + 1 : i[k]]
            a = [int(r.split(",")[1].strip()[1:]) for r in p if r.startswith("mma_")]
            assert min(a) == (192, 128, 160)[k] and max(a) == min(a) + 30
        assert not any("r192" in t for t in tail[i[0] : i[2]])
        tail[i[2] - 2 : i[2] - 2] = [
            f"mov_b32 r{128 + k}, r{192 + k}" for k in range(32)
        ]
    ops += [s.replace("PVLrestReduced", "PVLrestMiddle") for s in tail]
    return ops


def sequence():
    _, o = start(dict(grid=28))
    seq = clone(program, trips=choose)({})
    src = masked(dict(tiles=4))
    for role in ("QK", "PV"):
        t = seq.index(role + "Ltail:") + 1
        seq[t:t] = [
            "scmp_eq_u32 2, s59",
            "snop 5",
            "bra_smsks " + role + "MidTail",
            "scmp_ne_u32 0, s59",
            "snop 5",
            "bra_smsks " + role + "ReducedTail",
        ]
        seq += short_part(src, o, role)
        seq += middle(role, o, src)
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
