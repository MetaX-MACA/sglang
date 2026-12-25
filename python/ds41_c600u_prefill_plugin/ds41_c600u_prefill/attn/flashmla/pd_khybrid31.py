"""P12. Exact three-, four-, six- and nine-width readers. Keep
the early 4-panel exit separate from the predicated common tail. Every
repeating 6-panel group is proved to consist only of fully visible keys.
No assumptions on request lengths, padding, row order or rank.
"""

from .pd_kplain31 import advance, prove, early, hot_pointers, STABLE, g
from .pd_bow31 import merged, six, nine
from .pd_rowtrips31 import from_size, program, clone
from .pd_kdepart31 import build
from .pd_frontmask31 import blocks
import re


def four(v):
    a = v[:]
    for role in ("QK", "PV"):
        # The validated row's first four panels need a different final
        # drain. Its handoff to the next row matches both other exits.
        i = a.index(role + "Lrow:") + 1
        q = from_size(role)
        assert a[i : i + len(q)] == q
        j = a.index(role + "Known:", i) + 1
        a[i:j] = q + ["scmp_gt_u32 129, s58", "snop 5", "bra_smsks " + role + "Tiny"]
        t = a.index(role + "Ltail:") + 1
        assert a[t : t + 3] == [
            "scmp_ne_u32 0, s59",
            "snop 5",
            "bra_smsks " + role + "ReducedTail",
        ]
        del a[t : t + 3]
        i = a.index(role + "ReducedTail:")
        j = a.index(role + "Tiny:")
        assert j > i and a[j - 1] == "bra " + role + "Drain"
        del a[i:j]
    return a


def assembly(c):
    levels = c["levels"]
    assert levels in (3, 4, 6, 9) and prove()
    if levels == 3:
        a = clone(program, trips=from_size)({})
    else:
        a = merged((nine if levels == 9 else six)(), 16)
        if levels == 4:
            a = four(a)
    assert len(blocks(a)) == 15
    depth = c.get("depth", 12)
    if c.get("full", 1):
        advance(a, depth, c.get("slot", 4), c.get("pre", 1))
    else:
        early(a, depth, 1)
    if levels > 4:
        # On a short exit the four comparisons and the -32 advance were
        # issued in the common predecessor. The alternate tail must
        # consume those predicates exactly once, just like the main tail.
        for tag in (
            ["QKReducedTail:"] if levels == 6 else ["QKReducedTail:", "QKMidTail:"]
        ):
            i = a.index(tag) + 1
            pos = a.index("cmp_le_i32 s34, r244, 0", i)
            assert pos - i == 6 and a[pos + 13] == "add_u32 r244, 0xffffffe0, r244"
            assert all(t.startswith("csel_") for t in a[pos + 5 : pos + 13])
            assert not any(
                re.search(r"\b(r244|s34|s38|s54|s56)\b", t) for t in a[i:pos]
            )
            a[pos : pos + 15] = a[pos + 5 : pos + 13] + ["snop 5"]
    hot_pointers(a, 2)
    if c.get("cut"):
        a = build(a, c)
    labs = [x[:-1] for x in a if x.endswith(":")]
    assert len(labs) == len(set(labs))
    assert all(t.split()[-1] in labs for t in a if t.startswith("bra"))
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(a))
