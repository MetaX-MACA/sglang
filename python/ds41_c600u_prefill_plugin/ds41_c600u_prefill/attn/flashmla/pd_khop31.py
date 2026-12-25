"""D2 prefix on the free part of the QK D22 wave.
A straight-line prologue and a duplicated register-only prefix avoid
a scalar first-iteration test in the persistent loop. K2 is resident
after bsmcnt(0). All writes to the KV ring, all index loads, all K3
reads and the original probability stores stay after the barrier.
No early use of the PV wave's V2 recycling slot.
"""

from .pd_kcoda31 import start, tune, rewrite, g, STABLE
from .pd_ktwist31 import BEST
from collections import Counter
import re


def slide(a, c):
    end = a.index("bra_smsks QKLrow")
    pos = a.index("QKLrow:") + 1
    mid = a.index("QKLAsteady:")
    p = a.index("smov_b32 s18, 2", pos, mid)
    assert a[mid - 3 : mid] == g.back(5)
    assert a[end - 5 : end - 3] == ["arrive bsmcnt(0)", "barrier"]
    x = a[p : mid - 3]

    def math(t):
        return t.startswith(
            ("max_f32 ", "pk_fma_f32 ", "exp_f32 ", "perm_b32 ", "add_f32 ", "snop 2")
        ) or bool(re.search(r"^add_u32 r20[0-7], 0x8000,", t))

    def mm(t):
        return t.startswith("mma_")

    assert sum(map(mm, x)) == 64
    assert sum(map(math, x)) == 8 + 6 + 8 + 4 + 4 + 2 + 8
    front = []
    late = []
    take = c["cut"]
    s = c["math"]
    n = 0
    for t in x:
        if n < take and (mm(t) or (s and math(t))):
            front.append(t)
        else:
            late.append(t)
        if mm(t):
            n += 1
    assert sum(map(mm, front)) == take
    assert all(math(t) or mm(t) for t in front)
    # r192..199 are retired by the bsmcnt(0) following the two P0
    # stores, r200..207 are carried by QK1. Each consumer of a K2
    # fragment executes before K3 can replace that fragment.
    assert Counter(front + late) == Counter(x)
    assert [t for t in front + late if mm(t)] == [t for t in x if mm(t)]
    assert [t for t in front + late if math(t)] == [t for t in x if math(t)]
    assert [t for t in front + late if not (math(t) or mm(t))] == [
        t for t in x if not (math(t) or mm(t))
    ]
    assert all(not (t.startswith(("ld", "st", "sm", "bra", "arrive"))) for t in front)
    assert all("r2" not in t.split(",")[1] for t in front if mm(t))
    # The prologue always finishes its own GVM and BSM transfers.
    # If using two exchange banks, the delayed s27 QK load remains on
    # the original side of the row barrier, after this new prefix.
    prefix = a[pos:p]
    assert not prefix or (
        prefix[-1] == "smov_b32 md, s19"
        and all(t.startswith(("smov_b32 md", "snop 0", "ldg_b128 ")) for t in prefix)
    )
    if c.get("twice"):
        # Keep the original first row's scheduling by duplicating D2.
        head = x + g.back(5) + ["bra QKLAsteady"] + ["QKLquick:"] + prefix + late
        if prefix:
            head = prefix + head
    else:
        head = front + ["QKLquick:"] + prefix + late
    return (
        a[:pos]
        + head
        + a[mid - 3 : end - 4]
        + front
        + a[end - 4 : end]
        + ["bra_smsks QKLquick"]
        + a[end + 1 :]
    )


def assembly(c):
    a, o = start(c)
    a = tune(a, o, BEST)
    if c.get("two"):
        a = rewrite(a, o, dict(width=1, wait=2, split=3, offset=0, splitv=2))
    if c.get("cut"):
        a = slide(a, c)
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(a))
