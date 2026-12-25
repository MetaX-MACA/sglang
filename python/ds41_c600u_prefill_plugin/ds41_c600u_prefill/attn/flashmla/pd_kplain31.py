"""P11. The 3-bin loop runs only when the next six score tiles are full.
Move their predicates to the final six tiles. Keep the physical rows,
barriers, math, and the visible prefix unchanged, including length one.
"""

from .pd_ktile31 import program, clone, from_size, hot_pointers, early, STABLE, g
from .pd_frontmask31 import blocks
import re


def prove():
    for n in range(1, 641):
        repeat = min((n - 1) >> 8, 1) + ((n + 63) >> 9)
        assert repeat == int(n > 256) + int(n > 448)
        assert n <= 32 * (8 + 6 * repeat)
        for i in range(2, 2 + repeat * 6):
            assert n >= (i + 1) * 32
        for lane in range(32):
            # The candidate has advanced by a slab for the speculative
            # first predication and subtracts another five inside the loop.
            pointer = n - lane - 2 * 32
            for _ in range(repeat):
                pointer -= 32 + 160
            assert pointer == n - lane - 32 * (2 + 6 * repeat)
            for j in range(6):
                assert (pointer > 0) == (n > (2 + 6 * repeat + j) * 32 + lane)
                pointer -= 32
    return True


def advance(a, depth, slot=3, pre=1):
    pos = blocks(a)
    prev = pos[1]
    # Carry the four flags in the last MMA group of the previous K step.
    # The 6-step loop joins and exits with the identical predicate state.
    # All masks include an instruction advancing the lane offset by 32.
    op = a[pos[2] : pos[2] + 4]
    sub = "add_u32 r244, 0xffffffe0, r244"
    edits = []
    for i in pos[2:-1]:
        assert a[i + 13] == sub
        tail = max(j for j in range(prev, i) if a[j] == "barrier")
        inst = [j for j in range(prev + 15, tail) if a[j].startswith("mma_")]
        assert len(inst) >= depth and depth >= 5
        assert not any(
            re.search(r"\bs(34|38|54|56)\b|\br244\b", t) for t in a[inst[-depth] : i]
        )
        # The same flags started before the first repeat are needed by
        # the tail when there are no repeats. At the loop backedge there
        # are two successors too. Keep the -32 advance at both producers.
        if i in pos[2:8]:
            repl = ["add_u32 r244, 0xffffff60, r244"] if i == pos[slot] else []
            edits.append((i, 15, repl))
            if i == pos[2]:
                for k, t in enumerate(op + [sub]):
                    edits.append((inst[-depth + k], 0, [t]))
            prev = i
            continue
        for k, t in enumerate(op + [sub]):
            edits.append((inst[-depth + k], 0, [t]))
        sel = a[i + 5 : i + 13]
        if pre:
            # At a steady step both previous QK accumulators are dead after
            # the mask. Put the selects before the two new independent MMAs.
            mi = [j for j in range(tail + 1, i) if a[j].startswith("mma_")]
            if len(mi) >= 2:
                assert all(
                    not any(re.search(r"\br" + str(k) + r"\b", a[v]) for v in mi)
                    for k in [int(t.split("r")[1].split(",")[0]) for t in sel]
                )
                edits.append((mi[0], 0, sel[:4]))
                edits.append((mi[1], 0, sel[4:]))
                sel = []
        edits.append((i, 15, sel + ([] if not sel else ["snop 5"])))
        prev = i
    for j, n, t in sorted(edits, reverse=True):
        a[j : j + n] = t
    return a


def assembly(c):
    assert c["grid"] == 28
    a = clone(program, trips=from_size)({})
    pos = blocks(a)
    first = a.index("QKLAsteady:")
    end = a.index("bra_smsks QKLAsteady")
    assert [j for j, i in enumerate(pos) if first < i < end] == list(range(2, 8))
    assert len(pos) == 15
    d = c["depth"]
    when = c.get("slot", 3)
    assert 2 <= when <= 7
    if c.get("ref"):
        early(a, 12, 1)
    elif d:
        assert prove()
        advance(a, d, when, c.get("pre", 1))
        m = a[a.index("QKLAsteady:") : a.index("bra_smsks QKLAsteady")]
        assert sum(t.startswith("csel_b32") for t in m) == 0
        assert sum(t.startswith("cmp_le_i32") for t in m) == 4
        assert m.count("add_u32 r244, 0xffffff60, r244") == 1
        assert m.count("add_u32 r244, 0xffffffe0, r244") == 1
    else:
        assert prove()
        for j in range(7, 1, -1):
            a[pos[j] : pos[j] + 15] = (
                ["add_u32 r244, 0xffffff40, r244"] if j == when else []
            )
    hot_pointers(a, 2)
    labs = [t[:-1] for t in a if t.endswith(":")]
    assert len(labs) == len(set(labs))
    assert all(t.split()[-1] in labs for t in a if t.startswith("bra"))
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(a))
