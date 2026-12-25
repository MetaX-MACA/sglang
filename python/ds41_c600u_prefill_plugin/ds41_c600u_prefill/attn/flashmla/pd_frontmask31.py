"""Overlap mask generation with QK work. For a row of 640 keys allow
the unmasked QK loop to run until its next row's recorded count is needed.
The PV phase consumes the exact same number of staged panels in both modes.
"""

from .pd_rows31 import program as rows, masks, g, STABLE
from .pd_panelmap31 import program as panels
import re


def blocks(a):
    e = a.index("bra_smsks QKLrow")
    pos = [j for j, t in enumerate(a[:e]) if t == "cmp_le_i32 s34, r244, 0"]
    for i in pos:
        word = a[i + 15]
        assert word in ("max_f32 r209, r209, r192", "max_f32 r209, r209, r200")
        assert a[i : i + 15] == masks({"block": True}, int(word.split("r")[-1]))
    return pos


def early(a, depth, pre=1):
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


def fullrow(a):
    row = "QKLrow:"
    extra = rows(dict(tiles=20))
    pos = blocks(extra)
    assert len(pos) == 15
    for p in pos[-2:0:-1]:
        del extra[p : p + 15]
    sub = extra[extra.index(row) + 1 : extra.index("bra_smsks QKLrow") + 3]
    assert sub[:1] == ["smov_b32 s18, 2"] and sub[-2:] == ["arrive 0", "endk"]
    assert len([t for t in sub if t == "cmp_le_i32 s34, r244, 0"]) == 1
    assert all("s58" not in t for t in sub)
    sub = [x.replace("QKLAsteady", "QKLAfull") for x in sub]
    q = a.index(row) + 1
    a[q:q] = ["scmp_eq_u32 640, s58", "snop 5", "bra_smsks QKLdense"]
    a += ["QKLdense:"] + sub
    init = [j for j, t in enumerate(a) if t == "shr_b32 r252, 7, r243"]
    assert len(init) == 3
    for j in reversed(init):
        a.insert(j, "rfl_b32 s58, r242")
    return a


def assembly(tiles=0, copy=True, depth=12, pre=1):
    a = panels({}) if tiles == 0 else rows(dict(tiles=tiles))
    if depth:
        early(a, depth, pre)
    if copy:
        assert tiles in (0, 20)
        fullrow(a)
    labs = [s[:-1] for s in a if s.endswith(":")]
    assert len(set(labs)) == len(labs)
    assert all(t.split()[-1] in labs for t in a if t.startswith("bra"))
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(a))
