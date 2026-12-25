"""Variable-length rows with a 640-index stride. Prefetch the next CTA length
in both roles before the last five independent reads. Avoid a second request
at the top of the row loop. No order or address changes to the logits.
"""

import re
from .pd_overlap631 import merged, six, nine, g, STABLE
from .pd_rows31 import read
from .pd_frontmask31 import early
from .pd_rowtrips31 import from_size


def hot_pointers(a, phase):
    # QK already knows the current length in r242 before applying its
    # first mask. Save the lane value before replacing it by -infinity.
    def splice(role, replace):
        p = a.index(role + "Lrow:") + 1
        old = from_size(role)[:7]
        assert a[p : p + len(old)] == old
        a[p : p + len(old)] = replace

    splice("QK", [])
    for p in reversed([j for j, s in enumerate(a) if s == "shr_b32 r252, 7, r243"]):
        assert "sub_i32 r244, r242, r244" in a[p : p + 8]
        a.insert(p, "rfl_b32 s58, r242")
    if phase == 1:
        return
    # PV keeps the LDS base in r244 across *all* iterations. r252 is
    # scratch after the last MMA and the first thing written on row entry.
    # Replace the old row-entry load, using the same destination register.
    splice("PV", ["rfl_b32 s58, r252", "snop 5"])
    init = a.index("LpvSink:") + 1
    assert a[init + 4] == "arrive gvmcnt(0)"
    assert not any(
        re.search(r"\br252\b", t)
        for t in a[a.index("LpvD1:") : a.index("bra_smskz PVLrow")]
    )

    def pv_read(nextrow):
        v = [
            t.replace("ldg_b32 r242", "ldg_b32 r252").replace("r244", "r252")
            for t in read(nextrow)
        ]
        assert not any("r244" in t for t in v)
        return v

    a[init:init] = pv_read(False)[:-1]
    for end in reversed([j for j, s in enumerate(a) if s == "bra_smsks PVLrow"]):
        w, e = [j for j, t in enumerate(a[:end]) if t == "barrier"][-2:]
        segment = a[w + 1 : e - 2]
        assert a[e - 2] in ("arrive gvmcnt(21)", "arrive gvmcnt(16)")
        assert sum(t.startswith(("ldg_", "stg_")) for t in segment) >= int(
            a[e - 2].split("(")[1][:-1]
        )
        assert not any(re.search(r"\b(r252|r253|s38|s39)\b", t) for t in a[w + 1 : end])
        assert not any(re.search(r"^(lds|ldg)\S+ r(249|250|251),", t) for t in segment)
        assert not any(t.startswith("bra") for t in segment)
        a[w + 1 : w + 1] = pv_read(True)


def narrow(a, levels, maxlen):
    # This version only accepts a caller-proved maximum. Keep the branch
    # before any PV or QK row work. All inactive indices remain sanitized.
    assert levels in (6, 9) and maxlen in (128, 192, 256, 320, 384, 448)
    assert levels == 9 or maxlen not in (192, 384)
    for role in ("QK", "PV"):
        m = a.index(role + "Lrow:") + 1
        t = a.index(role + "Known:") + 1
        pos = a.index("smov_b32 s59, 0", m, t)
        assert pos - m >= 6
        entries = []

        def cond(v, name):
            entries.extend(
                [
                    "scmp_gt_u32 " + str(v + 1) + ", s58",
                    "snop 5",
                    "bra_smsks " + role + name,
                ]
            )

        if maxlen == 128:
            entries = ["bra " + role + "Tiny"]
        else:
            cond(128, "Tiny")
            if levels == 9:
                if maxlen == 192:
                    entries += ["bra " + role + "MidTiny"]
                else:
                    cond(192, "MidTiny")
            if maxlen >= 256:
                entries += ["smov_b32 s18, 0", "smov_b32 s59, 0"]
                if maxlen > 256:
                    cond(256, "Known")
                    entries += ["smov_b32 s59, 1"]
                if maxlen > 320:
                    cond(320, "Known")
                    if levels == 9:
                        entries += ["smov_b32 s59, 2"]
                if maxlen == 448:
                    if levels == 9:
                        cond(384, "Known")
                    entries += ["smov_b32 s18, 1", "smov_b32 s59, 0"]
        a[pos - 6 : t] = entries + [role + "Known:"]


def assembly(levels=6, phase=2, overlap=1, maxlen=640):
    assert levels in (6, 9) and phase in (0, 1, 2)
    a = merged((six if levels == 6 else nine)(), 16)
    if overlap:
        early(a, 12, 1)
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
    if phase:
        hot_pointers(a, phase)
    if maxlen < 640:
        narrow(a, levels, maxlen)
    labels = {x[:-1] for x in a if x.endswith(":")}
    assert len(labels) == sum(x.endswith(":") for x in a)
    assert all(t.split()[-1] in labels for t in a if t.startswith("bra"))
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(a))
