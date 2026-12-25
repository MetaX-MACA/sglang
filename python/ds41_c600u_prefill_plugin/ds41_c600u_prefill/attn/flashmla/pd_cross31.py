"""Allow QK(2) and P(1) of the incoming row to overlap PV writeback.

K2 is in registers at C22. Its shared slot cannot be reused for G2S(5) until
the PV waves have acquired V2. No K3 read or slot-2 overwrite crosses that
barrier. The prologue has already performed its own initial synchronization.
"""

from collections import Counter
from .pd_fold31 import start, fold_q, g, STABLE


def crossing(a, c):
    row = a.index("QKLrow:")
    hi = a.index("QKLAsteady:")
    e = a.index("bra_smsks QKLrow")
    assert a[hi - 3 : hi] == g.back(5)
    assert a[e - 6 : e - 3] == g.back(5)
    assert a[e - 3].startswith("sadd_co_u32 s4") and a[e - 2 : e] == [
        "scmp_gt_u32 s5, s4",
        "snop 5",
    ]
    assert not any("s38" in t for t in a[:e])
    seq = a[row + 1 : hi - 3]
    assert seq[0].startswith("smov_b32 s18,")
    assert sum(t.startswith("mma_") for t in seq) == 64
    assert sum(t.startswith("lds_b128") for t in seq) == 16
    assert sum(t.startswith("ldg_b128") for t in seq) == 4
    assert sum(t.startswith("sts_b64 r243, 0x3") for t in seq) == 2
    # All retained data are per wave and the inactive P half of the ring.
    stop = c.get("stop", 64)
    if stop < 64:
        r = [j for j, t in enumerate(seq) if t.startswith("mma_")][stop]
    else:
        r = len(seq)
    front = []
    carry = []
    for t in seq[:r]:
        if t.startswith(("lds_b128", "ldg_b128", "smov_b32 md")):
            carry.append(t)
        else:
            front.append(t)
    tail = seq[r:]
    assert Counter(seq) == Counter(front + carry + tail)
    assert not any(t.startswith(("lds_", "ldg_b128")) for t in front)
    if c.get("gather", 0) and stop >= 56:
        late = [t for t in carry if not t.startswith("lds_b128")]
        ls = [t for t in carry if t.startswith("lds_b128")]
        carry = []
        while ls or late:
            if late:
                carry.append(late.pop(0))
            for j in range(c["gather"]):
                if ls:
                    carry.append(ls.pop(0))
    late = []
    for t in carry + tail:
        if late and late[-1].startswith("smov_b32 md") and t.startswith("ldg_b128"):
            late += ["snop 0"]
        late += [t]
    pro = ["smov_b32 s38, 0", "snop 5", "QKLrow:"] + front
    handoff = (
        [
            "scmp_eq_u32 0, s38",
            "snop 5",
            "bra_smsks QKFirst",
            "arrive bsmcnt(0)",
            "barrier",
        ]
        + a[e - 3 : e]
        + ["bra_smskz QKExit", "QKFirst:"]
    )
    bridge = ["smov_b32 s38, 1", "snop 5", "bra QKLrow", "QKExit:"]
    result = a[:row] + pro + handoff + late + a[hi - 3 : e - 4] + bridge + a[e + 1 :]
    assert result.count("barrier") == a.count("barrier")
    assert result.count("arrive gvmcnt(5)") == a.count("arrive gvmcnt(5)")
    assert result.count("endk") == a.count("endk")
    return result


def assembly(c):
    a, o = start(c)
    if c.get("fold"):
        a = fold_q(a, c)
    if c.get("cross", True):
        a = crossing(a, c)
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(a))


def population(family):
    if family == "probe":
        return [
            dict(grid=28, stop=s, fold=f)
            for f in [False, True]
            for s in [0, 16, 32, 48, 64]
        ] + [dict(grid=28, cross=False, fold=f) for f in [False, True]]
    if family == "cross":
        return [
            dict(grid=28, stop=s, fold=f, gather=h, args=dict(lead=i, gap=j))
            for f in (True, False)
            for s, h in [(32, 0), (48, 0), (56, 1), (64, 0), (64, 1), (64, 2)]
            for i, j in [
                (0, 0),
                (0, 8),
                (4, 4),
                (6, 2),
                (8, 8),
                (10, 0),
                (10, 8),
                (12, 8),
                (12, 4),
                (14, 2),
            ]
        ]
    raise KeyError(family)


if __name__ == "__main__":
    for c in population("probe"):
        print(c, len(assembly(c)))
