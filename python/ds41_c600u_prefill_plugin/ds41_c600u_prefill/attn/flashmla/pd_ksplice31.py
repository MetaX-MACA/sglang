"""P12. Redistribute QK normalization between consecutive score panels.
No value crosses a row boundary. The arithmetic order, every max, both
dot products and corresponding barriers are retained.
"""

from .pd_vector31 import start, STABLE, g
from .pd_kpriority31 import front
from .pd_kstagger31 import skew
from collections import Counter
import re


def hop(before, after, c):
    soft = []
    body = []
    for t in after:
        if t.startswith(
            (
                "snop 2",
                "sts_b64 ",
                "pk_fma_f32 ",
                "max_f32 ",
                "exp_f32 ",
                "add_f32 ",
                "perm_b32 ",
            )
        ) or ("0x8000" in t and t.startswith("add_u32 ")):
            soft.append(t)
        else:
            body.append(t)
    assert len(soft) == 42 and all(t.startswith("exp_f32") for t in soft[12:20])
    assert all(t.startswith("max_f32") for t in soft[:8])
    assert before[-3:] == ["arrive gvmcnt(5)", "arrive bsmcnt(0)", "barrier"]
    # Only the old QK fragment, max, and softmax registers change.
    regs = lambda v: set(int(k) for t in v for k in re.findall(r"\br(\d+)\b", t))
    assert regs(soft).intersection(regs(body)) <= set([228, 229])
    n = c["carry"]
    assert 1 <= n <= 28
    suffix = soft[n:]
    earlier = soft[:n]
    fence = c["fence"]
    assert 0 <= fence <= 2
    span = before[: -3 + fence]
    end = before[-3 + fence :]
    pad = c.get("pad", 1)
    if pad:
        span += ["snop 5"] * pad
    for j, t in enumerate(earlier):
        if j >= 2 and j < 8 and j % 2 == 0 and c.get("maxgap", 0):
            span += ["snop 2"]
        if j == 12 and c.get("expgap", 0):
            span += ["snop 2"]
        span.append(t)
    if not c.get("phase"):
        for t in earlier:
            after.remove(t)
    else:
        where = [i for i, t in enumerate(body) if t.startswith("mma_")]
        assert len(where) == 64
        base = c["phase"]
        for j, t in reversed(list(enumerate(suffix))):
            body.insert(where[base + j], t)
        after = body
    return span + end, after


def tune(a, o, c):
    if c.get("priority"):
        e = a.index("bra_smsks PVLrow")
        bs = [j for j in range(e) if a[j] == "barrier"][-9:]
        i, j = bs[2] + 1, bs[3]
        a[i:j] = front(a[i:j], 0, 0, 6, 1, 0)
    if "lead" in c:
        i = a.index("PVLAsteady:") + 1
        for _ in range(6):
            j = a.index("barrier", i) + 1
            t = skew(
                a[i:j],
                dict(
                    lanes=c.get("lanes", 4),
                    block=c.get("block", 1),
                    start=c["lead"],
                    pace=c["pace"],
                    flush=c.get("flush", 99),
                ),
            )
            a[i:j] = t
            i += len(t)
        assert a[i] == "sadd_co_i32 s18, -1, s18"
    if c.get("carry"):
        i = a.index("QKLAsteady:") + 1
        j = a.index("sadd_co_i32 s18, -1, s18", i)
        seq = a[i:j]
        blocks = []
        h = 0
        for r, t in enumerate(seq):
            if t == "barrier":
                blocks.append(seq[h : r + 1])
                h = r + 1
        assert len(blocks) == 6 and h == len(seq)
        for k in range(5):
            blocks[k], blocks[k + 1] = hop(blocks[k], blocks[k + 1], c)
        updated = sum(blocks, [])
        assert Counter(seq) - Counter(updated) == Counter()
        assert all(t.startswith("snop ") for t in Counter(updated) - Counter(seq))
        for prefix in ("ld", "st", "mma_", "arrive", "max_", "pk_", "exp_", "add_f"):
            assert [v for v in seq if v.startswith(prefix)] == [
                v for v in updated if v.startswith(prefix)
            ]
        a[i:j] = updated
    if "norm" in c:
        o.update(**c["norm"], log=True)
        a = g.normearly(a[:], o)
        if o.get("move", -1) >= 0:
            o.update(ahead=0)
            a = g.finishnorm(a, o)
    return a


def assembly(c):
    a, o = start(c)
    a = tune(a, o, c)
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(a))
