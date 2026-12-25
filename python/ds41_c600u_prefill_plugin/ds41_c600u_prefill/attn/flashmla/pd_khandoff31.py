"""P11: let PV finish one panel after the producer barrier. The deferred
instructions consume registers only. Both sets of global and scratchpad
fences, and all per-accumulator MMA orders, are preserved. Reorder the
incoming probability loads to avoid clobbering late V/P pairs.
"""

from .pd_vector31 import start, STABLE, g
from collections import Counter, defaultdict
import re


def dest(t):
    return int(t.split()[1][1:-1])


def src(t):
    return tuple(map(lambda s: int(s.strip()[1:]), t.split(",")[1:3]))


def order(a):
    d = defaultdict(list)
    for t in a:
        if t.startswith("mma_"):
            d[dest(t)].append(t)
    return dict(d)


def reflow(before, after, c):
    last = next(i for i, t in enumerate(before) if t == "arrive gvmcnt(5)")
    m = []
    for i in reversed(range(last)):
        if not before[i].startswith("mma_"):
            break
        m.insert(0, before[i])
    assert len(m) in (8, 12)
    take = min(c["cut"], len(m))
    assert 1 <= take <= 12
    pending = m[-take:]
    before = before[: last - take] + before[last:]
    if c["order"] == 1:
        pending.sort(key=lambda q: src(q)[1])
    if c["order"] == 2:
        pending.reverse()
    assert len({dest(t) for t in pending}) == take
    # P0..P3 must be the first four reads ahead of the original
    # bsmcnt(4) wait. Earlier issue of high P is allowed only with a
    # stronger wait. BSM read addresses do not overlap the V ring.
    k = after.index("arrive bsmcnt(4)")
    prefix, tail = after[:k], after[k:]
    p = [t for t in prefix if t.startswith("lds_b64 ")]
    assert len(p) == 8 and prefix[:8] == p
    waves = [p[:4], p[4:]] if not c.get("all") else [p]
    if c.get("all"):
        tail[0] = "arrive bsmcnt(0)"
    jobs = prefix[8:]
    assert len(jobs) == 20 and not any(
        t.startswith(("ldg_b32 r25", "lds")) for t in jobs
    )
    blocked = {r for t in pending for r in src(t)}
    assert blocked.issubset({dest(t) for t in p})
    used = {r for t in pending for r0 in (*src(t),) for r in (r0, r0 + 1)}
    for t in jobs:
        assert not (used & set(int(v) for v in re.findall(r"\br(\d+)\b", t))), (used, t)
    live = Counter(r for t in pending for r in src(t))
    fresh = []
    # Each incoming read must follow the last read of the outgoing
    # register pair. MACA preserves this same WAR ordering within a stage.
    for step in range(len(pending) + 1):
        while waves:
            ready = [t for t in waves[0] if live[dest(t)] == 0]
            if not ready:
                break
            for t in ready:
                fresh.append(t)
                waves[0].remove(t)
            if not waves[0]:
                waves.pop(0)
        if step == len(pending):
            break
        v = pending[step]
        fresh.append(v)
        for r in src(v):
            live[r] -= 1
        n = c["rate"]
        fresh += jobs[:n]
        jobs = jobs[n:]
    assert not waves
    fresh += jobs
    # Preserve the scalar mode delay and adjust only the schedule of
    # register-only math around independent lookahead instructions.
    assert all(live[r] == 0 for r in live)
    assert Counter(fresh) == Counter(prefix + pending)
    return before, fresh + tail


def assembly(c):
    a, o = start(c)
    i = a.index("PVLAsteady:") + 1
    j = a.index("sadd_co_i32 s18, -1, s18", i)
    seq = a[i:j]
    prev = 0
    blocks = []
    for h, t in enumerate(seq):
        if t == "barrier":
            blocks.append(seq[prev : h + 1])
            prev = h + 1
    assert len(blocks) == 6 and not seq[prev:]
    for k in range(5):
        if c.get("odd") and k % 2 == 1:
            continue
        blocks[k], blocks[k + 1] = reflow(blocks[k], blocks[k + 1], c)
    new = sum(blocks, [])
    assert order(new) == order(seq)
    assert [s for s in new if s.startswith(("ldg_", "sts_", "lds_b64_trans"))] == [
        s for s in seq if s.startswith(("ldg_", "sts_", "lds_b64_trans"))
    ]
    assert Counter(t for t in seq if not t.startswith("arrive ")) == Counter(
        t for t in new if not t.startswith("arrive ")
    )
    a[i:j] = new
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(a))
