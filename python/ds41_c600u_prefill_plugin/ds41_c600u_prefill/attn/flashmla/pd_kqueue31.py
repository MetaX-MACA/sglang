"""P11: work lists for the causal CTA loop. Upper 22 bits hold the next
row ID, lower 10 bits the original count. Each list starts at blockIdx.x.
The 0x50 pointer is private to the main launch. The numerical checker
continues to see the original int32 counts. There are no Q/KV permutations.
"""

from .pd_bow31 import assembly as original, g, STABLE
from .pd_ragplan31 import clone
import re, heapq


def width(k, levels):
    if levels == 9:
        return max(128, (k + 63) // 64 * 64)
    return next(v for v in (128, 256, 320, 448, 512, 640) if v >= k)


def order(counts, base=120, levels=6, mode="lpt"):
    n = len(counts)
    assert 1 <= n <= 2048 and 1 <= min(counts) <= max(counts) <= 640
    m = min(28, n)
    cost = [base + width(v, levels) for v in counts]
    ref = [list(range(j, n, m)) for j in range(m)]

    def load(rows):
        return [sum(cost[j] for j in r) for r in rows]

    rows = [[j] for j in range(m)]
    if mode != "grid":
        q = [(cost[j], j) for j in range(m)]
        heapq.heapify(q)
        for u in sorted(range(m, n), key=lambda x: -cost[x]):
            val, slot = q[0]
            rows[slot].append(u)
            heapq.heapreplace(q, (val + cost[u], slot))
        if mode.startswith("opt"):
            # Exchange just one job per move, never changing the head.
            # Strictly reduce the sum of squared CTA times.
            load1 = load(rows)
            for _ in range(64):
                found = False
                for a in sorted(range(m), key=lambda k: -load1[k]):
                    for b in sorted(range(m), key=load1.__getitem__):
                        space = load1[a] - load1[b]
                        if space <= 32:
                            break
                        best = None
                        for x in rows[a][1:]:
                            for y in rows[b][1:] + [-1]:
                                tx = cost[x] - (0 if y < 0 else cost[y])
                                if 0 < tx < space:
                                    val = abs(2 * tx - space)
                                    if best is None or val < best[0]:
                                        best = (val, x, y, tx)
                        if best is None:
                            continue
                        _, x, y, tx = best
                        rows[a].remove(x)
                        rows[b].append(x)
                        if y >= 0:
                            rows[a].append(y)
                            rows[b].remove(y)
                        load1[a] -= tx
                        load1[b] += tx
                        found = True
                        break
                    if found:
                        break
                if not found:
                    break
        if mode in ("opts", "lpts"):
            for row in rows:
                row[1:] = sorted(row[1:])
        if mode == "reverse":
            for row in rows:
                row[1:] = list(reversed(row[1:]))
    else:
        rows = ref
    before = max(load(ref))
    after = max(load(rows))
    encoded = [None] * n
    for j, r in enumerate(rows):
        assert r[0] == j
        for x, y in zip(r, r[1:] + [n]):
            assert encoded[x] is None and 0 <= x < n and 0 <= y <= n and x != y
            encoded[x] = int(counts[x]) + (y << 10)
    assert all(v is not None for v in encoded)
    flatten = []
    for i in range(m):
        while i < n:
            assert len(flatten) < n and (encoded[i] & 1023) == counts[i]
            flatten.append(i)
            i = encoded[i] >> 10
        assert i == n
    assert sorted(flatten) == list(range(n))
    return encoded, before, after


class Grab:
    def emit(self, v):
        self.seq = v
        return "X"


def assembly(c):
    assert c.get("grid", 28) == 28
    levels = c.get("levels", 6)
    upper = c.get("limit", 640)
    t = Grab()
    clone(original, g=t)(levels, 2, 1, upper)
    a = t.seq
    assert not any(re.search(r"\bs33\b", s) for s in a)
    # s32 is a single role scalar, never an implicit pair here.
    assert all(
        x in ("scmp_eq_u32 0, s32", "rfl_b32 s32, r10")
        for x in a
        if re.search(r"\bs32\b", x)
    )
    # Load the private main-kernel length list at offset 0x50. Keep the
    # source hint at 0x40 intact for the original numerical guard.
    x = a.index("ldu_b256 s40, s0, 0x28")
    a[x : x + 1] = [
        "ldu_b128 s40, s0, 0x28",
        "ldu_b64 s44, s0, 0x38",
        "ldu_b64 s46, s0, 0x50",
    ]
    for role in ("QK", "PV"):
        x = a.index(role + "Lrow:") + 1
        if role == "PV":
            assert a[x : x + 2] == ["rfl_b32 s58, r252", "snop 5"]
            x += 2
        a[x:x] = ["sshr_b32 s33, 10, s58", "sand_b32 s58, 0x3ff, s58", "snop 5"]
    edits = {
        # Branch condition on the actual next row. An exhausted list loads
        # KV and Q only from its own last row, reusing the original selects.
        "add_u32 r252, 28, r252": ["mov_b32 r252, s33"],
        "add_u32 r253, 0x10e80, r245": [
            "and_b32 r253, 127, r245",
            "shl_add_u32 r253, 11, s33, r253",
            "shl_add_u32 r253, 9, s33, r253",
        ],
        "add_u32 r252, 0x1c0000, r247": [
            "and_b32 r252, 0xffff, r247",
            "shl_add_u32 r252, 16, s33, r252",
        ],
        "sadd_co_u32 s39, 28, s4": ["smov_b32 s39, s33"],
        "sadd_co_u32 s4, 28, s4": ["smov_b32 s4, s33"],
    }
    times = 4 if levels == 6 else 6
    for key in edits:
        assert a.count(key) == times, (key, a.count(key), times)
    edits["rfl_b32 s58, r242"] = ["rfl_b32 s58, r242", "and_b32 r242, 0x3ff, r242"]
    out = [v for u in a for v in edits.get(u, [u])]
    assert sum(t == "rfl_b32 s58, r242" for t in out) == times // 2 + 1
    assert not any(t in edits and t != "rfl_b32 s58, r242" for t in out)
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(out))
