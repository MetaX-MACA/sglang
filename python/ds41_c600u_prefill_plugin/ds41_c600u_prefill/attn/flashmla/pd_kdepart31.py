"""P11 terminal row: all waves know there is no next row. Stop fetching
that row, eliminate the next two QK tiles, and let the PV waves finish the
current row using the exact FP32 accumulator chain and original output swizzle.
"""

from .pd_kqueue31 import Grab, clone, original, g, STABLE
import re
from .pd_kqueue31 import assembly as queue
from .pd_vector31 import start
from .pd_kout31 import proof


def terminal_output(c):
    proof()
    o = g.opts(g.schedules()["direct3"], 28)
    vals = g.dualpack(o)[1]
    assert len(vals) == 192
    # Four groups of 16 heads, four V waves, two 128-byte halves per wave.
    head = [
        "and_b32 r56, 63, r255",
        "and_b32 r57, 15, r255",
        "and_b32 r32, 0x30, r56",
        "and_b32 r58, 16, r56",
        "shl_add_u32 r32, 7, r249, r32",
        "shl_add_u32 r32, 10, r57, r32",
        "shl_add_u32 r32, 16, s4, r32",
        "cmp_eq_u32 s34, 0, r58",
    ]
    head += [f"add_u32 r{32 + j}, {16384 * j:#x}, r32" for j in range(1, 4)]

    def swap(half):
        src = 0 if half else 192
        dst = 64 if half else 0
        return [
            f"csel_b32 r{dst + j}, r{src + j}, r{src + (j ^ 2)}, s34" for j in range(32)
        ]

    def stores(half):
        base = 64 if half else 0
        return [
            f"stg_b128 s2, r{32 + h}, {128 * half + 64 * k:#x}, r{base + 8 * h + 4 * k} devc"
            for h in range(4)
            for k in range(2)
        ]

    return (
        vals[:96]
        + head
        + swap(0)
        + vals[96:112]
        + stores(0)
        + vals[112:]
        + ["snop 5"]
        + swap(1)
        + ["snop 5"]
        + stores(1)
    )


def build(seq, c):
    code = seq[:]
    chain = c.get("chain", False)
    if not chain:
        assert not any(re.search(r"\bs33\b", t) for t in code)
    at = [
        j for j, s in enumerate(code) if s in ("bra_smsks QKLrow", "bra_smsks PVLrow")
    ]
    assert len(at) in (2, 4, 6)
    n = c["cut"]
    assert 2 <= n <= 5
    for k, end in reversed(list(enumerate(at))):
        pv = code[end] == "bra_smsks PVLrow"
        lab = "PVDone" + str(k) if pv else "QKDone" + str(k)
        assert code[end + 1 : end + 3] == ["arrive 0", "endk"]
        bs = [i for i in range(end) if code[i] == "barrier"][-(n + 1) :]
        start = bs[0] + 1
        if n == 5:
            labels = [i for i in range(start, bs[1]) if code[i].endswith(":")]
            if labels:
                start = labels[-1] + 1
        blocks = [code[b + 1 : e] for b, e in zip(bs, bs[1:])]
        blocks[0] = code[start : bs[1]]
        if n == 5:
            # All three in-flight KV tiles are already resident. The only
            # carried loads are the reads of K/V matching the last column.
            assert sum(t.startswith("mma_") for t in blocks[0]) == 64
        branch = [
            "sadd_co_u32 s33, 28, s4",
            "scmp_gt_u32 s5, s33",
            "snop 5",
            "bra_smskz " + lab,
        ]
        if chain:
            branch = branch[1:]
        drains = [lab + ":"]
        for step, block in enumerate(blocks, 23 - n):
            assert not any(
                t.startswith("bra") and not t.startswith("bra_xmskz PVLrest")
                for t in block
            )
            # Both roles still reach the probability/stats barrier.
            if not pv and step >= 21:
                assert not any(t.startswith("stg_") for t in block)
                continue
            count = sum(t.startswith("mma_") for t in block)
            assert count == (0 if (not pv and step == 20) or step == 22 else 64)
            assert all(
                ("s40," in t or "s42," in t or "s44," in t or "s46," in t)
                for t in block
                if t.startswith("ldg_")
            )
            if pv and step >= 20:
                assert sum(t.startswith("lds_b64_trans_") for t in block) in (0, 16, 32)
            if not pv and step >= 19:
                assert not any(
                    t.startswith("lds_") and not t.startswith("lds_b128") for t in block
                )
            assert (
                block[-2].startswith("arrive gvmcnt")
                and block[-1] == "arrive bsmcnt(0)"
            )
            keep = []
            for t in block[:-2]:
                if t.startswith(("ldg_", "smov_b32 md,")):
                    continue
                if not pv and step >= 19 and t.startswith("lds_b128 "):
                    continue
                if pv and step >= 20 and t.startswith("lds_b64_trans_"):
                    continue
                if t.startswith("arrive gvmcnt"):
                    continue
                if t.startswith("arrive bsmcnt") and step >= 20:
                    t = "arrive bsmcnt(0)"
                if "PVLrest" in t:
                    t = re.sub(r"PVLrest\w*", lab + "Stats", t)
                if c.get("lean"):
                    if re.match(
                        r"^(shl_add_u32|add_u32|and_b32|mov_b32) r(245|246|247|248),", t
                    ):
                        continue
                    if re.match(
                        r"^(shl_add_u32|add_u32) r22[4-7], (10|0x[123]00), r(24[78]|224)",
                        t,
                    ):
                        continue
                    if (
                        not pv
                        and step >= 19
                        and re.match(r"^add_u32 r(21[6-9]|22[0-3]), .*r247$", t)
                    ):
                        continue
                keep.append(t)
            assert sum(t.startswith("mma_") for t in keep) == count
            if step <= 20:
                keep += ["arrive bsmcnt(0)", "barrier"]
            elif step == 21:
                keep += ["arrive bsmcnt(0)"]
            if step == 22 and c.get("vector"):
                assert pv
                keep = terminal_output(c)
            drains += keep
        assert drains.count("barrier") == n - 2
        assert sum(t.startswith("stg_b128 ") for t in drains) == 16 * pv
        assert sum(t.startswith("stg_b32 ") for t in drains) == 2 * pv
        drains += ["arrive 0", "endk"]
        code[end + 3 : end + 3] = drains
        code[start:start] = branch
    labels = [t[:-1] for t in code if t.endswith(":")]
    assert len(labels) == len(set(labels))
    assert all(t.split()[-1] in labels for t in code if t.startswith("bra"))
    return code


def assembly(c):
    grab = Grab()
    if c.get("chain"):
        clone(queue, g=grab)(c)
    else:
        clone(original, g=grab)(c.get("levels", 6), 2, 1, c.get("limit", 640))
    seq = build(grab.seq, c) if c.get("cut", 0) else grab.seq
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(seq))


if __name__ == "__main__":
    for n in [6, 9]:
        for chain in [True, False]:
            for cut in [4, 5]:
                print(
                    n,
                    chain,
                    cut,
                    len(assembly(dict(levels=n, cut=cut, chain=chain, vector=1))),
                )
