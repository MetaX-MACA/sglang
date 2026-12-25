"""Pipeline the final two KV lookahead loads in one last stage.
Tile counts and the caller's index schedule are unchanged from the tested
six-band and nine-band prototypes. The input pitch is always 640 indices.
"""

from .pd_alt631 import g, STABLE, sequence as six
from .pd_nine31 import sequence as nine
import re


def merged(seq, release=0):
    seq = list(seq)
    matches = 0
    for kind in ("PV", "QK"):
        for end in reversed(
            [i for i, t in enumerate(seq) if t == "bra_smsks " + kind + "Lrow"]
        ):
            h, b, e = [i for i in range(end) if seq[i] == "barrier"][-3:]
            if seq[b + 1] != "add_u32 r245, 0x80, r245":
                continue
            assert seq[b + 2] == "shl_add_u32 r224, 10, r247, r246"
            assert seq[e - 2 : e + 1] == seq[b - 2 : b + 1] == g.back(0)
            assert sum(s.startswith("mma_") for s in seq[b:e]) == 0
            v = seq.index("smov_b32 md, s19", h + 1, b) + 1
            assert all(g.setmd(0, j) in seq[h:v] for j in range(4))
            assert all(g.setmd(1, j) in seq[b:e] for j in range(4))
            assert not any(re.search(r"\br(22[4-7]|24[5-8])\b", s) for s in seq[v:b])
            assert not any("md," in t for t in seq[v:b])
            assert sum(t.startswith("stg_b128") for t in seq[v:b]) == (
                16 if kind == "PV" else 0
            )
            # D5 finished reading V1 before the barrier. D6 consumes V2 while
            # filling slots 0/1. The writeback transpose uses the upper 32 KiB.
            seq[v : e + 1] = (
                seq[b + 1 : e - 2]
                + seq[v : b - 2]
                + g.back(release if kind == "PV" else 0)
            )
            matches += 1
    assert matches in (2, 4)
    return seq


def assembly(n=6, release=0):
    assert n in (6, 9) and release in (0, 16)
    seq = merged((six if n == 6 else nine)(), release)
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(seq))
