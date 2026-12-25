"""P-only fixed width per launch with an exact causal predicate per score.
q and v use the ordinary layout. Width counts actual MMAs, not useful keys.
Span mask and initial position use the two scalar fields at offset 0x40.
"""

import re
from .pd_maskpanel31 import base, begin, masks, STABLE, g
from .pd_short31 import program


def shape(span, r):
    if span not in (16, 32, 64, 128, 256, 512, 1024, 2048) or r not in (0, 1, 2):
        raise ValueError((span, r))
    max_len = min(128, 8 * span) + (min(512, 8 * span // r) if r else 0)
    return next(t for t in (4, 8, 14, 20) if max_len <= t * 32)


def setup(r, block, nextrow):
    init = begin(dict(span=64, ratio=r or 2, rank=0, block=block), nextrow)
    assert init[1] == "sand_b32 s38, 0x3f, s38" and init[3] == "sadd_co_u32 s38, 1, s38"
    init[1] = "sand_b32 s38, s46, s38"
    init[3] = "sadd_co_u32 s38, s47, s38"
    if not r:
        i = init.index("shr_b32 r242, 7, r243")
        init[4:i] = ["smin_u32 s38, 128, s38"]
    return init


def bare(r, tiles):
    assert r in (0, 1, 2) and (tiles == 4) == (r == 0)
    if tiles == 4:
        return program(dict(grid=28, stores=16))
    return base(tiles)


def produce(conf):
    tiles = conf["tiles"]
    r = conf["ratio"]
    block = conf["block"]
    a = bare(r, tiles)
    assert "ldu_b256 s40, s0, 0x28" in a and not any(
        re.search(r"\bs(46|47)\b", t) for t in a
    )
    e = a.index("bra_smsks QKLrow")
    pos = [
        j
        for j, t in enumerate(a[:e])
        if t in ("max_f32 r209, r209, r192", "max_f32 r209, r209, r200")
    ]
    assert len(pos) == min(14, tiles) + 1
    assert not any(re.search(r"\br(242|244)\b", t) for t in a[pos[0] : e])
    assert not any(
        re.search(r"\bs(34|35|38|39|54|55|56|57)\b", t) for t in a[pos[0] : e]
    )
    for j, i in reversed(list(enumerate(pos))):
        k = int(a[i].rsplit("r", 1)[1])
        assert k == 192 + j % 2 * 8
        ops = masks(conf, k)
        if conf.get("pad") is not None:
            v = conf["pad"]
            assert v in (0, 1, 2, 3, 4)
            ops = [f"snop {v}" if t == "snop 5" else t for t in ops]
        part = setup(r, block, j > 0) if j in (0, len(pos) - 1) else []
        a[i:i] = part + ops
    return a


def assembly(conf):
    return (
        (STABLE / "envelope.s.in")
        .read_text()
        .replace("@MAIN_BODY@", g.emit(produce(conf)))
    )
