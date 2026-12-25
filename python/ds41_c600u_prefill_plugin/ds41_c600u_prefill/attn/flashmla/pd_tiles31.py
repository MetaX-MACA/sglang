"""Generate the short, exact-slab kernels and alternative P group counts."""

import hashlib
from pathlib import Path

BASE = Path(__file__).resolve().parent
STABLE = BASE
from . import generate31 as g


def generate(key="direct3", grid=56, tiles=20, unroll=False):
    assert key in ("direct", "direct3", "panel4", "overlap")
    assert 1 <= grid <= 896 and tiles in (8, 14, 20)
    flags = g.schedules()[key]
    o = g.opts(flags, grid)
    seq = g.xcode(o)
    if flags.get("rot"):
        seq = g.stage8(seq, dict(o, early=8))
    if flags.get("std"):
        seq = g.plainoutput(g.qbankinput(seq, o))
    if grid == 56:
        assert seq == g.instructions(key)
    loops = (tiles - 8) // 6
    for role in ("PV", "QK"):
        i = seq.index(role + "Lrow:") + 1
        assert seq[i] == "smov_b32 s18, 2"
        a = seq.index(role + "LAsteady:")
        b = seq.index("sadd_co_i32 s18, -1, s18", a)
        c = seq.index("bra_smsks " + role + "LAsteady", b)
        if loops < 2 or unroll:
            seq[a : c + 1] = seq[a + 1 : b] * loops
            seq.pop(i)
    pitch = tiles * 128
    for source, dest, count in [
        ("mul_u32 r1, 0xa00, r1", f"mul_u32 r1, {pitch:#x}, r1", 1),
        (
            f"add_u32 r253, {grid * 2560 - 19 * 128:#x}, r245",
            f"add_u32 r253, {grid * pitch - (tiles - 1) * 128:#x}, r245",
            2,
        ),
        (
            "add_u32 r245, 0xfffff680, r245",
            f"add_u32 r245, {2**32 - (tiles - 1) * 128:#x}, r245",
            2,
        ),
    ]:
        assert seq.count(source) == count, (source, seq.count(source))
        seq = [dest if t == source else t for t in seq]
    text = (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(seq))
    if grid == 56 and tiles == 20 and not unroll:
        assert text == g.assembly(key)
    return text


def digest(src):
    return hashlib.sha256(src.encode()).hexdigest()


if __name__ == "__main__":
    for grid in [28, 56, 112]:
        for n in (8, 14, 20):
            x = generate(grid=grid, tiles=n)
            print(grid, n, len(x.splitlines()), digest(x))
