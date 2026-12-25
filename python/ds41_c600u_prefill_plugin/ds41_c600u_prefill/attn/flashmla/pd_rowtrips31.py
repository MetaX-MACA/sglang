"""Private image for an exact per-row stage count at a fixed 640-key pitch."""

from .pd_panelmap31 import program, g, STABLE
from .pd_ragplan31 import clone


def from_size(role):
    # r252 has finished computing the next persistent row address. For PV
    # its next use is an overwriting LDS load, for QK a new lane calculation.
    # s46:s47 is the validated, padded int32 length pointer of Rows.
    return [
        "mov_b32 r252, s4",
        "shl_b32 r252, 2, r252",
        "snop 5",
        "ldg_b32 r252, s46, r252, 0x0",
        "arrive gvmcnt(0)",
        "rfl_b32 s58, r252",
        "snop 5",
        "sadd_co_i32 s18, -1, s58",
        "sadd_co_i32 s59, 63, s58",
        "sshr_b32 s18, 8, s18",
        "sshr_b32 s59, 9, s59",
        "smin_u32 s18, 1, s18",
        "sadd_co_u32 s18, s18, s59",
    ]


def assembly():
    assert all(
        min((k - 1) >> 8, 1) + ((k + 63) >> 9) == int(k > 256) + int(k > 448)
        for k in range(1, 641)
    )
    seq = clone(program, trips=from_size)({})
    for role in ("QK", "PV"):
        a = seq.index(role + "Lrow:") + 1
        n = len(from_size(role))
        assert seq[a : a + n] == from_size(role)
        new = next(text for text in seq[a + n :] if "r252" in text)
        assert new.startswith(("lds_b64 r252,", "shr_b32 r252,")), new
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(seq))
