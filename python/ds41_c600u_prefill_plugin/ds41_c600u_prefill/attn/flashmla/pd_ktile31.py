"""Direct three-width selection without a length lookup on the critical path.
Compare the same 640-pitch key sets with 16-row grouping. Work bins remain
256/448/640. Both roles read the next count in their current writeback.
"""

from .pd_bow31 import hot_pointers, g, STABLE
from .pd_frontmask31 import early, fullrow
from .pd_rowtrips31 import from_size, program, clone


def assembly(c):
    a = clone(program, trips=from_size)({})
    if c["depth"]:
        early(a, c["depth"], 1)
    hot_pointers(a, 2)
    if c["dense"]:
        fullrow(a)
        a = [t for i, t in enumerate(a) if t != "rfl_b32 s58, r242" or a[i - 1] != t]
    assert a.count("rfl_b32 s58, r242") == 2 + c["dense"]
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(a))
