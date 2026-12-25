"""P12. Last-row branch without next-query, extra index or output
prefetch. The last-row paths consume the exact same accumulation and
normalization instructions. Same P11 and P12 full-row conventions.
"""

from .pd_kcoda31 import start, tune, rewrite, g, STABLE
from .pd_ktwist31 import BEST
from .pd_kdepart31 import build


def assembly(c):
    a, o = start(c)
    if c.get("mode", 0) > 0:
        a = tune(a, o, BEST)
    if c.get("mode") == 2:
        a = rewrite(a, o, dict(width=1, wait=2, split=3, offset=0, splitv=2))
    if c.get("cut"):
        a = build(a, c)
    return (STABLE / "envelope.s.in").read_text().replace("@MAIN_BODY@", g.emit(a))
