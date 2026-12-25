"""Candidate for 1214 CP8 Prefill. Select by valid work and execution
properties only. No forward metadata is shared across steps.
"""

from functools import lru_cache
from types import SimpleNamespace as Obj
from .pd_lane31 import validate
from .pd_ktail31 import _dispatcher
from . import pd_knext31 as prod
from . import pd_kshift31 as shift
from . import pd_kcolor31 as color
from . import pd_kfirst31 as first
from . import pd_kcast31 as cast
from . import pd_kshard31 as local

clone = prod.clone
DATA = [
    {
        "config": {
            "grid": 28,
            "cut": 5,
            "out": {
                "timeline": [0, 1, 2, 3, 3, 5],
                "first": 0,
                "lds": 1,
                "keep": 1,
                "stride": 3,
            },
        },
        "asm": "af5adbeecd450d040c8fa026d4acf60b5f285f77ea1df1ba524624d061285e90",
        "elf": "17e1f1ea7f2daace3f67221b4746f337e99075b71c42af1fc9d8b5e899cd5521",
    },
    {
        "config": {
            "grid": 28,
            "preset": "m",
            "place": [1, 2],
            "count": 0,
            "left": 4,
            "right": 0,
        },
        "asm": "314a8415c43d77de1e579fc5719e7d4c3a92e201d5e073c7cc75916101310f7d",
        "elf": "3d6592a120796312b4fdd8717c3c94d59534a48cf5ae778e071728821f598c04",
    },
]


@lru_cache(None)
def image(order, dev):
    t = DATA[order]
    return validate(
        [shift.assembly, color.assembly][order](t["config"]), t["asm"], t["elf"], dev
    )


def mapped(window, hot):
    def select(key):
        if key == "c5q3a1" and window:
            return lambda dev: image(0, dev)
        if key == "b3n16x3" and hot:
            return lambda dev: image(1, dev)
        return prod.binary(key)

    return select


class Reader(prod.sw.Prepared):
    straight = cast.Light.issue
    checked = cast.End.withzero


create = clone(prod.create, Prepared=Reader)


def bundle(
    score=True, main=True, overlap=True, pages=True, binary=None, converter=None
):
    pick = binary or mapped(score, main)
    build = clone(_dispatcher, Segment=local.Shard)
    owner = prod.sw.Received
    if overlap:
        begin = clone(first.begin, producer=create, score=pick("c5q3a1"))
        prepare = clone(first.prepared, ready=clone(first.ready, begin=begin))
        build = clone(build, prepared=prepare)
        owner = first.Received
    settings = dict(
        create=create, _dispatcher=build, sw=Obj(Received=owner), binary=pick
    )
    if pages:
        settings.update(
            bound=clone(prod.bound, linked=cast.linked),
            decoded=converter or cast.paired,
            j=Obj(window=cast.bound_window),
            prepare=local.frame,
        )
    return clone(prod.dispatch, **settings)()


baseline = bundle(False, False)
windows = bundle(main=False)
direct = bundle(overlap=False)
packed = bundle(pages=False)
full = bundle()
