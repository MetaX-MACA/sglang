"""P8 prefill scheduling. Mask preparation shares the preceding PV tile.
Always use the tested object for the concrete row count and toolchain."""

from functools import lru_cache
from .pd_fcache31 import Fused, Aligned, choose
from .pd_hot31 import Rapid, BoundReader
from .pd_amort31 import Segment, Reduced
from .pd_scan31 import Checked, Regular, Device, Bundle, image
from .pd_union31 import Union, Piece, Bank
from .pd_ragplan31 import clone
from .pd_frontmask31 import assembly
from .pd_lane31 import validate

HASH = {
    "inter": [
        [0, 0, 12, 1],
        "98c47688dc396eeec62cb5575a726057e79f74ff14c3dd3fc09a9e4f59da5f0e",
        "c254e23198b7bd6233f60dd7440d81578615ff458e3eaf3e38ae955d4a92110a",
    ],
    "all": [
        [0, 1, 12, 1],
        "cef26921b888064e3aef6c2674dd0098ea36f1c0d672f78585b72cc3eeddf57a",
        "2a565a51e606ebbd65f7c3604c64c113c9c4bf020a97664667995d3a1adc6fef",
    ],
    "s8": [
        [8, 0, 12, 1],
        "360825bb6ebbdae6805d08ac879ac60038d70adee6e0b53b85f5f6da9fee84ea",
        "dc3a390e34e90adbe9c859ed54202c58f0509fdcd2a9a32739cc5321b83dc5b4",
    ],
    "s14": [
        [14, 0, 12, 1],
        "73a13eb5377a75bd9a36991f36a7af221656297b7d086e394bcee1722ddf364f",
        "b83ead24bf9b2d7e0f695bdcec54d84aaf99995cdd6e2f227eb449b2509b0fdd",
    ],
    "s20": [
        [20, 1, 12, 1],
        "2c67d6166fb14456777f8e96ed5e83c5cd8d0a441040e1969a5ace45e82a2428",
        "9e719fb56908b1c56b51ff8c6df5cfca1b3a60640c1fb1d5dfa89cb61b1dd9a3",
    ],
}


@lru_cache(None)
def code(device, key):
    args, s, h = HASH[key]
    return validate(assembly(*args), s, h, device)


def row(device, tiles):
    return image(device, 4) if tiles == 4 else code(device, "s" + str(tiles))


def factory(kind):
    def panel(dev):
        return code(dev, kind)

    class Reg(Regular):
        __call__ = clone(Device.__call__, image=row, panels=panel)

    class Check(Checked):
        __call__ = clone(Device.__call__, image=row, panels=panel)

    class Cache(Reduced):
        refresh = clone(Bundle.refresh, Prepared=Reg)
        __call__ = clone(Bank.__call__, Schedule=Check)

    class Part(Segment):
        apply = clone(Piece.run, Bank=Cache, Schedule=Check)

    class Reader(BoundReader):
        __init__ = clone(BoundReader.__init__, image=row, panels=panel)

    class Fast(Aligned):
        __init__ = clone(Fused.__init__, Segment=Part)
        __init__.__kwdefaults__ = dict(Fused.__init__.__kwdefaults__)
        setup = clone(Union.__init__, Piece=Part)
        setup.__kwdefaults__ = dict(Union.__init__.__kwdefaults__)
        __call__ = clone(Rapid.__call__, BoundReader=Reader)

    return choose(Fast)


both = factory("all")
fast = factory("inter")
