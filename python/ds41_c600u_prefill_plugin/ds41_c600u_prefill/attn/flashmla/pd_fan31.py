"""SGLang 0.5.21 CP8 Prefill, per-row versus 16-row grouped scheduling.
A geometry decision is made once per new immutable length distribution.
Neither request labels nor the number of requests are used for this choice.
"""

from functools import lru_cache
import numpy as np
from .pd_bow31 import assembly
from .pd_lane31 import validate
from .pd_panelmap31 import Panel
from .pd_ready31 import Reader
from .pd_nimble31 import Reused, Regular, Device, BoundReader, factory, clone


IMAGES = {
    "row6": (
        [6, 2, 1, 640],
        "e92b3354abb70147d3f42ec701fa15d0903e8d7388c816ef184a7c6655222555",
        "a35ab249fcab8c8d312370b18fbe581798007dd73d36c073af3183bfb1ae6ff9",
    ),
    "slim": (
        [6, 2, 1, 256],
        "cacdfaf525318152478c4641a75e70538cbc9aa8651ccf5dd8434b36c32005f8",
        "01b3d04a89d907838f39c30da61798b7e9d99a2ff4c254fa1587953b3f8fbbc6",
    ),
    "mid": (
        [6, 2, 1, 448],
        "e1d9fbcfb5018ccfb355b7e91e877f1456f1b7998d51df5158563611fbb2877b",
        "cebb5c06b5d228ec5d0a2eda937dd304221dad09baea5fbaa396f85bfb90a832",
    ),
    "mini": (
        [9, 2, 1, 192],
        "3d0688505a55c2fa6eb992e70dc0c4cf8d3e7bad13a04b12e243d12c4242e48c",
        "816329ffc7536f9744e00f7f610ef4241cc3c6670fcbfc9dffd76e885b3a788c",
    ),
}
TABLE = {
    k: np.asarray(
        [
            next(
                size
                for size in (
                    (128, 256, 320, 448, 512, 640)
                    if cfg[0] == 6
                    else range(128, 641, 64)
                )
                if size >= v
            )
            for v in range(641)
        ],
        dtype=np.int32,
    )
    for k, (cfg, _, _) in IMAGES.items()
}


@lru_cache(None)
def load(dev, name):
    cfg, src, obj = IMAGES[name]
    return validate(assembly(*cfg), src, obj, dev)


class PackedWords(list):
    def __init__(self, tag, words, high):
        if high > IMAGES[tag][0][-1]:
            raise ValueError("short schedule is not large enough")
        super().__init__(words)
        self.tag = tag


class ByRow(Panel):
    def __init__(self, z, words, code):
        if type(words) is PackedWords:
            code = load(z[0].device.index, words.tag)
        super().__init__(z, words, code)


class Launch(Reused):
    __init__ = clone(Reader.__init__, Panel=ByRow)


class Legacy(BoundReader):
    __init__ = clone(BoundReader.__init__, Panel=ByRow)


class Operation(Device):
    __call__ = clone(Device.__call__, Panel=ByRow)


class Plan(Regular):
    control = "smart"

    def __init__(self, ix, lengths, counts, core, choice):
        super().__init__(ix, lengths, counts, core, choice)
        self.kind = "panel"
        if (
            self.w != 640
            or choice != "panel"
            or len(self.slabs) != 1
            or self.control == "none"
            or self.n < 96
            or self.useful * 100 >= self.padded * 94
        ):
            return
        a, b, n, w, x, l, words, src = self.slabs[0]
        if w == 640 or a or b != n or n != self.n or src is not None:
            return
        mx = int(counts.max())
        tag = (
            "mini"
            if mx <= 192
            else ("slim" if mx <= 256 else ("mid" if mx <= 448 else "row6"))
        )
        if self.control == "six" and tag == "mini":
            tag = "slim"
        if self.control == "small" and mx > 256:
            return
        cost = int(TABLE[tag][counts].sum())
        if self.control != "all":
            required = (
                10 if mx <= 192 else (11 if mx <= 256 else (12 if mx <= 448 else 15))
            )
            if self.control == "tight":
                required += 6
            if cost * 100 > self.padded * (100 - required):
                return
        if not words:
            if -w not in (256, 448, 640):
                raise ValueError("unexpected P8 slab")
            words = [(-1 if -w > 256 else 0), (-1 if -w > 448 else 0)] * 4
        buf = PackedWords(tag, words, mx)
        self.slabs = [(0, n, n, 0, x, l, buf, None)]
        self.kind = tag
        self.padded = cost

    def inspect(self):
        return dict(super().inspect(), width_policy=self.kind)


def build(strategy, base=factory):
    class Pick(Plan):
        control = strategy

    return clone(
        base, Regular=Pick, Device=Operation, Reused=Launch, BoundReader=Legacy
    )(1, light=False)


smart = build("smart")
small = build("small")
exact = build("all")
six = build("six")
tight = build("tight")
