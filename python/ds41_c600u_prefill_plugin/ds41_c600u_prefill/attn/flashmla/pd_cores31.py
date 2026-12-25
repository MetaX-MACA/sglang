"""Tested standard-layout 640-key kernels. Default launch order is explicit."""

from functools import lru_cache
from .pd_lane31 import HalfGrid, mla31, validate
from .pd_release31 import assembly

CONFIG = {
    "early": (
        dict(grid=28, point=0),
        "1c8db64d1be1e6600522eace690103d36eacf91446112a451bde2e8a24bf265f",
        "c0d5e84445c1bb75269e71c7291ebb73e2f3667c0679198a5e9af65640da6f59",
    ),
    "sync": (
        dict(grid=28, point=1, cross=True, stop=0),
        "bf3cb7b4b4d555533c4f4fc10a1b972d2820739540dfa49a2975098d1da34372",
        "005b463f3d3a899b3fbf93ef9c9822c6ca6c689ef7ef2414e3ed3daa013eb837",
    ),
    "mixed": (
        dict(grid=28, point=0, mix=True, args=dict(lead=4, gap=6)),
        "58aab5085ad429c34d93534b10879277f962ac360ab2bbbae2662d50b37bdd97",
        "c998400922f217c51ca654cb7f8fbd1daf5fc3df1a952a5e6ec336829b0fd2e5",
    ),
    "front": (
        dict(grid=28, point=1, cross=True, stop=16, args=dict(lead=0, gap=0)),
        "9eca79ad6e83389b782ba4dff409efeb550024c55f45a4004eeed829fcb7892a",
        "8112ef2f5918963890584dfd64393fdef085f86749189665a02c4a4ca01c2c6e",
    ),
    "both": (
        dict(grid=28, point=0, cross=True, stop=16, mix=True),
        "fc61436b9798f0e3922c02be01f219aa00af2146f7533d6b9cc9cae8f5bdfcf7",
        "cc5d610de7a78e7a0620aa7cb1bfeb8304b733d046bf71d3cf990cee22ea9005",
    ),
}


@lru_cache(None)
def image(device, key):
    cfg, sha, elf = CONFIG[key]
    return validate(assembly(cfg), sha, elf, device)


@lru_cache(None)
def bound(key):
    if key == "natural":
        return HalfGrid
    if key == "direct3":
        return mla31.Bound
    if key not in CONFIG:
        raise ValueError(key)

    class Scheduled(mla31.Bound):
        def __init__(self, q, v, i, s, l, primary):
            if primary != "direct3":
                raise ValueError("direct3 required")
            super().__init__(q, v, i, s, l, primary)
            self.launches[0] = image(self.device, key)
            self.grids = (min(28, len(q)), self.grids[1])

    return Scheduled
