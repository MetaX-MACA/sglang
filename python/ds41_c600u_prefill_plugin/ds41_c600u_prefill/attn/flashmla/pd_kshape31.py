"""P12 causal panels. Estimate the actual maximum unbalanced work across
the 28 persistent blocks from the checked active counts. Per-row arithmetic
is taken from the binary tested for every legal length on both MLA roles.
No dispatch by request count, chunk size, CP rank, case name or request id.
"""

from .pd_khybrid31 import assembly
from .pd_lane31 import validate
from .pd_kwarm31 import make, paired, clone, plan
from .pd_kjoint31 import wider
from .pd_kbins31 import widths, kernel as original, baseline, checked
from functools import lru_cache
import numpy as np

IMAGES = {
    "b3c3d12": [
        {"grid": 28, "levels": 3, "depth": 12, "cut": 3},
        "c16ef61cff82a51c9b1f33bb2bca77a9e3ccfcc1d7a942e5e2d6e956826b4065",
        "d2c63eaa8c0a15955a1da7308a0cc926d3c034d39cc8b645c0c6f42cb5abd679",
    ],
    "b4c3d12": [
        {"grid": 28, "levels": 4, "depth": 12, "cut": 3},
        "f8930a32b4f0459fd18138d909e640ea82c2e5ac098d3dc1a1a150b1a3404bb7",
        "5143536653f71e4b02b630c94cb83d8c7e6aba7fed7a992ee0ca4212b8ead01b",
    ],
    "b4c0d8": [
        {"grid": 28, "levels": 4, "depth": 8, "cut": 0},
        "68879873246537f51c06b2f588f28552bcb5a3c074fe42f8975e50c3556e7e4f",
        "1da87dce3f888a2afde64b9f86420e9a7c5667351cf8b5eaa612f3cf9aa84556",
    ],
    "b6c5d8": [
        {"grid": 28, "levels": 6, "depth": 8, "cut": 5},
        "74feedb0411f6f463f116556dfb93192ad7a2862c14ef21fce5dbe19b87ceb2b",
        "7b19a5b5f2418be478703120186af72b9e4699f83550cfca10aa3baa821ad7d4",
    ],
    "b6c3d16": [
        {"grid": 28, "levels": 6, "depth": 16, "cut": 3},
        "87c8aeebf4bfb0dde6d9f32ce7e23765576ba1996787836b33ef0d34120ce99b",
        "e2dc72e54f6d9a1ebc8bad2aaa4c951e2be80478f081a8392a9f0ffa541da83c",
    ],
    "b6c0d12": [
        {"grid": 28, "levels": 6, "depth": 12, "cut": 0},
        "c303eea04e304180ba41afc966b0fefaf76f9c61db30fc15a2b61c1398cfcc28",
        "a770c015c676428b563f9ca973ab5d55c848d96c213a4905a031a7dbb25ccce7",
    ],
    "l6": [
        {"grid": 28, "levels": 6, "cut": 5, "lean": 1},
        "18bdc7bcbebeff50cade49493d819c7a2885e92da0b0eaf00542d0146704796d",
        "4ddd0ca6bbc4459f8e009839a135a8ae0d4ef401ff09c17eb5dfb21d942e663d",
    ],
    "b3c5d12": [
        {"grid": 28, "levels": 3, "depth": 12, "cut": 5},
        "46b06ea5b5fc697adaf1fefc4cca2ac6f081969025b1f8cad3c90448c0754973",
        "bc349a332ada9e096a6ec372fda5485633ea7d4edca08ff7997660ad64660228",
    ],
    "b4c5d8": [
        {"grid": 28, "levels": 4, "depth": 8, "cut": 5},
        "78163b43cc14616f6782219caa5fb568d6fde0fde41c4f45d4607abcbdbbcc8b",
        "b8c40c58f9640e64143d325d3a97f66f8f8b1749651dc1c2289ac62cfb70a74c",
    ],
}


@lru_cache(None)
def load(dev, key):
    cfg, src, obj = IMAGES[key]
    return validate(assembly(cfg), src, obj, dev)


def sizes(levels):
    values = {
        3: (256, 448, 640),
        4: (128, 256, 448, 640),
        6: (128, 256, 320, 448, 512, 640),
    }
    return np.array(
        [next(v for v in values[levels] if v >= i) for i in range(641)], dtype=np.int32
    )


COST = {l: sizes(l) for l in (3, 4, 6)}
OWNER = np.arange(2048, dtype=np.int32) % 28


def data(spec, n):
    if type(spec.signature) is not bytes or len(spec.signature) != n * 4:
        raise ValueError("no checked row lengths")
    vec = np.frombuffer(spec.signature, np.int32)
    high = int(vec.max())
    if high > 640 or vec.min() <= 0 or int(vec.sum()) != spec.useful:
        raise ValueError("invalid masked lengths")
    return vec, high


def target(spec, n, mode):
    t, m = data(spec, n)
    useful = spec.useful
    if mode == "six":
        k = "b6c5d8"
    elif mode == "four":
        k = "b4c3d12"
    elif mode == "low":
        if m <= 256:
            k = "b6c5d8"
        elif useful >= 570 * n:
            k = "b4c0d8"
        else:
            return None
    elif mode in ("balanced", "expanded"):
        if m <= 256:
            # If all long queries hit the same lane across packed requests,
            # the slowest CTA cannot skip a single 128-key tail.
            three = (256 + 160) * ((n + 27) // 28)
            maximum = np.bincount(OWNER[:n], COST[6][t] + 160).max()
            k = "b3c3d12" if maximum >= 0.98 * three else "b6c5d8"
        elif useful <= 200 * n:
            k = "b6c5d8"
        elif useful >= 570 * n:
            k = "b4c0d8"
        elif mode == "expanded" and useful <= 300 * n:
            k = "b4c3d12"
        else:
            return None
    elif mode == "early":
        if m <= 256:
            k = "b6c3d16"
        elif useful >= 570 * n:
            k = "b4c3d12"
        elif useful <= 200 * n:
            k = "b6c0d12"
        else:
            return None
    else:
        raise ValueError(mode)
    levels = IMAGES[k][0]["levels"]
    return k, int(COST[levels][t].sum())


def replace(op, spec, q, key, work):
    n = op.n
    if not (
        op.masked
        and op.plan is spec
        and op.ix.shape == (n, 1, 640)
        and op.l.shape == (n,)
        and op.l.is_contiguous()
        and op.ix.is_contiguous()
        and op.params.hint == op.params.lens == op.l.data_ptr()
        and op.params.ix == op.ix.data_ptr()
        and op.params.k == 640
        and op.params.n == n
        and len(op.launch) == 1
    ):
        raise ValueError("unexpected P reader layout")
    args = op.launch[0][2]
    if (
        args[1:8] != (min(28, n), 1, 1, 512, 1, 1, 131072)
        or not spec.useful <= work <= 640 * n
    ):
        raise ValueError("unexpected schedule footprint")
    rt, mod, fn = load(q.device.index, key)
    op.launch = [(rt, rt.mcModuleLaunchKernel, (fn,) + args[1:])]
    spec.kind = key
    spec.padded = work
    return op


def reader(mode, original=baseline):
    def read(b, q, s, v, spec, nc, stream, mask):
        n = q.shape[0]
        if mask and 256 < n <= 2048 and spec is not None and len(spec.slabs) == 1:
            goal = target(spec, n, mode)
            if goal:
                op = wider(b, q, s, v, spec, nc, stream, mask)
                if op.masked:
                    return replace(op, spec, q, *goal)
                return op
        return original(b, q, s, v, spec, nc, stream, mask)

    return read


six = make(paired, reader("six"))
four = make(paired, reader("four"))
balanced = make(paired, reader("balanced"))
expanded = make(paired, reader("expanded"))
early = make(paired, reader("early"))
low = make(paired, reader("low"))
