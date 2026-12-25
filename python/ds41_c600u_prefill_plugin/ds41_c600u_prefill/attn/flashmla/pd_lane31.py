"""Opt-in P only. Place the SWA keys between slabs #2 and #3 at map creation.
No hooks installed. Each class below inherits the validated PrefillChunk guards.
"""

from functools import lru_cache
from types import FunctionType, SimpleNamespace
from .pd_pipeline31 import PrefillChunk, _fuse, triton, tl, torch, mla31
from pathlib import Path
import os, tempfile, subprocess, ctypes as ct
from hashlib import sha256
from .elf_check import verify


@triton.jit
def _interleave(
    raw,
    sw,
    sw_len,
    req_starts,
    pos,
    base,
    seq,
    inv,
    index,
    lens,
    status,
    nreq,
    nw,
    nc,
    R: tl.constexpr,
    MAPPED: tl.constexpr,
    STEPS: tl.constexpr,
):
    row = tl.program_id(0)
    lo = 0
    hi = nreq
    for _ in tl.static_range(STEPS):
        mid = (lo + hi + 1) // 2
        left = tl.load(req_starts + mid)
        lo = tl.where(left <= row, mid, lo)
        hi = tl.where(left <= row, hi, mid - 1)
    req = tl.minimum(lo, nreq - 1)
    end = tl.load(req_starts + nreq)
    p = tl.load(pos + row)
    visible = (p + 1) // R
    limit = tl.load(seq + req) // R
    start = tl.load(base + req)
    j = tl.arange(0, 512)
    x = tl.load(raw + row * 512 + j)
    # A legal mask (-1) needs native processing. A key in the future or
    # another request is invalid, even if in bounds of the joint workspace.
    invalid = (x < -1) | (x >= visible) | (x >= limit)
    state = tl.max(tl.where(invalid, 2, tl.where(x < 0, 1, 0)), axis=0)
    y = start + x
    if MAPPED:
        y = tl.load(inv + y, (x >= 0) & ~invalid, other=-1)
    tl.store(index + row * 640 + j + tl.where(j >= 64, 128, 0), y)
    j2 = tl.arange(0, 128)
    w = tl.load(sw + row * 128 + j2)
    state = tl.maximum(state, tl.max(tl.where((w < 0) | (w >= nw), 2, 0), axis=0))
    active = tl.load(sw_len + row)
    state = tl.maximum(
        state, tl.where((active != 128) | (visible < 512) | (row >= end), 1, 0)
    )
    tl.store(index + row * 640 + 64 + j2, w + nc)
    tl.store(lens + row, 640)
    tl.store(status + row, state)


def validate(src, asm, elf, device):
    if sha256(src.encode()).hexdigest() != asm:
        raise RuntimeError("untested P assembly")
    with tempfile.TemporaryDirectory() as d:
        srcpath = Path(d) / "p.s"
        obj = Path(d) / "p.o"
        out = Path(d) / "p.elf"
        srcpath.write_text(src)
        subprocess.run(
            [
                "mxcc",
                "-cc1as",
                "-triple",
                "mxc-metax-macahca",
                "-target-cpu",
                "xcore1600",
                "-filetype",
                "obj",
                "-o",
                obj,
                srcpath,
            ],
            check=True,
        )
        subprocess.run(
            ["ld.lld", "-shared", "-z", "separate-loadable-segments", obj, "-o", out],
            check=True,
        )
        ph = subprocess.check_output(["readelf", "-lW", out], text=True)
        seg = [t.split()[1:3] for t in ph.splitlines() if t.strip().startswith("LOAD ")]
        if not seg or not all(int(x, 16) == int(y, 16) for x, y in seg):
            raise RuntimeError("unexpected loadable segments")
        if not verify(out.read_bytes(), elf):
            raise RuntimeError("untested P toolchain output")
        rt = mla31._load(device, "direct3")[0]
        mod, fn = mla31.PTR(), mla31.PTR()
        with torch.cuda.device(device):
            mla31._check(rt, rt.mcModuleLoad(ct.byref(mod), os.fsencode(out)))
            mla31._check(
                rt,
                rt.mcModuleGetFunction(
                    ct.byref(fn), mod, mla31.metadata()["symbol"].encode()
                ),
            )
        return rt, mod, fn


@lru_cache(None)
def image(device):
    from .pd_tiles31 import generate

    return validate(
        generate("direct3", 28, 20),
        "3f3cf26318a97cd8903827a56cabfcb499a7f26666dea1929d63e680775b2492",
        "295951ceae031067052b0e3bdf48ff06709af0ddfb43df9a7a243bfd74cabb53",
        device,
    )


class HalfGrid(mla31.Bound):
    def __init__(self, q, v, i, s, l, primary):
        if primary != "direct3":
            raise ValueError("standard layout direct3 required")
        super().__init__(q, v, i, s, l, primary)
        self.launches[0] = image(self.device)
        self.grids = (min(28, len(q)), self.grids[1])


def make_class(bound=HalfGrid, reorder=True, tracker=None):
    """Reuse the stable method in a private globals dictionary. No global changes."""
    if tracker is not None:

        class Scoped(bound):
            def __call__(self):
                a, b = tracker.pairs[tracker.i]
                tracker.i += 1
                a.record()
                out = super().__call__()
                b.record()
                return out

        bound = Scoped
    fn = PrefillChunk.__call__
    local = dict(
        fn.__globals__,
        mla31=SimpleNamespace(Bound=bound),
        _fuse=_interleave if reorder else _fuse,
    )

    class Chunk(PrefillChunk):
        __call__ = FunctionType(
            fn.__code__, local, fn.__name__, fn.__defaults__, fn.__closure__
        )

    return Chunk


OrderedChunk = make_class()
NaturalChunk = make_class(reorder=False)
