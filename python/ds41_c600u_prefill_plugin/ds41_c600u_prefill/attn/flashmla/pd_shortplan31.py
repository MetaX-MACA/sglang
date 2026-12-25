"""Single-slab work distribution for short, validated CP8 EXTEND.
Use (a) exact per-query width for work estimates and row-trip selection,
(b) one persistent 28-CTA loop and (c) compact, stream-local descriptors.
"""

import ctypes as ct
import math
from .pd_fan31 import Plan, TABLE, PackedWords, load
from .pd_shortbind31 import Bound, Window
from .pd_nimble31 import torch, BF, F32
from .pd_nf31 import row, code
from .pd_nimble31 import mla31


class RowsPlan(Plan):
    # Short masks have little work to amortize the generic panel partition.
    # Above five full waves and a partial wave, keep the multi-slab planner.
    cut = 160
    floor = 1

    def __init__(self, ix, lengths, counts, core, choice):
        n, w = ix.shape
        if not (
            choice == "panel"
            and w == 640
            and self.floor <= n <= self.cut
            and len(counts) == n
        ):
            return super().__init__(ix, lengths, counts, core, choice)
        high = int(counts.max())
        if int(counts.min()) < 1 or high > 640:
            raise ValueError("invalid masked row count")
        self.n, self.w = n, w
        self.ix, self.lengths = ix, lengths
        self.core = core
        self.dev = ix.device
        self.repairs = 0
        self.grouped = False
        self.signature = counts.tobytes()
        self.useful = int(counts.sum())
        tag = (
            "mini"
            if high <= 192
            else ("slim" if high <= 256 else ("mid" if high <= 448 else "row6"))
        )
        # Per-row binaries read verified counts directly. Eight conservative
        # mask words preserve the common 640-stride launch ABI.
        words = PackedWords(tag, [-1] * 8, high)
        self.kind = tag
        self.padded = int(TABLE[tag][counts].sum())
        self.counter = torch.zeros(1, device=self.dev, dtype=torch.int32)
        self.slabs = [(0, n, n, 0, ix[:, None], lengths[:n], words, None)]


def seat(op, q, s, v, wi, plan, nc, stream, pitch):
    n = q.shape[0]
    if not (0 < n <= 256 and plan is not None and len(plan.slabs) == 1):
        return False
    a, j, r, w, ix, l, words, src = plan.slabs[0]
    if src is not None or a or j != n or r != n or w == pitch:
        return False
    dev = q.device
    if (
        not 0 < v.shape[0] <= 1048576
        or v.shape[1:] != (1, 512)
        or v.dtype != BF
        or v.device != dev
        or not v.is_contiguous()
        or v.data_ptr() % 16
        or nc < 0
        or v.shape[0] - nc != wi.shape[0]
        or ix.shape != (n, 1, pitch)
        or l.shape != (n,)
        or ix.dtype != torch.int32
        or l.dtype != torch.int32
        or ix.device != dev
        or l.device != dev
        or not ix.is_contiguous()
        or not l.is_contiguous()
        or (ix.data_ptr() | l.data_ptr()) % 16
        or l.untyped_storage().nbytes() - 4 * l.storage_offset() < 8192
    ):
        raise ValueError("invalid short scratch or index layout")
    if words is not None:
        if pitch != 640 or w or len(words) != 8:
            raise ValueError("unrecognized panel")
        bin = (
            load(dev.index, words.tag)
            if type(words) is PackedWords
            else code(dev.index, "all")
        )
        stride = words
    else:
        if not (
            (pitch == 640 and w in (-256, -448, -640)) or (w == -128 and pitch == 128)
        ):
            raise ValueError("unrecognized short schedule")
        bin = row(dev.index, -w // 32)
        stride = (32768, 512, 512, 512, pitch, pitch, 32768, 512)
    op.v, op.wi, op.plan = v, wi, plan
    op.dst = v[nc:] if nc else v
    op.nw, op.n = wi.shape[0], n
    op.stream = stream
    op.shape = (n, 64, 512)
    op.ext = (n + 15) // 16
    op.scan = op.decode = op.decode_layout = None
    op.ix, op.l, op.counter = ix, l, plan.counter
    op.masked = True
    op.first = None
    op.mx, op.lse = torch.empty((2, n, 64), device=dev, dtype=F32).unbind(0)
    scale = 512**-0.5
    p = op.params = mla31.Params(
        n,
        v.shape[0],
        64,
        1,
        512,
        512,
        pitch,
        scale,
        scale * math.log2(math.e),
        0,
        None,
        v.data_ptr(),
        ix.data_ptr(),
        l.data_ptr(),
        None,
        l.data_ptr(),
        *stride,
        None,
        op.mx.data_ptr(),
        op.lse.data_ptr(),
        stream,
    )
    op.sized = ct.c_size_t(ct.sizeof(p))
    op.extra = (mla31.PTR * 5)(1, ct.addressof(p), 2, ct.addressof(op.sized), None)
    rt, _, fn = bin
    op.launch = [
        (
            rt,
            rt.mcModuleLaunchKernel,
            (fn, min(n, 28), 1, 1, 512, 1, 1, 131072, stream, None, op.extra),
        )
    ]
    return True


class Quick(Bound):
    def __init__(self, b, q, s, v, plan, nc, stream, mask):
        if not mask or not seat(self, q, s, v, b.wi, plan, nc, stream, 640):
            super().__init__(b, q, s, v, plan, nc, stream, mask)


class Win(Window):
    def __init__(self, part, q, s, stream):
        if not seat(self, q, s, part.v, part.wi, part.window, 0, stream, 128):
            super().__init__(part, q, s, stream)
