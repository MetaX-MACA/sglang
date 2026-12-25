"""Short P lifetimes and amortized validation on one eager stream."""

import weakref
from itertools import accumulate
from .pd_live31 import eligible, CAP, NW, torch, triton, tl
from .pd_scan31 import ScanPlan, AsyncBank, AsyncPiece, Checked
from .pd_union31 import Piece, Union, window_pool, route
from .pd_ragplan31 import clone


class Temporary(AsyncPiece):
    def __init__(self, parent, a, b, starts):
        super().__init__(parent, a, b, starts)
        self.parent = weakref.proxy(parent)


class Unlinked(ScanPlan):
    __init__ = clone(Union.__init__, Piece=Temporary)
    __init__.__kwdefaults__ = dict(Union.__init__.__kwdefaults__)


class Retire(Temporary):
    def release(self, r):
        for j in list(self.plans):
            if j != r:
                self.plans.pop(j).invalidate()
        if r and self.window is not None:
            self.window = None
            self.v = None

    def run(self, args):
        self.release(args[2])
        return super().run(args)


class Reclaim(Unlinked):
    __init__ = clone(Union.__init__, Piece=Retire)
    __init__.__kwdefaults__ = dict(Union.__init__.__kwdefaults__)


@triton.jit
def _check_window(ix, lens, wi, seq, clean, counts, status, n, nw, rows, blocks, nr):
    i = tl.program_id(0)
    k = tl.arange(0, 128)
    if i < n:
        size = tl.load(lens + i)
        x = tl.load(ix + i * 128 + k)
        ok = (x >= 0) & (x < nw)
        bad = (
            (size <= 0)
            | (size > 128)
            | (tl.max(((k < size) & (~ok)).to(tl.int32), 0) > 0)
        )
        tl.store(clean + i * 128 + k, tl.where((k < size) & ok, x, 0))
        tl.store(counts + i, size)
        tl.store(status + i, tl.where(bad, 0, size))
    else:
        b = i - n
        if b < blocks:
            j = b * 128 + k
            slot = tl.load(wi + j, j < nw, other=0)
            tl.store(status + i, tl.max(((slot < 0) | (slot >= rows)).to(tl.int32), 0))
        else:
            t = b - blocks
            tl.store(status + i, tl.load(seq + t, t < nr, other=0))


class Window(Checked):
    def __init__(self, c, pages, owner):
        n = self.n = c.num_qo_tokens
        self.dev = d = owner.dev
        self.core = owner.core
        self.w = 128
        self.grouped = False
        self.padded = 128 * n
        self.repairs = 0
        self.ix = torch.empty_like(c.c0_combined_indices)
        self.lengths = torch.ones(2048, device=d, dtype=torch.int32)
        self.counter = torch.zeros(1, device=d, dtype=torch.int32)
        nw = len(c.swa_token_ids)
        if (
            not 0 < n <= 2048
            or not 0 < nw <= NW
            or not 0 < pages <= ((2**31 - 1) // 256)
        ):
            raise ValueError("invalid local window")
        blocks = (nw + 127) // 128
        nr = c.num_reqs
        status = torch.empty(n + blocks + nr, device=d, dtype=torch.int32)
        _check_window[(len(status),)](
            c.c0_combined_indices,
            c.c0_combined_lens,
            c.swa_token_ids,
            c.seq_lens,
            self.ix,
            self.lengths,
            status,
            n,
            nw,
            pages * 256,
            blocks,
            nr,
            num_warps=1,
        )
        values = status.cpu().numpy()
        if (
            values[:n].min() < 1
            or values[n : n + blocks].max() != 0
            or values[n + blocks :].tolist() != list(c.seq_lens_cpu)
        ):
            raise ValueError("invalid window, device lengths or slot identity")
        self.useful = int(values[:n].sum())
        self.slabs = [
            (
                0,
                n,
                n,
                128 if self.useful == 128 * n else -128,
                self.ix[:, None],
                self.lengths[:n],
                None,
                None,
            )
        ]


class Reduced(AsyncBank):
    def __init__(self, b, args, starts, core, choice, align, policy):
        from sglang.srt.layers.attention.deepseek_v4_backend import KVLayout

        c = self.cache = b.forward_metadata.sparse_prefill_cache
        proof = b.verified
        if not (
            proof[0] is c
            and proof[1] is c.swa_token_ids
            and proof[2] == tuple(starts)
            and len(starts) == c.num_reqs + 1
            and starts[-1] == len(args[0])
            and starts[0] == 0
            and 0 < len(c.swa_token_ids) <= NW
            and c.num_reqs == len(c.seq_lens_cpu)
            and c.seq_lens.shape == (c.num_reqs,)
            and c.query_start_loc.shape == (c.num_reqs + 1,)
            and eligible(b, args)
            and choice in ("auto", "panel", "runs", "single")
            and align == 1
        ):
            raise ValueError("invalid or expired local proof")
        self.v4 = KVLayout.V4
        self.b = b
        self.choice = choice
        self.align = align
        self.starts = starts
        self.pick = policy(c, args, starts)
        if self.pick not in ("whole", "direct", "compact"):
            raise ValueError("unknown access route")
        self.unique = self.pick == "compact"
        self.cls = core
        q, k, r, fb, p, m, s = args
        # Live.check reads only the pool identity. The query is never held.
        self.args = (None, None, None, None, p, None, None)
        self.r = r
        self.ps = 256 // r
        self.n = len(q)
        self.dev = q.device
        self.stream = torch.cuda.current_stream().cuda_stream
        self.wi = c.swa_token_ids
        self.nw = len(self.wi)
        self.entries = []
        self.state = self.rawref = self.saved = self.v = None
        self.mode = "live"
        self.last = "empty"
        self.gathers = self.hits = 0
        pools = self.check(args)
        if pools is None:
            raise ValueError("invalid KV or indices")
        sw, ex, raw, table = pools
        self.spec = (len(sw), len(ex))
        slots = len(ex) * self.ps
        if not 0 < slots <= CAP * 64 or len(sw) != proof[3]:
            raise ValueError("KV pool size changed")

        def ints(*size):
            return torch.empty(size, device=q.device, dtype=torch.int32)

        self.combined = ints(self.n, 640)
        self.lens = ints(self.n).fill_(640)
        self.ready = True
        self.maps = {}
        self.prepared = self.last_layout = self.page_key = None
        self.special = self.holes = 0
        if self.pick == "whole":
            counts = [
                x // r if starts[j] < starts[j + 1] else 0
                for j, x in enumerate(c.seq_lens_cpu)
            ]
            self.nc = nc = sum(counts)
            if nc + self.nw > CAP:
                raise ValueError("oversize history")
            self.base = torch.tensor(
                [0, *accumulate(counts)], device=self.dev, dtype=torch.int32
            )
            self.ids = ints(nc)
            self.flags = ints(self.n + (nc + 255) // 256)
            self.v = torch.empty(
                ((nc + self.nw + 511) // 512 * 512, 1, 512),
                device=self.dev,
                dtype=torch.bfloat16,
            )[: nc + self.nw]
            self.counts = torch.ones(4096, device=self.dev, dtype=torch.int32)
        else:
            self.slots = ints(self.n * 512)
            self.owner = ints(slots) if self.unique else self.slots
            self.remap = ints(slots) if self.unique else self.slots
            self.ids = ints(self.n * 512) if self.unique else self.slots
            self.flags = ints(self.n + 1)


class Segment(Retire):
    apply = clone(Piece.run, Bank=Reduced, Schedule=Checked)

    def run(self, args):
        q, k, r, fb, p, m, s = args
        self.release(r)
        if not hasattr(self.bk, "verified") or not r and self.window is None:
            pages = len(window_pool(p, k, q.device))
            candidate = Window(self.cache, pages, self.parent)
            self.sw_rows = pages
            self.bk.verified = (self.cache, self.wi, tuple(self.starts), pages)
            if not r:
                self.window = candidate
                self.v = torch.empty(
                    (len(self.wi), 1, 512), device=self.dev, dtype=torch.bfloat16
                )
        return self.apply(args)


class Compact(ScanPlan):
    def __init__(
        self,
        b,
        *,
        reuse_groups=False,
        choice="panel",
        align=1,
        core="natural",
        policy=route,
    ):
        if choice not in ("auto", "panel", "single", "runs") or align != 1:
            raise ValueError("use a row count without query padding")
        c = b.forward_metadata.sparse_prefill_cache
        if (
            c.seq_lens.shape != (c.num_reqs,)
            or c.query_start_loc.shape != (c.num_reqs + 1,)
            or c.query_pos.ndim != 1
            or c.swa_token_ids.ndim != 1
        ):
            raise ValueError("invalid dimensions")
        self.setup(
            b,
            reuse_groups=reuse_groups,
            choice=choice,
            align=align,
            core=core,
            policy=policy,
        )

    setup = clone(Union.__init__, Piece=Segment)
