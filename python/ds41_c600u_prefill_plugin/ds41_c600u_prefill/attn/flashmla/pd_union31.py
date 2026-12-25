"""CP8 P attention over the true row offsets, with a bounded workspace.

One state per eager EXTEND chunk, on one stream. The page table and SWA IDs are
immutable for the life of this state. Group mode additionally requires no writes
to a source layer's compressed KV or index before the five readers finish.
"""

import math
from bisect import bisect_right, bisect_left
from types import SimpleNamespace as Obj
from itertools import accumulate
from .pd_live31 import torch, triton, tl, CAP, NW, gather_swizzled
from .pd_extend31 import Expanded, layout, aligned
from .pd_cores31 import bound
from .pd_runmap31 import Schedule


@triton.jit
def _pages(
    table,
    starts,
    base,
    ids,
    flags,
    nr,
    nc,
    stride,
    cols,
    np,
    PS: tl.constexpr,
    NB: tl.constexpr,
):
    block = tl.program_id(0)
    i = block * 256 + tl.arange(0, 256)
    lo = tl.full([256], 0, tl.int32)
    hi = tl.full([256], nr, tl.int32)
    for _ in tl.static_range(NB):
        mid = (lo + hi + 1) // 2
        cut = tl.load(base + mid)
        lo = tl.where(cut <= i, mid, lo)
        hi = tl.where(cut <= i, hi, mid - 1)
    req = tl.minimum(lo, nr - 1)
    start = tl.load(starts + req)
    x = i - tl.load(base + req)
    pg = tl.load(
        table + start.to(tl.int64) * stride + x // PS,
        (i < nc) & (x // PS < cols),
        other=-1,
    )
    valid = (pg >= 0) & (pg < np)
    tl.store(ids + i, tl.where(valid, pg * PS + x % PS, 0), i < nc)
    tl.store(flags + block, tl.max(((i < nc) & ~valid).to(tl.int32), 0) * 2)


@triton.jit
def _whole(
    raw,
    window,
    counts,
    starts,
    base,
    pos,
    seq,
    out,
    flags,
    nr,
    nw,
    nc,
    R: tl.constexpr,
    NB: tl.constexpr,
):
    row = tl.program_id(0)
    lo = 0
    hi = nr
    for _ in tl.static_range(NB):
        mid = (lo + hi + 1) // 2
        cut = tl.load(starts + mid)
        lo = tl.where(cut <= row, mid, lo)
        hi = tl.where(cut <= row, hi, mid - 1)
    req = tl.minimum(lo, nr - 1)
    last = tl.load(pos + row) + 1
    size = tl.load(seq + req)
    limit = tl.minimum(last, size) // R
    offset = tl.load(base + req)
    j = tl.arange(0, 512)
    idx = tl.load(raw + row * 512 + j)
    valid = (idx >= 0) & (idx < limit)
    status = tl.max(
        tl.where((idx < -1) | (idx >= limit), 2, tl.where(idx < 0, 1, 0)), axis=0
    )
    tl.store(
        out + row * 640 + j + tl.where(j >= 64, 128, 0),
        tl.where(valid, offset + idx, -1),
    )
    k = tl.arange(0, 128)
    w = tl.load(window + row * 128 + k)
    l = tl.load(counts + row)
    bad = tl.max(((k < l) & ((w < 0) | (w >= nw))).to(tl.int32), 0)
    status = tl.maximum(
        status,
        tl.where(
            (l <= 0) | (l > 128) | (last <= 0) | (last > size) | (bad > 0) | (lo >= nr),
            2,
            tl.where(l < 128, 1, 0),
        ),
    )
    tl.store(out + row * 640 + 64 + k, tl.where((k < l) & (w >= 0), w + nc, -1))
    tl.store(flags + row, status)


def route(c, args, starts):
    q, k, r, fb, p, m, s = args
    n = len(q)
    seq = [v for j, v in enumerate(c.seq_lens_cpu) if starts[j] < starts[j + 1]]
    nc = sum(v // r for v in seq)
    nw = len(c.swa_token_ids)
    if nc + nw <= CAP and nc <= max(65536, 540 * n):
        return "whole"
    if n < 768:
        return "direct"
    if min(seq) <= 8 * n + 512 * r:
        return "compact"
    if r == 2:
        if len(seq) > 1:
            col = min(seq) // 512
            if 0 < col < m.page_table.shape[1]:
                tab = m.page_table
                if bool(((tab[0, col] >= 0) & (tab[0, col] == tab[n - 1, col])).item()):
                    return "compact"
        if n <= 1536 and nc <= n * 768:
            return "compact"
    return "direct"


class Bank(Expanded):
    def __init__(self, b, args, starts, core, choice, align, policy):
        self.choice = choice
        self.align = align
        self.starts = starts
        c = b.forward_metadata.sparse_prefill_cache
        self.pick = policy(c, args, starts)
        if self.pick not in ("whole", "direct", "compact"):
            raise ValueError("unknown access route")
        super().__init__(b, args, self.pick == "compact", core)
        if not self.ready:
            raise ValueError("unrecognized CP shard ABI")
        self.maps = {}
        self.last_layout = None
        self.page_key = None
        if self.pick == "whole":
            counts = [
                x // self.r if starts[j] < starts[j + 1] else 0
                for j, x in enumerate(c.seq_lens_cpu)
            ]
            self.nc = nc = sum(counts)
            if nc + self.nw > CAP:
                raise ValueError("too many positions for a whole gather")
            self.base = torch.tensor(
                [0, *accumulate(counts)], device=self.dev, dtype=torch.int32
            )
            self.ids = torch.empty(nc, device=self.dev, dtype=torch.int32)
            self.flags = torch.empty(
                self.n + (nc + 255) // 256, device=self.dev, dtype=torch.int32
            )
            self.v = torch.empty(
                ((nc + self.nw + 511) // 512 * 512, 1, 512),
                device=self.dev,
                dtype=torch.bfloat16,
            )[: nc + self.nw]

    def refresh(self, ex, raw, table, a, b):
        self.maps.clear()
        if self.pick != "whole":
            if (b - a) * 512 + self.nw <= CAP:
                return self.gather(ex, raw, table, a, b)
            self.extend(ex, raw, table, a, b)
            ent = self.entries[-1]
            if ent[3] and ent[2] + self.nw > CAP:
                self.entries.pop()
                # Preserve alignment of both length views for all tail sizes.
                mid = a + ((b - a) // 8) * 4
                self.gather(ex, raw, table, a, mid)
                self.gather(ex, raw, table, mid, b)
            return
        c = self.cache
        nc = self.nc
        key = (table.data_ptr(), table.stride(), table.shape, len(ex))
        rebuild = nc > 0 and self.page_key != key
        if rebuild:
            _pages[((nc + 255) // 256,)](
                table,
                c.query_start_loc,
                self.base,
                self.ids,
                self.flags[self.n :],
                c.num_reqs,
                nc,
                table.stride(0),
                table.shape[1],
                len(ex),
                self.ps,
                c.num_reqs.bit_length(),
                num_warps=2,
            )
        _whole[(self.n,)](
            raw,
            c.c0_combined_indices,
            c.c0_combined_lens,
            c.query_start_loc,
            self.base,
            c.query_pos,
            c.seq_lens,
            self.combined,
            self.flags,
            c.num_reqs,
            self.nw,
            nc,
            self.r,
            c.num_reqs.bit_length(),
            num_warps=2,
        )
        verdict = int(
            (self.flags if rebuild else self.flags[: self.n]).cpu().numpy().max()
        )
        if verdict > 1:
            raise ValueError("invalid causal position, page number or window")
        if rebuild:
            self.page_key = key
        if nc:
            aligned(ex, self.ids, self.ps, self.v[:nc], standard=True)
        self.entries.append((0, self.n, nc, verdict, self.v))

    def __call__(self, args, reuse=False):
        pools = self.check(args)
        if pools is None:
            self.invalidate()
            raise ValueError("changed ratio, cache, stream or input layout")
        sw, ex, raw, table = pools
        q, k, r, fb, p, m, s = args
        key = None
        if reuse and r == 2 and 2 <= k < 20 and hasattr(p, "source_layer_of"):
            src = p.source_layer_of(k)
            if src == 2 + 6 * ((k - 2) // 6):
                key = (
                    src,
                    ex.data_ptr(),
                    ex.stride(),
                    raw.data_ptr(),
                    table.data_ptr(),
                    table.stride(),
                    table.shape,
                    id(getattr(m, "parent", m)),
                )
        hit = key is not None and k != key[0] and self.saved == (key, k)
        self.invalidate()
        if not hit:
            self.entries = []
            self.refresh(ex, raw, table, 0, self.n)
            self.gathers += 1
        else:
            self.hits += 1
        ys = []
        for a, b, nc, mask, v in self.entries:
            gather_swizzled(sw, self.wi, 256, v[nc:], standard=True)
            z = (q[a:b, 0], v, self.combined[a:b, None], s, self.lens[a:b])
            if mask or self.align > 1 or self.choice == "flat":
                if a not in self.maps:
                    self.maps[a] = Schedule(
                        self.combined[a:b],
                        self.lens[a:b],
                        len(v),
                        self.cls,
                        self.choice,
                        self.align,
                    )
                y = self.maps[a](z[0], v, s)
            else:
                layout(*z)
                y = self.cls(*z, "direct3")()[0]
            ys.append(y)
        if key is not None:
            self.saved = (key, k + 1)
            self.rawref = (m, ex, raw, table)
        self.last = (
            self.pick
            + ("_masked" if self.maps else "_full")
            + ("_reader" if hit else "_source")
        )
        return ys[0] if len(ys) == 1 else torch.cat(ys)

    def details(self):
        info = []
        for a, b, nc, mask, v in self.entries:
            cost = (
                self.maps[a].inspect()
                if a in self.maps
                else dict(
                    valid=(b - a) * 640,
                    scheduled=(b - a) * 640,
                    repairs=0,
                    launches=[(b - a, b - a, 640)],
                    permuted=False,
                )
            )
            info.append(dict(a=a, b=b, rows=nc, window=self.nw, **cost))
        return dict(route=self.last, hits=self.hits, gathers=self.gathers, parts=info)


def window_pool(p, k, dev):
    from sglang.srt.layers.attention.deepseek_v4_backend import KVLayout

    sw = p.get_swa_key_buffer_radix(k)
    if (
        p.get_swa_key_layout() != KVLayout.V4
        or sw.ndim != 2
        or sw.dtype != torch.uint8
        or sw.shape[1] < 584 * 256
        or sw.device != dev
        or sw.stride(1) != 1
        or sw.stride(0) < sw.shape[1]
        or (sw.stride(0) | sw.data_ptr()) % 2
    ):
        raise ValueError("invalid V4 window layout")
    return sw


class Piece:
    def __init__(self, parent, a, b, starts):
        c = parent.cache
        self.parent = parent
        self.a, self.b = a, b
        self.maps = {}
        self.window = None
        self.plans = {}
        self.hits = self.gathers = 0
        self.stream = parent.stream
        self.dev = parent.dev
        wi = c.swa_token_ids
        ix = c.c0_combined_indices[a:b]
        lens = c.c0_combined_lens[a:b]
        if len(wi) > NW:
            lo, hi = (
                torch.stack((torch.where(ix >= 0, ix, len(wi)).min(), ix.max() + 1))
                .cpu()
                .tolist()
            )
            if not 0 <= lo < hi <= len(wi) or hi - lo > NW:
                raise ValueError("invalid SWA slice")
            wi = wi[lo:hi]
            ix = torch.where(ix >= 0, ix - lo, -1)
        self.wi = wi
        first = bisect_right(starts, a) - 1
        last = bisect_left(starts, b)
        self.starts = [min(b, max(a, v)) - a for v in starts[first : last + 1]]
        loc = (
            c.query_start_loc
            if a == 0 and b == starts[-1] and first == 0 and last == len(starts) - 1
            else torch.tensor(self.starts, dtype=torch.int32, device=self.dev)
        )
        self.cache = Obj(
            num_reqs=last - first,
            num_qo_tokens=b - a,
            swa_indices=None,
            swa_window_size=128,
            swa_page_size=256,
            seq_lens_cpu=c.seq_lens_cpu[first:last],
            seq_lens=c.seq_lens[first:last],
            query_start_loc=loc,
            query_pos=c.query_pos[a:b],
            swa_token_ids=wi,
            c0_combined_indices=ix,
            c0_combined_lens=lens,
        )
        self.bk = Obj(
            forward_metadata=Obj(sparse_prefill_cache=self.cache),
            head_dim_v=512,
            softmax_scale=parent.b.softmax_scale,
        )

    def invalidate(self):
        for plan in self.plans.values():
            plan.invalidate()

    def run(self, args):
        q, k, r, fb, p, m, s = args
        a, b = self.a, self.b
        owner = self.parent
        x = q[a:b]
        if not r:
            self.invalidate()
            sw = window_pool(p, k, x.device)
            if self.window is None:
                if not bool(((self.wi >= 0) & (self.wi < len(sw) * 256)).all()):
                    raise ValueError("invalid SWA token")
                self.window = Schedule(
                    self.cache.c0_combined_indices,
                    self.cache.c0_combined_lens,
                    len(self.wi),
                    owner.core,
                    owner.choice,
                    owner.align,
                )
                self.sw_rows = len(sw)
                self.v = torch.empty(
                    (len(self.wi), 1, 512), device=x.device, dtype=torch.bfloat16
                )
            if len(sw) != self.sw_rows:
                raise ValueError("SWA pool changed")
            gather_swizzled(sw, self.wi, 256, self.v, standard=True)
            self.last = (
                "window128" if self.window.useful == 128 * (b - a) else "window_masked"
            )
            return self.window(x[:, 0], self.v, s)
        if m is None:
            raise ValueError("missing page metadata")
        if a or b < len(q):
            raw = m.sparse_raw_indices(r)
            meta = Obj(
                parent=m,
                page_table=m.page_table[a:b],
                sparse_raw_indices=lambda ratio: raw[a:b],
            )
        else:
            meta = m
        z = x, k, r, fb, p, meta, s
        for j, plan in self.plans.items():
            if j != r:
                plan.invalidate()
        if r not in self.plans:
            self.plans[r] = Bank(
                self.bk,
                z,
                self.starts,
                owner.core,
                owner.choice,
                owner.align,
                owner.policy,
            )
        f = self.plans[r]
        old = f.hits
        y = f(z, owner.reuse_groups)
        self.hits += f.hits - old
        self.gathers += int(f.hits == old)
        self.last = f.last
        return y

    def details(self, r):
        if r:
            return self.plans[r].details()
        return dict(
            route="window",
            parts=[
                dict(
                    a=0,
                    b=self.b - self.a,
                    rows=0,
                    window=len(self.wi),
                    **self.window.inspect(),
                )
            ],
        )


class Union:
    def __init__(
        self,
        b,
        *,
        reuse_groups=False,
        choice="auto",
        align=1,
        core="natural",
        policy=route,
    ):
        c = self.cache = b.forward_metadata.sparse_prefill_cache
        self.b = b
        self.reuse_groups = reuse_groups
        self.choice = choice
        self.align = align
        self.core = bound(core) if isinstance(core, str) else core
        self.policy = policy
        self.dev = c.query_pos.device
        self.stream = torch.cuda.current_stream().cuda_stream
        if (
            not self.dev.type == "cuda"
            or not 1 <= c.num_reqs <= 32
            or getattr(c, "swa_indices", None) is not None
            or c.swa_page_size != 256
            or c.swa_window_size != 128
            or c.seq_lens_cpu is None
            or len(c.seq_lens_cpu) != c.num_reqs
            or len(c.seq_lens) != c.num_reqs
            or max(c.seq_lens_cpu) > CAP
            or min(c.seq_lens_cpu) < 1
            or b.head_dim_v != 512
            or not math.isclose(b.softmax_scale, 512**-0.5, rel_tol=1e-7)
            or torch.cuda.is_current_stream_capturing()
            or "C600-U" not in torch.cuda.get_device_name(self.dev)
            or torch.cuda.current_device() != self.dev.index
        ):
            raise ValueError("unsupported P ABI")
        self.n = c.num_qo_tokens
        if any(
            x.device != self.dev or not x.is_contiguous() or x.dtype != torch.int32
            for x in [
                c.query_start_loc,
                c.query_pos,
                c.swa_token_ids,
                c.c0_combined_indices,
                c.c0_combined_lens,
                c.seq_lens,
            ]
        ):
            raise ValueError("invalid P metadata")
        self.starts = starts = c.query_start_loc.cpu().tolist()
        self.real = starts[-1]
        if (
            len(starts) != c.num_reqs + 1
            or starts[0]
            or not 0 <= self.real <= self.n
            or sorted(starts) != starts
            or c.c0_combined_indices.shape != (self.n, 128)
            or c.c0_combined_lens.shape != (self.n,)
            or c.query_pos.numel() < self.real
            or c.swa_token_ids.ndim != 1
        ):
            raise ValueError("invalid true row offsets")
        self.pieces = [
            Piece(self, a, min(a + 2048, self.real), starts)
            for a in range(0, self.real, 2048)
        ]
        self.hits = self.gathers = self.fallbacks = 0
        self.last = "new"
        self.pool = None

    def invalidate(self):
        for f in self.pieces:
            f.invalidate()

    def __call__(self, *args):
        q, k, r, fb, p, m, s = args
        if self.pool is None:
            self.pool = p
        if (
            self.cache is not self.b.forward_metadata.sparse_prefill_cache
            or p is not self.pool
            or q.shape != (self.n, 1, 64, 512)
            or q.dtype != torch.bfloat16
            or q.device != self.dev
            or not q.is_contiguous()
            or q.data_ptr() % 16
            or torch.cuda.is_current_stream_capturing()
            or torch.cuda.current_device() != self.dev.index
            or torch.cuda.current_stream().cuda_stream != self.stream
            or s is None
            or s.shape != (64,)
            or s.dtype != torch.float32
            or s.device != self.dev
            or not s.is_contiguous()
            or s.data_ptr() % 16
            or r not in (0, 1, 2)
        ):
            self.invalidate()
            raise ValueError("P chunk lifetime or ABI changed")
        if self.real == 0:
            self.last = "empty_rank"
            return torch.zeros_like(q[:, 0])
        before = sum(f.hits for f in self.pieces)
        try:
            ys = [f.run(args) for f in self.pieces]
        except BaseException:
            self.invalidate()
            raise
        self.last = "+".join(f.last for f in self.pieces)
        if r:
            hit = sum(f.hits for f in self.pieces) - before == len(self.pieces)
            self.hits += int(hit)
            self.gathers += int(not hit)
        if self.real != self.n:
            ys.append(q.new_zeros((self.n - self.real, 64, 512)))
        return ys[0] if len(ys) == 1 else torch.cat(ys)

    def inspect(self, r):
        return dict(
            physical=self.n,
            real=self.real,
            hits=self.hits,
            gathers=self.gathers,
            route=self.last,
            parts=[f.details(r) for f in self.pieces],
        )
