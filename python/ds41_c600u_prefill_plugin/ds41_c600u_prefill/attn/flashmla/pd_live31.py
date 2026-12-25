"""Chunk-local V4.1 gather. Keep only the physical keys selected by this P call.
A validated request table provides one page list per query, as in SGLang.
No conversion of the full history. No change to the requested key multiset.
"""

import math
from .pd_plan31 import torch, triton, tl, gather_swizzled, validate_pool, mla31
from .pd_lane31 import HalfGrid

CAP = 1048576
NW = 32768


@triton.jit
def _visit(
    table,
    raw,
    pos,
    window,
    counts,
    starts,
    seq,
    slots,
    owner,
    flags,
    first,
    nr,
    nw,
    np,
    stride,
    cols,
    R: tl.constexpr,
    PS: tl.constexpr,
    NB: tl.constexpr,
    UNIQUE: tl.constexpr,
):
    i = tl.program_id(0) + first
    lo = 0
    hi = nr
    for _ in tl.static_range(NB):
        m = (lo + hi + 1) // 2
        p = tl.load(starts + m)
        lo = tl.where(p <= i, m, lo)
        hi = tl.where(p <= i, hi, m - 1)
    rid = tl.minimum(lo, nr - 1)
    seqlen = tl.load(seq + rid)
    t = tl.load(pos + i) + 1
    limit = tl.minimum(t, seqlen) // R
    j = tl.arange(0, 512)
    idx = tl.load(raw + i * 512 + j)
    use = (idx >= 0) & (idx < limit) & (idx // PS < cols)
    page = tl.load(table + i.to(tl.int64) * stride + idx // PS, use, other=-1)
    valid = use & (page >= 0) & (page < np)
    phys = tl.where(valid, page * PS + idx % PS, -1)
    tl.store(slots + i * 512 + j, phys)
    if UNIQUE:
        tl.atomic_xchg(
            owner + tl.maximum(phys, 0), i * 512 + j, mask=valid, sem="relaxed"
        )
    bad = (idx < -1) | ((idx >= 0) & ~valid)
    state = tl.max(tl.where(bad, 2, tl.where(idx < 0, 1, 0)), axis=0)
    cols2 = tl.arange(0, 128)
    length = tl.load(counts + i)
    sw = tl.load(window + i * 128 + cols2)
    badsw = (cols2 < length) & ((sw < -1) | (sw >= nw))
    state = tl.maximum(
        state,
        tl.max(tl.where(badsw, 2, tl.where((cols2 < length) & (sw < 0), 1, 0)), axis=0),
    )
    state = tl.maximum(
        state,
        tl.where(
            (length < 0) | (length > 128) | (t < 1) | (t > seqlen) | (lo >= nr),
            2,
            tl.where(length < 128, 1, 0),
        ),
    )
    tl.store(flags + i, state)


@triton.jit
def _compact(slots, owner, remap, ids, count, first, n, B: tl.constexpr):
    k = tl.program_id(0) * B + tl.arange(0, B)
    i = first * 512 + k
    x = tl.load(slots + i, k < n * 512, other=-1)
    j = tl.maximum(x, 0)
    who = tl.load(owner + j, x >= 0, other=-1)
    chosen = who == i
    a = chosen.to(tl.int32)
    total = tl.sum(a, axis=0)
    z = tl.atomic_add(count, total, sem="relaxed")
    dst = z + tl.cumsum(a, axis=0) - 1
    tl.store(ids + first * 512 + dst, j, chosen)
    tl.store(remap + j, dst, chosen)


@triton.jit
def _route(slots, remap, window, counts, out, first, nc, UNIQUE: tl.constexpr):
    row = tl.program_id(0)
    i = row + first
    j = tl.arange(0, 512)
    x = tl.load(slots + i * 512 + j)
    if UNIQUE:
        loc = tl.load(remap + tl.maximum(x, 0), x >= 0, other=-1)
    else:
        loc = tl.where(x >= 0, row * 512 + j, -1)
    tl.store(out + i * 640 + j + tl.where(j >= 64, 128, 0), loc)
    k = tl.arange(0, 128)
    w = tl.load(window + i * 128 + k)
    l = tl.load(counts + i)
    tl.store(out + i * 640 + 64 + k, tl.where((k < l) & (w >= 0), w + nc, -1))


def eligible(b, args):
    q, k, r, fb, p, m, s = args
    c = b.forward_metadata.sparse_prefill_cache
    if not (
        r in (1, 2)
        and c is not None
        and c.seq_lens_cpu is not None
        and getattr(c, "swa_indices", None) is None
        and 1 <= c.num_reqs <= 32
        and c.swa_window_size == 128
        and c.swa_page_size == 256
        and 1 <= len(q) <= 2048
        and len(q) == c.num_qo_tokens
        and q.ndim == 4
        and q.shape[1:] == (1, 64, 512)
        and q.is_cuda
        and q.is_contiguous()
        and q.dtype == torch.bfloat16
        and q.data_ptr() % 16 == 0
        and torch.cuda.current_device() == q.device.index
        and "C600-U" in torch.cuda.get_device_name(q.device)
        and not torch.cuda.is_current_stream_capturing()
        and b.head_dim_v == 512
        and math.isclose(b.softmax_scale, 512**-0.5, rel_tol=1e-7)
        and s is not None
        and s.shape == (64,)
        and s.is_contiguous()
        and s.dtype == torch.float32
        and s.device == q.device
        and s.data_ptr() % 16 == 0
    ):
        return False
    return True


class Live:
    def __init__(self, b, args, unique=True, cls=HalfGrid):
        from sglang.srt.layers.attention.deepseek_v4_backend import KVLayout

        self.v4 = KVLayout.V4
        self.b = b
        self.args = args
        self.unique = unique
        self.cls = cls
        q, k, r, fb, p, m, s = args
        self.r = r
        self.ps = 256 // r
        self.n = len(q)
        self.dev = q.device
        self.stream = torch.cuda.current_stream().cuda_stream
        c = self.cache = b.forward_metadata.sparse_prefill_cache
        self.wi = c.swa_token_ids
        self.nw = len(self.wi)
        self.entries = []
        self.state = None
        self.saved = None
        self.mode = "live"
        self.last = "empty"
        self.ready = False
        self.gathers = self.hits = 0
        self.rawref = None
        self.v = None
        if not eligible(b, args):
            return
        if (
            not 0 < self.nw <= NW
            or c.num_reqs != len(c.seq_lens_cpu)
            or max(c.seq_lens_cpu) > CAP
        ):
            return
        if not (
            c.query_start_loc.shape == (c.num_reqs + 1,)
            and c.seq_lens.shape == (c.num_reqs,)
            and c.c0_combined_indices.shape == (self.n, 128)
            and c.c0_combined_lens.shape == (self.n,)
            and c.query_pos.numel() >= self.n
            and self.wi.ndim == 1
        ):
            return
        if any(
            x.device != q.device or not x.is_contiguous() or x.dtype != torch.int32
            for x in [
                self.wi,
                c.c0_combined_indices,
                c.c0_combined_lens,
                c.query_pos,
                c.query_start_loc,
                c.seq_lens,
            ]
        ):
            return
        starts = c.query_start_loc.cpu().tolist()
        if (
            starts[0]
            or starts[-1] != self.n
            or sorted(starts) != starts
            or list(c.seq_lens_cpu) != c.seq_lens.cpu().tolist()
        ):
            return
        pools = self.check(args)
        if pools is None:
            return
        sw, ex, raw, table = pools
        self.spec = (len(sw), len(ex))
        slots = len(ex) * self.ps
        if slots <= 0 or slots > CAP * 64:
            return
        if not bool(((self.wi >= 0) & (self.wi < len(sw) * 256)).all()):
            raise ValueError("invalid SWA gather position")

        def ints(*size):
            return torch.empty(size, device=q.device, dtype=torch.int32)

        self.slots = ints(self.n * 512)
        self.owner = ints(slots) if unique else self.slots
        self.remap = ints(slots) if unique else self.slots
        self.ids = ints(self.n * 512) if unique else self.slots
        self.combined = ints(self.n, 640)
        self.lens = ints(self.n).fill_(640)
        self.flags = ints(self.n + 1)
        self.ready = True

    def check(self, args):
        q, k, r, fb, p, m, s = args
        c = self.cache
        if (
            r != self.r
            or p is not self.args[4]
            or c is not self.b.forward_metadata.sparse_prefill_cache
            or c.swa_token_ids is not self.wi
            or q.device != self.dev
            or len(q) != self.n
            or not eligible(self.b, args)
            or torch.cuda.current_stream().cuda_stream != self.stream
            or p.get_swa_key_layout() != self.v4
            or p.get_extra_key_layout(k) != self.v4
            or p.get_extra_key_page_size(k) != self.ps
        ):
            return None
        sw = p.get_swa_key_buffer_radix(k)
        ex = p.get_extra_key_buffer(k)
        raw = m.sparse_raw_indices(r)
        table = getattr(m, "page_table", None)
        if not (
            raw is not None
            and raw.ndim == 2
            and len(raw) >= len(q)
            and raw.shape[1] == 512
            and raw.is_contiguous()
            and table is not None
            and table.ndim == 2
            and len(table) >= len(q)
            and table.stride(1) == 1
            and table.stride(0) >= table.shape[1]
            and table.shape[1] * self.ps >= max(c.seq_lens_cpu) // r
            and all(
                t.dtype == torch.int32 and t.device == q.device for t in (raw, table)
            )
        ):
            return None
        if any(
            t.ndim != 2
            or t.dtype != torch.uint8
            or not len(t)
            or t.shape[1] < 584 * a
            or t.device != q.device
            or t.stride(1) != 1
            or t.stride(0) < t.shape[1]
            or (t.shape[1] | t.stride(0) | t.data_ptr()) % 2
            for t, a in [(sw, 256), (ex, self.ps)]
        ):
            return None
        if hasattr(self, "spec") and self.spec != (len(sw), len(ex)):
            return None
        return sw, ex, raw, table

    def invalidate(self):
        self.saved = None
        self.rawref = None

    def inspect(self):
        return dict(
            mode=self.mode,
            last=self.last,
            gathers=self.gathers,
            hits=self.hits,
            distinct=self.unique,
            rows=[(a, b, c, d) for a, b, c, d, _ in self.entries],
        )

    def refresh(self, ex, raw, table, a, b):
        c = self.cache
        n = b - a
        self.flags[-1:].zero_()
        _visit[(n,)](
            table,
            raw,
            c.query_pos,
            c.c0_combined_indices,
            c.c0_combined_lens,
            c.query_start_loc,
            c.seq_lens,
            self.slots,
            self.owner,
            self.flags,
            a,
            c.num_reqs,
            self.nw,
            len(ex),
            table.stride(0),
            table.shape[1],
            self.r,
            self.ps,
            c.num_reqs.bit_length(),
            self.unique,
            num_warps=2,
        )
        if self.unique:
            _compact[(triton.cdiv(n * 512, 512),)](
                self.slots,
                self.owner,
                self.remap,
                self.ids,
                self.flags[-1:],
                a,
                n,
                512,
                num_warps=4,
            )
        check = self.flags.cpu().numpy()
        verdict = int(check[a:b].max())
        nc = int(check[-1]) if self.unique else n * 512
        if verdict > 1 or not 0 <= nc <= n * 512:
            self.last = "invalid"
            raise ValueError(
                "invalid request-local key, physical page, window slot or count"
            )
        if nc + self.nw > CAP:
            # The last few rows must be split only for an almost disjoint
            # selection across many very long, independent requests.
            mid = a + n // 2
            if mid == a:
                raise ValueError("SWA too large")
            self.refresh(ex, raw, table, a, mid)
            self.refresh(ex, raw, table, mid, b)
            return
        _route[(n,)](
            self.slots,
            self.remap,
            c.c0_combined_indices,
            c.c0_combined_lens,
            self.combined,
            a,
            nc,
            self.unique,
            num_warps=2,
        )
        size = nc + self.nw
        # Reuse bounded storage between calls at a variable live length.
        room = min(
            CAP,
            min(len(ex) * self.ps, n * 512) + self.nw
            if self.unique
            else n * 512 + self.nw,
        )
        if a == 0 and b == self.n:
            if self.v is None:
                self.v = torch.empty(
                    ((room + 511) // 512 * 512, 1, 512),
                    device=self.dev,
                    dtype=torch.bfloat16,
                )
            v = self.v[:size]
        else:
            v = torch.empty(
                ((size + 511) // 512 * 512, 1, 512),
                device=self.dev,
                dtype=torch.bfloat16,
            )[:size]
        if nc:
            gather_swizzled(
                ex, self.ids[a * 512 : a * 512 + nc], self.ps, v[:nc], standard=True
            )
        self.entries.append((a, b, nc, verdict, v))

    def __call__(self, args, reuse=False):
        if not self.ready:
            return None
        pools = self.check(args)
        if pools is None:
            self.invalidate()
            return None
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
                    id(m),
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
        anymask = False
        for a, b, nc, mask, v in self.entries:
            gather_swizzled(sw, self.wi, 256, v[nc:], standard=True)
            z = (q[a:b, 0], v, self.combined[a:b, None], s, self.lens[a:b])
            if mask:
                from flash_mla import flash_mla_sparse_fwd

                y = flash_mla_sparse_fwd(
                    q=z[0],
                    kv=v,
                    indices=z[2],
                    attn_sink=s,
                    topk_length=z[4],
                    d_v=512,
                    sm_scale=self.b.softmax_scale,
                )[0]
                anymask = True
            else:
                mla31._check_layout(*z)
                y = self.cls(*z, "direct3")()[0]
            ys.append(y)
        if key is not None:
            self.saved = (key, k + 1)
            self.rawref = (m, ex, raw, table)
        self.last = (
            "live_" + ("masked_" if anymask else "") + ("reader" if hit else "source")
        )
        return ys[0] if len(ys) == 1 else torch.cat(ys)
