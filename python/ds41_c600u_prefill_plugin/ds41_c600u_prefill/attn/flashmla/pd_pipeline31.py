"""Opt-in P-only layer grouping for the V4.1-Flash-1214 cache.

A PrefillChunk lives for one cache layout and one stream. The physical slot
vectors, request boundaries and page tables must stay fixed. Dynamic inputs
are refreshed on each call by default. Enable reuse_groups only for the
documented encoder producer/reader sequence with immutable compressed KV AND
raw top-k until the next producer. Call invalidate() on any intervening write.
Never substitute this object for the backend's original fallback method.
"""

from .pd_plan31 import CheckedPrefill, torch, triton, tl, mla31, gather_swizzled


@triton.jit
def _fuse(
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
    tl.store(index + row * 640 + j, y)
    j2 = tl.arange(0, 128)
    w = tl.load(sw + row * 128 + j2)
    state = tl.maximum(state, tl.max(tl.where((w < 0) | (w >= nw), 2, 0), axis=0))
    active = tl.load(sw_len + row)
    state = tl.maximum(
        state, tl.where((active != 128) | (visible < 512) | (row >= end), 1, 0)
    )
    tl.store(index + row * 640 + 512 + j2, w + nc)
    tl.store(lens + row, 640)
    tl.store(status + row, state)


class PrefillChunk:
    def __init__(self, backend, *, reuse_groups=False, compact=True, variant="direct3"):
        self.b = backend
        self.cache = backend.forward_metadata.sparse_prefill_cache
        self.reuse_groups = reuse_groups
        self.compact = compact
        self.variant = variant
        self.plans = {}
        self.saved = None
        self.last = "start"
        self.gathers = 0
        self.hits = 0
        self.fallbacks = 0

    def invalidate(self):
        self.saved = None
        for plan in self.plans.values():
            plan.invalidate()

    def inspect(self):
        return dict(
            last=self.last,
            gathers=self.gathers,
            hits=self.hits,
            fallbacks=self.fallbacks,
            plans={r: plan.inspect() for r, plan in self.plans.items()},
        )

    def original(self, args):
        self.invalidate()
        self.fallbacks += 1
        self.last = "native"
        return self.b._forward_prefill_sparse(*args)

    def __call__(self, q, layer, ratio, batch, pool, meta, sink):
        args = q, layer, ratio, batch, pool, meta, sink
        c = self.cache
        if (
            c is None
            or c is not self.b.forward_metadata.sparse_prefill_cache
            or ratio not in (0, 1, 2)
        ):
            return self.original(args)
        if ratio not in self.plans:
            self.plans[ratio] = CheckedPrefill(
                self.b, *args, variant=self.variant, compact=self.compact
            )
        f = self.plans[ratio]
        if f.mode == "native":
            return self.original(args)
        if (
            not ratio
            or not f.whole
            or c.num_reqs > 32
            or getattr(c, "swa_indices", None) is not None
        ):
            self.invalidate()
            y = f(*args)
            self.last = f.last
            if self.last == "native":
                self.fallbacks += 1
            return y
        if (
            pool is not f.args[4]
            or c.swa_token_ids is not f.wi
            or q.device != f.v.device
            or q.shape != f.args[0].shape
            or q.dtype != torch.bfloat16
            or not q.is_contiguous()
            or q.data_ptr() % 16
            or sink is None
            or sink.dtype != torch.float32
            or sink.shape != (64,)
            or not sink.is_contiguous()
            or sink.device != q.device
            or sink.data_ptr() % 16
            or torch.cuda.current_device() != q.device.index
            or torch.cuda.is_current_stream_capturing()
            or torch.cuda.current_stream().cuda_stream != f.stream
            or pool.get_swa_key_layout() != f.v4
            or pool.get_extra_key_page_size(layer) != f.ps
            or pool.get_extra_key_layout(layer) != f.v4
        ):
            return self.original(args)
        sw = pool.get_swa_key_buffer_radix(layer)
        extra = pool.get_extra_key_buffer(layer)
        g = c.compressed.get(ratio)
        if (
            sw.shape != f.sw_shape
            or sw.dtype != torch.uint8
            or sw.device != q.device
            or extra.shape != f.ex_shape
            or extra.dtype != torch.uint8
            or extra.device != q.device
            or g is None
            or g.flat_token_ids is not f.ci
        ):
            return self.original(args)
        raw = meta.sparse_raw_indices(ratio)
        n = len(q)
        if (
            raw is None
            or raw.ndim != 2
            or len(raw) < n
            or raw.shape[1] != 512
            or raw.dtype != torch.int32
            or raw.device != q.device
            or not raw.is_contiguous()
        ):
            return self.original(args)
        # Caller explicitly guarantees no intervening writes. A producer call
        # always refreshes, even if SGLang recycles a tensor at the same address.
        key = None
        if (
            self.reuse_groups
            and ratio == 2
            and 2 <= layer < 20
            and hasattr(pool, "source_layer_of")
        ):
            source = pool.source_layer_of(layer)
            if source == 2 + 6 * ((layer - 2) // 6):
                key = (
                    source,
                    extra.data_ptr(),
                    extra.stride(),
                    raw.data_ptr(),
                    id(meta),
                )
        if key is not None and layer != key[0] and self.saved == (key, layer):
            self.hits += 1
            self.last = "reader"
        else:
            self.saved = None
            if not hasattr(f, "combined"):
                shape = (n, 640)
                f.combined = (
                    f.mapped
                    if f.mapped is not None
                    else torch.empty(shape, dtype=torch.int32, device=q.device)
                )
                f.lens = torch.empty(n, dtype=torch.int32, device=q.device)
                f.status = torch.empty_like(f.lens)
            s = c.c0_combined_indices
            buffers = [
                s,
                c.c0_combined_lens,
                c.query_start_loc,
                c.query_pos,
                g.compressed_base,
                c.seq_lens,
            ]
            if s.shape != (n, 128) or any(
                t.device != q.device or t.dtype != torch.int32 or not t.is_contiguous()
                for t in buffers
            ):
                return self.original(args)
            if not (
                c.query_start_loc.numel() == c.num_reqs + 1
                and c.query_pos.numel() >= n
                and c.c0_combined_lens.numel() == n
                and g.compressed_base.numel() == c.seq_lens.numel() == c.num_reqs
            ):
                return self.original(args)
            _fuse[(n,)](
                raw,
                *buffers,
                f.inv if f.inv is not None else f.need,
                f.combined,
                f.lens,
                f.status,
                c.num_reqs,
                len(f.wi),
                f.active,
                ratio,
                f.inv is not None,
                c.num_reqs.bit_length(),
                num_warps=2,
            )
            verdict = int(f.status.cpu().numpy().max())
            if verdict > 1:
                self.invalidate()
                self.last = "invalid"
                raise ValueError("invalid P-side request-local or window indices")
            if verdict:
                return self.original(args)
            gather_swizzled(extra, f.ids, f.ps, f.v[: f.active], standard=True)
            self.gathers += 1
            self.last = "producer"
        gather_swizzled(sw, f.wi, 256, f.v[f.active :], standard=True)
        self.saved = (key, layer + 1) if key is not None else None
        return mla31.Bound(
            q[:, 0], f.v, f.combined[:, None], sink, f.lens, self.variant
        )()[0]
