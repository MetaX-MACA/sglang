"""P-side optimization for one immutable chunk layout and mutable per-layer top-k.

Use one CheckedPrefill instance per chunk, ratio, workspace and stream. Bind after
the server has built the SparsePrefillChunkCache. Never modify the physical slot
vectors, request boundaries or page layout while the object is live. Changes to
page *contents*, query, layer, sink and raw top-k are supported. Use the original
method unmodified for unsupported shapes. This code never patches SGLang.
"""

from itertools import accumulate
import math
import torch
import triton
import triton.language as tl
from . import mla31
from .adapter31 import validate_pool, gather_swizzled


@triton.jit
def _map_check(
    ix,
    lens,
    remap,
    dst,
    need,
    flags,
    n,
    nk,
    MAP: tl.constexpr,
    PARTS: tl.constexpr,
    B: tl.constexpr,
):
    # One program scans B keys. Each program tests one contiguous record of
    # lengths as well, for the first ceil(rows / B) programs.
    i = tl.program_id(0)
    k = i * B + tl.arange(0, B)
    valid = k < n * 640
    j = tl.load(ix + k, valid, other=0)
    bad = (j < 0) | (j >= nk)
    if MAP:
        v = tl.load(remap + j, valid & ~bad, other=-1)
        tl.store(dst + k, v, valid)
    if PARTS:
        bad = bad & (tl.load(need + k // 640, valid, other=0) != 0)
    if i * B < n:
        length = tl.load(lens + k, k < n, other=640)
        if PARTS:
            must = tl.load(need + k, k < n, other=0)
            bad = bad | ((must != 0) & (length != 640)) | (length < 0) | (length > 640)
        else:
            bad = bad | (length != 640)
    tl.store(flags + i, tl.max(bad.to(tl.int32), axis=0))


def parts_for(cache, ratio):
    # Read the CP geometry once. Split each request only where the initial
    # causal rows have fewer than 512 compressed keys or 128 window positions.
    n = cache.num_qo_tokens
    if min(cache.seq_lens_cpu) >= 512 * ratio + n * 8 and cache.num_reqs == 1:
        # Still check every combined key before using a specialized kernel.
        return [(0, n, True)]
    starts = cache.query_start_loc.cpu().tolist()
    first = (
        cache.query_pos[cache.query_start_loc[:-1].long().clamp_max(n - 1)]
        .cpu()
        .tolist()
    )
    if all(p + 1 >= 512 * ratio for p in first):
        return [(0, n, True)]
    # A partial run is uncommon. Read positions directly to avoid relying on
    # CP padding, a particular alignment of request boundaries or a CP rank.
    positions = cache.query_pos.cpu().tolist()
    spans = []

    def push(b, e, direct):
        if e <= b:
            return
        if spans and spans[-1][2] == direct and b == spans[-1][1]:
            spans[-1] = (spans[-1][0], e, direct)
        else:
            spans.append((b, e, direct))

    for b, e in zip(starts, starts[1:]):
        j = max(
            (k + 1 for k in range(b, e) if positions[k] + 1 < 512 * ratio), default=b
        )
        cut = min(e, b + ((j - b + 15) // 16) * 16)
        if e - cut < 128:
            cut = e
        push(b, cut, False)
        push(cut, e, True)
    push(starts[-1], n, False)
    if sum(e - b for b, e, fast in spans if fast) < n // 2:
        return [(0, n, False)]
    return spans


def fold_prefix(ci, nw, cache, ratio):
    # Compare actual physical positions, never just equal token counts.
    # Distinct page mappings must never be merged.
    lengths = [s // ratio for s in cache.seq_lens_cpu]
    assert sum(lengths) == len(ci)
    if len(lengths) < 2 or min(lengths) < 1024:
        return ci, None, 0
    offsets = list(accumulate([0] + lengths))
    size = min(lengths)
    all_first = torch.stack([ci[a : a + size] for a in offsets[:-1]])
    j = torch.arange(size, device=ci.device, dtype=torch.int32)
    same = (all_first[1:] == all_first[0:1]).all(0)
    prefix = int(torch.where(same, size, j).min())
    if prefix * (len(lengths) - 1) < 4096:
        return ci, None, 0
    # Keep the first sequence unmodified. For subsequent sequences the common
    # prefix maps to its first occurrence, and only the live suffix is gathered.
    unique = torch.cat(
        [ci[: lengths[0]]]
        + [ci[a + prefix : b] for a, b in zip(offsets[1:-1], offsets[2:])]
    )
    before = torch.arange(len(ci) + nw, device=ci.device, dtype=torch.int32)
    inv = before.clone()
    # Only performed once for this chunk. Windows remain disjoint.
    for i, (b, e) in enumerate(zip(offsets[1:-1], offsets[2:]), 1):
        inv[b : b + prefix].copy_(before[:prefix])
        inv[b + prefix : e].sub_(i * prefix)
    inv[len(ci) :].sub_(len(ci) - len(unique))
    return unique, inv, prefix


class CheckedPrefill:
    """Single-stream eager adapter. Call only on the P-side full-chunk path."""

    def __init__(
        self,
        b,
        q,
        layer,
        ratio,
        batch,
        pool,
        meta,
        sink,
        *,
        variant="direct3",
        compact=True,
        keep_source=False,
    ):
        from sglang.srt.layers.attention.deepseek_v4_backend import KVLayout
        from flash_mla import flash_mla_sparse_fwd

        self.mla = flash_mla_sparse_fwd
        self.v4 = KVLayout.V4
        self.b = b
        self.args = (q, layer, ratio, batch, pool, meta, sink)
        self.ratio = ratio
        self.mode = "native"
        self.last = "native"
        self.variant = variant
        self.keep_source = keep_source
        self.saved = None
        self.gathers = 0
        self.hits = 0
        self.prefix = 0
        self.ranges = []
        if (
            ratio not in (0, 1, 2)
            or variant not in mla31.metadata()["standard"]
            or not q.is_cuda
            or q.ndim != 4
            or q.shape[1:] != (1, 64, 512)
            or not 1 <= len(q) <= 16384
            or not q.is_contiguous()
            or q.dtype != torch.bfloat16
            or torch.cuda.current_device() != q.device.index
            or torch.cuda.is_current_stream_capturing()
            or "C600-U" not in torch.cuda.get_device_name(q.device)
            or b.head_dim_v != 512
            or not math.isclose(b.softmax_scale, 512**-0.5, rel_tol=1e-7)
        ):
            return
        self.stream = torch.cuda.current_stream().cuda_stream
        cache = b.forward_metadata.sparse_prefill_cache
        if (
            cache is None
            or cache.swa_page_size != 256
            or cache.swa_window_size != 128
            or cache.num_qo_tokens != len(q)
            or cache.seq_lens_cpu is None
            or pool.get_swa_key_layout() != self.v4
        ):
            return
        self.cache = cache
        wi = self.wi = cache.swa_token_ids
        sw = pool.get_swa_key_buffer_radix(layer)
        self.sw_shape = sw.shape
        if sw.dtype != torch.uint8:
            return
        self.nc = 0
        self.inv = None
        if ratio:
            size = self.ps = 256 // ratio
            if (
                pool.get_extra_key_page_size(layer) != size
                or pool.get_extra_key_layout(layer) != self.v4
            ):
                return
            ex = pool.get_extra_key_buffer(layer)
            if ex.dtype != torch.uint8:
                return
            ci = cache.ensure_compressed(ratio, meta.page_table, size).flat_token_ids
            self.ci = ci
            self.ex_shape = ex.shape
            self.nc = len(ci)
        self.total = self.nc + len(wi)
        if not 1 <= self.total <= 1048576:
            return
        self.active = self.nc
        if ratio:
            if compact:
                self.ids, self.inv, self.prefix = fold_prefix(ci, len(wi), cache, ratio)
            else:
                self.ids = ci
            self.active = len(self.ids)
        used = self.active + len(wi)
        # A private padded allocation prevents any alias with the stock workspace.
        # The instance must be kept alive while these tensors are in use.
        self.v = torch.empty(
            ((used + 511) // 512 * 512, 1, 512), device=q.device, dtype=q.dtype
        )[:used]
        try:
            validate_pool(sw, wi, 256, self.v[self.active :])
            good = ((wi >= 0) & (wi < len(sw) * 256)).all()
            if ratio:
                validate_pool(ex, self.ids, self.ps, self.v[: self.active])
                good = good & ((ci >= 0) & (ci < len(ex) * self.ps)).all()
            if not bool(good):
                return
        except ValueError:
            return
        if ratio:
            self.ranges = parts_for(cache, ratio)
            self.whole = self.ranges == [(0, len(q), True)]
            self.need = torch.zeros(len(q), dtype=torch.int32, device=q.device)
            for a, z, fast in self.ranges:
                if fast:
                    self.need[a:z].fill_(1)
            self.flags = torch.empty(
                triton.cdiv(len(q) * 640, 2048), device=q.device, dtype=torch.int32
            )
            self.mapped = (
                torch.empty((len(q), 640), device=q.device, dtype=torch.int32)
                if self.inv is not None
                else None
            )
            self.mode = (
                "segments"
                if not self.whole
                else ("shared" if self.inv is not None else "direct")
            )
        else:
            self.mode = "window"
            self.ranges = [(0, len(q), False)]

    def inspect(self):
        return dict(
            mode=self.mode,
            last=self.last,
            shared_slots=self.prefix,
            original=getattr(self, "nc", 0),
            gathered=getattr(self, "active", 0),
            spans=self.ranges,
            variant=self.variant,
            gathers=self.gathers,
            hits=self.hits,
        )

    def invalidate(self):
        # Required on any new write to a shared compressed pool while explicitly
        # opting in to source reuse, even when the data pointer is unchanged.
        self.saved = None

    def fallback(self, args):
        self.invalidate()
        self.last = "native"
        return self.b._forward_prefill_sparse(*args)

    def __call__(self, *new):
        args = new or self.args
        q, layer, ratio, batch, pool, meta, sink = args
        if (
            self.mode == "native"
            or ratio != self.ratio
            or pool is not self.args[4]
            or self.b.forward_metadata.sparse_prefill_cache is not self.cache
            or self.cache.swa_token_ids is not self.wi
            or q.device != self.v.device
            or q.shape != self.args[0].shape
            or q.dtype != self.v.dtype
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
            or torch.cuda.current_stream().cuda_stream != self.stream
            or pool.get_swa_key_layout() != self.v4
        ):
            return self.fallback(args)
        sw = pool.get_swa_key_buffer_radix(layer)
        if (
            sw.shape != self.sw_shape
            or sw.dtype != torch.uint8
            or sw.device != q.device
        ):
            return self.fallback(args)
        if ratio:
            if (
                pool.get_extra_key_page_size(layer) != self.ps
                or pool.get_extra_key_layout(layer) != self.v4
            ):
                return self.fallback(args)
            extra = pool.get_extra_key_buffer(layer)
            if (
                extra.shape != self.ex_shape
                or extra.dtype != torch.uint8
                or extra.device != q.device
            ):
                return self.fallback(args)
            ci, ix, lens = self.cache.layer_inputs(ratio, meta, self.ps)
            if ci is not self.ci:
                return self.fallback(args)
            try:
                mla31._check_layout(q[:, 0], self.v, ix[:, None], sink, lens)
            except ValueError:
                return self.fallback(args)
            mapped = self.mapped if self.inv is not None else ix
            _map_check[(len(self.flags),)](
                ix,
                lens,
                self.inv if self.inv is not None else self.need,
                mapped,
                self.need,
                self.flags,
                len(q),
                self.total,
                self.inv is not None,
                not self.whole,
                2048,
                num_warps=2,
            )
            if self.flags.cpu().numpy().any():
                return self.fallback(args)
            ix = mapped
            key = None
            if self.keep_source and hasattr(pool, "source_layer_of"):
                key = (pool.source_layer_of(layer), extra.data_ptr(), extra.stride())
            if key is None or self.saved != key:
                gather_swizzled(
                    extra, self.ids, self.ps, self.v[: self.active], standard=True
                )
                self.saved = key
                self.gathers += 1
            else:
                self.hits += 1
        else:
            ix, lens = self.cache.c0_combined_indices, self.cache.c0_combined_lens
        gather_swizzled(sw, self.wi, 256, self.v[self.active :], standard=True)
        self.last = self.mode
        if ratio and self.whole:
            return mla31.Bound(
                q[:, 0], self.v, ix[:, None], sink, lens, self.variant
            )()[0]
        if len(self.ranges) == 1 and not self.ranges[0][2]:
            return self.mla(
                q=q[:, 0],
                kv=self.v,
                indices=ix[:, None],
                sm_scale=self.b.softmax_scale,
                d_v=512,
                attn_sink=sink,
                topk_length=lens,
            )[0]
        output = torch.empty_like(q[:, 0])
        for a, z, fast in self.ranges:
            if fast:
                f = mla31.Bound(
                    q[a:z, 0], self.v, ix[a:z, None], sink, lens[a:z], self.variant
                )
                f.out = output[a:z], f.out[1], f.out[2]
                f()
            else:
                o = self.mla(
                    q=q[a:z, 0],
                    kv=self.v,
                    indices=ix[a:z, None],
                    sm_scale=self.b.softmax_scale,
                    d_v=512,
                    attn_sink=sink,
                    topk_length=lens[a:z],
                    out=output[a:z],
                )[0]
                if o.data_ptr() != output[a:z].data_ptr():
                    output[a:z].copy_(o)
        return output
