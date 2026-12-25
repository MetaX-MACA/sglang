"""Cache only frozen compressed input for consecutive V4.1 P readers.

Partial chunks have their own index snapshots. Neither the original metadata
nor the backend's shared combined-index buffers are used as frozen copies.
Call invalidate() before any in-place mutation of source KV or raw indices.
"""

from functools import lru_cache
from .pd_first31 import first
from .pd_plan31 import mla31, torch, gather_swizzled


def guard(t, args, f):
    q, k, r, fb, p, m, s = args
    c = t.cache
    if (
        not t.reuse_groups
        or r != 2
        or not 2 <= k < 20
        or c is None
        or c.num_reqs > 32
        or c is not t.b.forward_metadata.sparse_prefill_cache
        or getattr(c, "swa_indices", None) is not None
        or not hasattr(p, "source_layer_of")
        or f is None
        or f.mode != "segments"
        or p is not f.args[4]
        or c.swa_token_ids is not f.wi
        or q.device != f.v.device
        or q.shape != f.args[0].shape
        or q.dtype != torch.bfloat16
        or not q.is_contiguous()
        or q.data_ptr() % 16
        or s is None
        or s.dtype != torch.float32
        or s.shape != (64,)
        or not s.is_contiguous()
        or s.device != q.device
        or s.data_ptr() % 16
        or torch.cuda.current_device() != q.device.index
        or torch.cuda.is_current_stream_capturing()
        or torch.cuda.current_stream().cuda_stream != f.stream
        or p.get_swa_key_layout() != f.v4
        or p.get_extra_key_page_size(k) != f.ps
        or p.get_extra_key_layout(k) != f.v4
    ):
        return None
    source = p.source_layer_of(k)
    if source != 2 + 6 * ((k - 2) // 6):
        return None
    ex = p.get_extra_key_buffer(k)
    sw = p.get_swa_key_buffer_radix(k)
    g = c.compressed.get(r)
    if (
        sw.shape != f.sw_shape
        or sw.dtype != torch.uint8
        or sw.device != q.device
        or ex.shape != f.ex_shape
        or ex.dtype != torch.uint8
        or ex.device != q.device
        or g is None
        or g.flat_token_ids is not f.ci
    ):
        return None
    raw = m.sparse_raw_indices(r)
    if (
        raw is None
        or raw.ndim != 2
        or len(raw) < len(q)
        or raw.shape[1] != 512
        or raw.dtype != torch.int32
        or raw.device != q.device
        or not raw.is_contiguous()
    ):
        return None
    return (source, ex.data_ptr(), ex.stride(), raw.data_ptr(), id(m)), sw, ex, raw, g


def execute(f, args, sw, index, length):
    q, k, r, fb, p, m, s = args
    gather_swizzled(sw, f.wi, 256, f.v[f.active :], standard=True)
    mult = len(f.ranges) > 1
    if mult:
        out = torch.empty_like(q[:, 0])
    for a, e, fast in f.ranges:
        if fast:
            op = mla31.Bound(
                q[a:e, 0], f.v, index[a:e, None], s, length[a:e], f.variant
            )
            op.out = out[a:e], *op.out[1:]
            op()
        else:
            extra = dict(out=out[a:e]) if mult else {}
            y = f.mla(
                q=q[a:e, 0],
                kv=f.v,
                indices=index[a:e, None],
                sm_scale=f.b.softmax_scale,
                d_v=512,
                attn_sink=s,
                topk_length=length[a:e],
                **extra,
            )[0]
            if not mult:
                return y
            if y.data_ptr() != out[a:e].data_ptr():
                out[a:e].copy_(y)
    return out


@lru_cache(None)
def reuse(key, tracker=None, cls=None):
    base = first(key, tracker, cls)

    class Reuse(base):
        frozen = None

        def invalidate(self):
            self.frozen = None
            super().invalidate()

        def __call__(self, *args):
            q, k, r, fb, p, m, s = args
            old = self.frozen
            self.frozen = None
            if r != 2 or not self.reuse_groups:
                return super().__call__(*args)
            if old is not None and old[0] == k:
                f = self.plans.get(2)
                test = guard(self, args, f)
                if test is not None and test[0] == old[1] and k != test[0][0]:
                    y = execute(f, args, test[1], old[2], old[3])
                    self.frozen = (k + 1, *old[1:])
                    self.hits += 1
                    self.last = "partial_reader"
                    return y
            y = super().__call__(*args)
            f = self.plans.get(2)
            if self.last == "native" or f is None or f.mode != "segments":
                return y
            test = guard(self, args, f)
            if test is None:
                return y
            code, sw, ex, raw, g = test
            # Keep references to raw, extra and metadata to preclude address
            # recycling. The producer already ran all map/length checks.
            ix = f.mapped if f.inv is not None else g.combined_indices
            self.frozen = (k + 1, code, ix.clone(), g.combined_lens.clone(), ex, raw, m)
            self.gathers += 1
            self.last = "partial_source"
            return y

    return Reuse
