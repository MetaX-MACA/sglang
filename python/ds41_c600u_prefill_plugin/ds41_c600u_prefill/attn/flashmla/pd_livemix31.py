"""Checked masked long P. Reorder the valid keys without removing duplicates."""

from functools import lru_cache
from .pd_rows31 import Rows, assembly
from .pd_lane31 import validate
from .pd_live31 import Live, torch, triton, tl, gather_swizzled, mla31, CAP
from .pd_counts31 import _finite

IMAGES = {
    4: (
        "1fe8ca8b398295112daa8cfcb12be2a5384c56091fabb83004a51ffe1d181636",
        "b178476b5e7072c735260898744450041c5d5a4a0d61a36bf10f8a6e329c0a62",
    ),
    8: (
        "e677beb1d804875e699782fc96256cbdc7c417ff3df84175cef6c7f3de814a6a",
        "6949d02effa5a1b09fffc8fa0706321c3982da3bc44be23e44aff525a5e30060",
    ),
    14: (
        "080b1f59df3923947a36175dc3988c2e7b989ae522017ac869eb06e0d0501890",
        "6815dfc61f0f206a9254e3722bb038aa6e31eaf31b4d2b082ec6df895c5430e8",
    ),
    20: (
        "6148375210a93aff19473a28dc6634e5cc3e3443c7626d71b6b0ebd815226610",
        "c9caf6993c54b5ddde62bd85afec1beb3637be21f55ae7964962869ce478e7a0",
    ),
}


@lru_cache(None)
def image(dev, tiles):
    return validate(assembly(dict(tiles=tiles)), *IMAGES[tiles], dev)


@triton.jit
def _remove_holes(ix, out, length, flags, nk):
    i = tl.program_id(0)
    j = tl.arange(0, 1024)
    k = tl.load(ix + i * 640 + j, j < 640, other=-1)
    valid = (k >= 0) & (k < nk)
    mask = valid.to(tl.int32)
    size = tl.sum(mask, 0)
    count = tl.cumsum(mask, 0)
    col = tl.where(valid, count - 1, size + j - count)
    tl.store(out + i * 640 + col, tl.where(valid, k, 0), j < 640)
    tl.store(length + i, tl.maximum(size, 1))
    tl.store(
        flags + i,
        tl.maximum(
            tl.max(((k < -1) | (k >= nk)).to(tl.int32), 0) * 2, (size == 0).to(tl.int32)
        ),
    )


class Sparse(Live):
    def refresh(self, ex, raw, table, a, b):
        if not self.unique and (b - a) * 512 + self.nw > CAP:
            # A direct plan can determine this split before any work or sync.
            mid = (a + b) // 2
            self.refresh(ex, raw, table, a, mid)
            self.refresh(ex, raw, table, mid, b)
            return
        return super().refresh(ex, raw, table, a, b)

    def mixed(self, z, a, b, hit):
        q, v, i, s, l = z
        n = b - a
        if not hasattr(self, "clean"):
            self.clean = torch.empty_like(self.combined)
            self.lengths = torch.ones(4096, device=self.dev, dtype=torch.int32)
            self.checks = torch.empty(self.n, device=self.dev, dtype=torch.int32)
            self.panel = image(self.dev.index, 20)
            self.rejects = 0
        if not hit:
            _remove_holes[(n,)](
                i,
                self.clean[a:b],
                self.lengths[a:b],
                self.checks[a:b],
                len(v),
                num_warps=4,
            )
        op = Rows((q, v, self.clean[a:b, None], s, self.lengths[a:b]), 20, self.panel)
        y, m, h = op()
        # Keep per-row tests intact across grouped readers.
        if not hasattr(self, "status"):
            self.status = torch.empty(
                self.n + (self.n + 15) // 16, device=self.dev, dtype=torch.int32
            )
        self.status[:n].copy_(self.checks[a:b])
        blocks = (n + 15) // 16
        _finite[(blocks,)](m, h, self.status, n, num_warps=4)
        status = int(self.status[: n + blocks].cpu().numpy().max())
        if status > 1:
            raise ValueError("invalid compacted P index")
        if status:
            from flash_mla import flash_mla_sparse_fwd

            self.rejects += 1
            return flash_mla_sparse_fwd(
                q=q,
                kv=v,
                indices=i,
                attn_sink=s,
                topk_length=l,
                d_v=512,
                sm_scale=self.b.softmax_scale,
            )[0]
        return y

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
                y = self.mixed(z, a, b, hit)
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
