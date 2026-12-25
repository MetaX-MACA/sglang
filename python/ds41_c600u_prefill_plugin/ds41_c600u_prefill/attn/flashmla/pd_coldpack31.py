"""P first chunks. Execute only disjoint rows with exact length and valid keys."""

import math
import numpy as np
from functools import lru_cache
from types import FunctionType
from .pd_fast31 import Guarded, _window, torch, chunk


def segments(flags, n):
    # A 1 marks an eight-row packet with at least one short/masked row.
    assert min(flags) >= 0 and max(flags) <= 1 and len(flags) == (n + 7) // 8
    cuts = [0] + [int(x + 1) * 8 for x in np.flatnonzero(flags[:-1] != flags[1:])] + [n]
    return [(a, b, bool(flags[a // 8])) for a, b in zip(cuts, cuts[1:])]


import triton
import triton.language as tl


@triton.jit
def _rows(
    x, y, p, ix, iy, lx, ly, WIDTH: tl.constexpr, B: tl.constexpr, SEND: tl.constexpr
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    j = tl.arange(0, B)
    other = tl.load(p + row)
    col = tile * B + j
    if SEND:
        a = tl.load(x + row * 32768 + col)
        tl.store(y + other * 32768 + col, a)
    else:
        a = tl.load(x + other * 32768 + col)
        tl.store(y + row * 32768 + col, a)
        if tile == 0:
            k = tl.arange(0, 1024)
            ids = tl.load(ix + other * WIDTH + k, k < WIDTH, other=-1)
            tl.store(iy + row * WIDTH + k, ids, k < WIDTH)
            length = tl.load(lx + other)
            tl.store(ly + row, length)


def arrange(q, ix, l, p, b=1024, w=4):
    n = len(q)
    y, j, h = torch.empty_like(q), torch.empty_like(ix), torch.empty_like(l)
    _rows[(n, 32768 // b)](q, y, p, ix, j, l, h, ix.shape[-1], b, False, num_warps=w)
    return y, j, h


def restore(o, p, b=1024, w=4):
    y = torch.empty_like(o)
    _rows[(len(o), 32768 // b)](o, y, p, p, p, p, p, 0, b, True, num_warps=w)
    return y


class Pack(Guarded):
    policy = "split"

    def handle(self, *, q, kv, indices, sm_scale, d_v, attn_sink, topk_length):
        n = len(q)
        self.spans = []

        def native(q, ix, l, out=None):
            extra = {"out": out} if out is not None else {}
            return self.native_mla(
                q=q,
                kv=kv,
                indices=ix,
                sm_scale=sm_scale,
                d_v=d_v,
                attn_sink=attn_sink,
                topk_length=l,
                **extra,
            )

        def fallback():
            self.partial += 1
            self.last = "window_native"
            return native(q, indices, topk_length)

        if (
            q.shape != (n, 64, 512)
            or kv.shape != (len(kv), 1, 512)
            or d_v != 512
            or not math.isclose(sm_scale, 512**-0.5, rel_tol=1e-7)
            or indices.shape != (n, 1, 128)
            or topk_length.shape != (n,)
            or indices.dtype != torch.int32
            or topk_length.dtype != torch.int32
            or not len(kv)
            or len(self.status) != (n + 7) // 8
            or any(
                t.device != q.device or not t.is_contiguous() or t.data_ptr() % 16
                for t in (q, kv, indices, attn_sink, topk_length)
            )
        ):
            return fallback()
        _window[(len(self.status),)](
            indices, topk_length, self.status, n, len(kv), num_warps=2
        )
        flags = self.status.cpu().numpy()
        verdict = int(flags.max())
        if verdict > 1:
            self.last = "invalid"
            raise ValueError("invalid window index or length")
        if not verdict:
            self.last = "window128"
            self.runs += 1
            return self.short(q, kv, indices, attn_sink, topk_length)()
        self.spans = segments(flags, n)
        count = sum(b - a for a, b, partial in self.spans if partial)
        if count == n:
            return fallback()
        mode = self.policy
        if mode == "auto":
            if n < 512 or n < 64 * len(self.spans):
                return fallback()
            mode = "split" if len(self.spans) <= n // 128 else "w4"
        self.partial += 1
        self.last = mode

        def short(x, ix, l, dst=None):
            f = self.short(x, kv, ix, attn_sink, l)
            if dst is not None:
                f.out = (dst, *f.out[1:])
            self.runs += 1
            return f()[0]

        def pack(x, ix, l, a, b, y, partial):
            sl = slice(a, b)
            if partial:
                got = native(x[sl], ix[sl], l[sl], y[sl])[0]
                if got.data_ptr() != y[sl].data_ptr():
                    y[sl].copy_(got)
            else:
                short(x[sl], ix[sl], l[sl], y[sl])

        if mode == "split":
            out = torch.empty_like(q)
            for a, b, t in self.spans:
                pack(q, indices, topk_length, a, b, out, t)
            return (out,)
        if n % 8 or count % 8:
            return fallback()
        mask = np.repeat(flags, 8)
        invalid = np.flatnonzero(mask)
        if mode in ("w1", "w2", "w4", "w8"):
            if not hasattr(self, "last_mask") or not np.array_equal(
                flags, self.last_mask
            ):
                self.last_mask = flags.copy()
                order = np.concatenate(
                    (invalid, np.flatnonzero(~mask.astype(bool)))
                ).astype(np.int32)
                self.perm = torch.as_tensor(order, device=q.device)
            b, w = dict(w1=(512, 1), w2=(1024, 2), w4=(1024, 4), w8=(2048, 8))[mode]
            x, ix, l = arrange(q, indices, topk_length, self.perm, b, w)
            tmp = torch.empty_like(x)
            pack(x, ix, l, 0, count, tmp, True)
            pack(x, ix, l, count, n, tmp, False)
            return (restore(tmp, self.perm, b, w),)
        raise ValueError(mode)


@lru_cache(None)
def cold(key, policy="auto", tracker=None):
    assert policy in ("w1", "w2", "w4", "w8", "split", "auto")
    base = chunk(key, tracker)
    call = base.__call__

    class Plan(Pack):
        pass

    Plan.policy = policy

    class Cold(base):
        __call__ = FunctionType(
            call.__code__,
            dict(call.__globals__, CheckedPrefill=Plan),
            call.__name__,
            call.__defaults__,
            call.__closure__,
        )

    return Cold
