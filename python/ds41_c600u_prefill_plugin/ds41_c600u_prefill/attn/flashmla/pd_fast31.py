"""Opt-in eager P adapter. Reuse checked generation, immutable chunk and rollback.

No model import or monkey patch. Load through pd_opt_entry31 only for full
eager Prefill. Incremental/partial/unsupported layouts stay on existing paths.
"""

import math
from functools import lru_cache
from types import FunctionType
from .pd_lane31 import triton, tl, make_class, validate, torch
from .pd_plan31 import CheckedPrefill
from .pd_swa31 import load as original_load, Window
from .pd_short31 import assembly
from .pd_select31 import selected, bound

SW = (
    "7334516786cafd21b9845018927722ef8d2aa992e5f647e497af556022d71a3c",
    "553d3520666ea0f125a3e79ce3b327d0ad7af7045d4690fbbfd30848805b7754",
)


@lru_cache(None)
def load(device, key):
    if key == 0:
        return validate(assembly(dict(grid=28, stores=16)), *SW, device)
    return original_load(device, key)


@triton.jit
def _window(index, lens, flags, n, nk):
    tile = tl.program_id(0)
    row = tile * 8 + tl.arange(0, 8)
    col = tl.arange(0, 128)
    counts = tl.load(lens + row, row < n, other=128)
    v = tl.load(index + row[:, None] * 128 + col[None, :], row[:, None] < n, other=0)
    bad = (v < -1) | (v >= nk)
    partial = (counts != 128) | (tl.min(v, axis=1) < 0)
    invalid = (counts < 0) | (counts > 128) | (tl.max(bad.to(tl.int32), axis=1) != 0)
    tl.store(
        flags + tile, tl.max(tl.where(invalid, 2, tl.where(partial, 1, 0)), axis=0)
    )


class Short(Window):
    def __init__(self, *args):
        super().__init__(*args, loader=load)
        self.grids = min(len(args[0]), 28), self.grids[1]


class Guarded(CheckedPrefill):
    short = Short

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        if self.mode == "window":
            self.native_mla = self.mla
            self.mla = self.handle
            self.status = torch.empty(
                triton.cdiv(len(self.args[0]), 8),
                device=self.v.device,
                dtype=torch.int32,
            )
            self.runs = 0
            self.partial = 0

    def handle(self, *, q, kv, indices, sm_scale, d_v, attn_sink, topk_length):
        n = len(q)

        def fallback():
            self.partial += 1
            self.last = "window_native"
            return self.native_mla(
                q=q,
                kv=kv,
                indices=indices,
                sm_scale=sm_scale,
                d_v=d_v,
                attn_sink=attn_sink,
                topk_length=topk_length,
            )

        if (
            q.shape != (n, 64, 512)
            or kv.shape != (len(kv), 1, 512)
            or d_v != 512
            or not math.isclose(sm_scale, 512**-0.5, rel_tol=1e-7)
            or indices.shape != (n, 1, 128)
            or topk_length.shape != (n,)
            or indices.dtype != torch.int32
            or topk_length.dtype != torch.int32
            or any(
                t.device != q.device or not t.is_contiguous() or t.data_ptr() % 16
                for t in (q, kv, indices, attn_sink, topk_length)
            )
        ):
            return fallback()
        _window[(len(self.status),)](
            indices, topk_length, self.status, n, len(kv), num_warps=2
        )
        verdict = int(self.status.cpu().numpy().max())
        if verdict > 1:
            self.last = "invalid"
            raise ValueError("invalid window index or length")
        if verdict:
            return fallback()
        self.last = "window128"
        self.runs += 1
        return self.short(q, kv, indices, attn_sink, topk_length)()


def chunk(key, tracker=None, *, sw=True, reorder=True, cls=None, short=Short):
    """A private class keeps instrumentation and alternative symbols local."""
    base = make_class(cls or bound(key), reorder, tracker)
    if not sw:
        return base

    class Plan(Guarded):
        pass

    Plan.short = short
    fn = base.__call__
    local = dict(fn.__globals__, CheckedPrefill=Plan)

    class Fast(base):
        __call__ = FunctionType(
            fn.__code__, local, fn.__name__, fn.__defaults__, fn.__closure__
        )

    return Fast


@lru_cache(None)
def fixed(device):
    return chunk(selected(device)["winner"])


def initialize():
    """Warm up outside latency-sensitive Prefill, optionally inspect the decision."""
    device = torch.cuda.current_device()
    cls = fixed(device)
    for key in (0, 1, 16):
        load(device, key)
    return selected(device).copy()
