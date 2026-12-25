"""Local P adapter. Group first-request packets without redistributing full rows.

The window guard tests every index in the current stream. For long layers the
inherited map check tests all positions required by the scheduled suffix.
Scratch for max is zeroed to bypass replay for the untouched 16-row groups.
"""

from types import FunctionType
from functools import lru_cache
from pathlib import Path
import json
from .pd_fast31 import Guarded, Short, chunk, torch, _window
from .pd_lane31 import validate, HalfGrid
from .pd_skip31 import STEPS, assembly as short_src
from .pd_skip640_31 import assembly as long_src
from .pd_coldpack31 import _rows, segments

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" if (HERE / "data/pd_skiptest2_12.json").exists() else HERE


@lru_cache(None)
def checked(device, b, p):
    short = p == 16
    if short:
        path = "pd_skiptest2_12.json"
        text = short_src(b)
        key = str(b)
        count = 30
    else:
        path = "pd_check640a_14.json"
        text = long_src(b, p)
        key = f"{b}-{p}"
        count = 32
    doc = json.loads((DATA / path).read_text())
    if len(doc["results"]) != count:
        raise RuntimeError("incomplete skip checks")
    expected = doc["digest"][key]
    return validate(text, expected["sha"], expected["elf"], device)


def scatter(temp, out, perm, b=512, w=1):
    _rows[(len(temp), 32768 // b)](
        temp, out, perm, perm, perm, perm, perm, 0, b, True, num_warps=w
    )


def partial(self, fn, q, v, ix, s, l, b, p):
    # O is the only value consumed by the P backend. Max and LSE are scratch.
    n = len(q)
    if not (
        b in STEPS and b - p >= 28 and n % b == 0 and n <= 2048 and p in (16, 64, 128)
    ):
        raise ValueError("unsupported work distribution")
    if p == 16:
        f = Short(q, v, ix, s, l)
    else:
        f = HalfGrid(q, v, ix, s, l, "direct3")
    f.launches = checked(f.device, b, p), f.launches[1]
    f.out[1].zero_()
    out = f()[0]
    # Remaining groups have no overlap with the long grid or its guard.
    if self.strategy == "many":
        for a in range(0, n, b):
            ss = slice(a, a + p)
            temp = fn(q[ss], ix[ss], l[ss], out[ss])[0]
            if temp.data_ptr() != out[ss].data_ptr():
                out[ss].copy_(temp)
    else:
        if getattr(self, "position_key", None) != (n, b, p):
            self.perm = torch.tensor(
                [a + j for a in range(0, n, b) for j in range(p)],
                device=q.device,
                dtype=torch.int32,
            )
            self.position_key = (n, b, p)
        x, j, h = compressed(q, ix, l, self.perm)
        temp = fn(x, j, h, None)[0]
        scatter(temp, out, self.perm)
    return (out,)


def compressed(x, ix, l, perm):
    m = len(perm)
    y, j, h = [torch.empty_like(t[:m]) for t in (x, ix, l)]
    _rows[(m, 64)](x, y, perm, ix, j, l, h, ix.shape[-1], 512, False, num_warps=1)
    return y, j, h


class Packets(Guarded):
    strategy = "join"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.chosen = None
        if self.mode != "segments" or self.ratio not in (1, 2):
            return
        c = self.cache
        n = len(self.args[0])
        bs = c.num_reqs
        if not (2 <= bs <= 32 and n % bs == 0 and n <= 2048):
            return
        b = n // bs
        p = self.ratio * 64
        if b not in STEPS or b < 2 * p or self.inv is not None:
            return
        if any(t != b * 8 for t in c.seq_lens_cpu):
            return
        if c.query_start_loc.cpu().tolist() != list(range(0, n + 1, b)):
            return
        # The scheduled 640-key rows are tested by _map_check on EVERY
        # layer. A newly introduced mask in that range forces a fallback.
        self.need.view(bs, b).zero_()[:, p:].fill_(1)
        self.ranges = [(0, n, False)]
        self.native_mla, self.mla = self.mla, self.compressed_call
        self.chosen = (b, p)

    def compressed_call(self, *, q, kv, indices, sm_scale, d_v, attn_sink, topk_length):
        b, p = self.chosen

        def native(x, j, h, y=None):
            extra = {} if y is None else dict(out=y)
            return self.native_mla(
                q=x,
                kv=kv,
                indices=j,
                sm_scale=sm_scale,
                d_v=d_v,
                attn_sink=attn_sink,
                topk_length=h,
                **extra,
            )

        self.last = "regular_" + self.strategy
        return partial(self, native, q, kv, indices, attn_sink, topk_length, b, p)

    def handle(self, *, q, kv, indices, sm_scale, d_v, attn_sink, topk_length):
        n = len(q)

        # Structural preconditions were checked when binding the plan.
        def native(x, j, h, y=None):
            extra = {} if y is None else dict(out=y)
            return self.native_mla(
                q=x,
                kv=kv,
                indices=j,
                sm_scale=sm_scale,
                d_v=d_v,
                attn_sink=attn_sink,
                topk_length=h,
                **extra,
            )

        def stock():
            self.last = "window_native"
            return native(q, indices, topk_length)

        if (
            not 1 <= n <= 2048
            or not len(kv)
            or indices.shape != (n, 1, 128)
            or topk_length.shape != (n,)
            or indices.dtype != torch.int32
            or topk_length.dtype != torch.int32
            or any(
                t.device != q.device or not t.is_contiguous() or t.data_ptr() % 16
                for t in (q, kv, indices, attn_sink, topk_length)
            )
        ):
            return stock()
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
        self.partial += 1
        spans = segments(flags, n)
        if n < 512 or len(spans) == 1:
            return stock()
        bs = self.cache.num_reqs
        b = n // bs
        if (
            bs >= 2
            and n % bs == 0
            and b in STEPS
            and len(spans) == 2 * bs
            and all(spans[2 * i] == (i * b, i * b + 16, True) for i in range(bs))
        ):
            self.last = "regular_" + self.strategy
            self.runs += 1
            return partial(self, native, q, kv, indices, attn_sink, topk_length, b, 16)
        if len(spans) > n // 128:
            return stock()
        self.last = "separate"
        out = torch.empty_like(q)
        for a, e, bad in spans:
            t = slice(a, e)
            if bad:
                temp = native(q[t], indices[t], topk_length[t], out[t])[0]
                if temp.data_ptr() != out[t].data_ptr():
                    out[t].copy_(temp)
            else:
                f = self.short(q[t], kv, indices[t], attn_sink, topk_length[t])
                f.out = out[t], *f.out[1:]
                f()
                self.runs += 1
        return (out,)


@lru_cache(None)
def packet_class(strategy, key="natural"):
    assert strategy in ("many", "join")
    base = chunk(key)
    f = base.__call__

    class Plan(Packets):
        pass

    Plan.strategy = strategy

    class Runner(base):
        __call__ = FunctionType(
            f.__code__,
            dict(f.__globals__, CheckedPrefill=Plan),
            f.__name__,
            f.__defaults__,
            f.__closure__,
        )

    return Runner
