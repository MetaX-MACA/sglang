"""Graph-local DS41F integration of the C600U ISA generators.
The guard and all fallback work are recorded in the graph. Host lengths are
not frozen at capture. Only the contiguous proven prefix can reach the ISA.
"""

from sglang.srt.flashmla_diag import ROUTES as _MLA_ROUTES
import os
import torch
import triton
import triton.language as tl
from ds41_c600u_isa import decode, stack, xkernel, leanwin
from ds41_c600u_isa.candidate import Tuned
from ds41_c600u_isa.stream_plan import _unpack
from ds41_c600u_isa.active_rows import set_count
from . import route
import math

_stats = None
_visits = 0
_seen = set() if _MLA_ROUTES else None
AUDIT = _MLA_ROUTES


@triton.jit
def _certify(
    W,
    L,
    E,
    J,
    COUNT,
    ROWS: tl.constexpr,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    PAD: tl.constexpr,
    HAS: tl.constexpr,
    SWCAP: tl.constexpr,
    EXCAP: tl.constexpr,
):
    row = tl.program_id(0)
    v = tl.arange(0, 256)
    w = tl.load(W + row * WIDTH + v, mask=v < K, other=0)
    bad = tl.load(L + row) != K
    bad = bad | (tl.max(((w < 0) | (w >= SWCAP)).to(tl.int32), axis=0) != 0)
    if ROWS == 4:
        # The gather kernel reuses the 127 overlapping reverse-causal slots.
        if row % 4 != 0:
            prev = tl.load(
                W + (row - 1) * WIDTH + v - 1, mask=(v > 0) & (v < K), other=0
            )
            bad = bad | (
                tl.max(((v > 0) & (v < K) & (prev != w)).to(tl.int32), axis=0) != 0
            )
    if ROWS == 3:
        base = tl.load(W + (row // 3) * 3 * WIDTH + v, mask=v < K, other=0)
        bad = bad | (tl.max((w != base).to(tl.int32), axis=0) != 0)
    if HAS:
        u = tl.arange(0, 512)
        e = tl.load(E + row * 512 + u)
        ne = tl.load(J + row)
        if not PAD:
            bad = bad | (ne != 512)
        bad = (
            bad
            | (ne < 0)
            | (ne > 512)
            | (tl.max(((u < ne) & ((e < 0) | (e >= EXCAP))).to(tl.int32), axis=0) != 0)
        )
    if bad:
        tl.atomic_min(COUNT, row // ROWS, sem="relaxed")


@triton.jit
def _finish(
    Q,
    A,
    U,
    AR,
    W,
    L,
    B,
    V,
    BR,
    E,
    J,
    SINK,
    O,
    Z,
    COUNT,
    STATS,
    REAL,
    SEQ,
    MAXIMUM,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    HAS: tl.constexpr,
    PS: tl.constexpr,
    SWCAP: tl.constexpr,
    EXCAP: tl.constexpr,
    GS: tl.constexpr,
    GE: tl.constexpr,
    PAD: tl.constexpr,
    HEADS: tl.constexpr,
    AUD: tl.constexpr,
    IDX: tl.constexpr,
):
    # Intact full rows were computed by Tuned, including its numerical guards.
    row = tl.program_id(0)
    group = tl.program_id(1)
    prefix = tl.load(COUNT)
    if AUD:
        if (row == 0) & (group == 0):
            tl.atomic_add(STATS + IDX * 3, 1, sem="relaxed")
            tl.atomic_add(STATS + IDX * 3 + 1, prefix, sem="relaxed")
            tl.atomic_add(
                STATS + IDX * 3 + 2, tl.num_programs(0) // ROWS, sem="relaxed"
            )
    h = group * HEADS + tl.arange(0, HEADS)
    d = tl.arange(0, 512)
    x = row * 32768 + h[:, None] * 512 + d[None, :]
    if row < ROWS * prefix:
        if not PAD or not HAS:
            return
        if PAD and HAS:
            peak0 = tl.load(MAXIMUM + row * 64 + h)
            lse0 = tl.load(Z + row * 64 + h)
            extra = tl.load(J + row)
            # Each synthetic zero key adds exp(0) to the denominator. Its
            # numerator is zero. Native LSE excludes the attention sink.
            removed = (512 - extra).to(tl.float32) * tl.exp(-lse0)
            rem = 1.0 - removed
            ok = (
                (tl.abs(peak0) <= 64.0)
                & (tl.abs(lse0) < 1.0e3)
                & (rem > 0.125)
                & (rem <= 1.0)
            )
            if tl.min(ok.to(tl.int32), axis=0) != 0:
                if extra != 512:
                    inv = 1.0 / (
                        1.0 - removed / (1.0 + tl.exp(tl.load(SINK + h) - lse0))
                    )
                    y = tl.load(O + x).to(tl.float32)
                    tl.store(O + x, y * inv[:, None])
                    tl.store(Z + row * 64 + h, lse0 + tl.log(rem))
                return
    raw = tl.load(REAL)
    if (
        (raw >= 0)
        & (raw <= tl.num_programs(0))
        & ((raw % ROWS) == 0)
        & (row >= raw)
        & (tl.load(SEQ + row // ROWS) == 1)
    ):
        tl.store(O + x, tl.full((HEADS, 512), 0.0, tl.float32))
        tl.store(Z + row * 64 + h, tl.full((HEADS,), -float("inf"), tl.float32))
        return
    q = tl.load(Q + x).to(tl.bfloat16)
    peak = tl.full((HEADS,), -float("inf"), tl.float32)
    den = tl.full((HEADS,), 0.0, tl.float32)
    acc = tl.full((HEADS, 512), 0.0, tl.float32)
    for section in tl.static_range(0, 2 if HAS else 1):
        if section == 0:
            n = tl.minimum(tl.maximum(tl.load(L + row), 0), WIDTH)
        else:
            n = tl.minimum(tl.maximum(tl.load(J + row), 0), 512)
        for offset in range(0, n, 32):
            ix = offset + tl.arange(0, 32)
            if section == 0:
                j = tl.load(W + row * WIDTH + ix, mask=ix < n, other=-1)
                valid = (j >= 0) & (j < SWCAP)
                safe = tl.where(valid, j, 0)
                r = _unpack(A, U, AR, safe[:, None], d[None, :], 256, GS)
            else:
                j = tl.load(E + row * 512 + ix, mask=ix < n, other=-1)
                valid = (j >= 0) & (j < EXCAP)
                safe = tl.where(valid, j, 0)
                r = _unpack(B, V, BR, safe[:, None], d[None, :], PS, GE)
            k = tl.where(valid[:, None], r, 0.0).to(tl.bfloat16)
            score = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * 0.04419417382415922
            score = tl.where(valid[None, :], score, -float("inf"))
            mx = tl.maximum(peak, tl.max(score, axis=1))
            hi = tl.where(mx == -float("inf"), 0.0, mx)
            old = tl.exp(peak - hi)
            p = tl.exp(score - hi[:, None])
            den = den * old + tl.sum(p, axis=1)
            acc = tl.dot(p.to(tl.bfloat16), k, acc * old[:, None], out_dtype=tl.float32)
            peak = mx
    sink = tl.load(SINK + h)
    norm = tl.where(den > 0, den + tl.exp(sink - peak), 1.0)
    tl.store(O + x, acc / norm[:, None])
    tl.store(Z + row * 64 + h, tl.where(den > 0, tl.log(den) + peak, -float("inf")))


def watch():
    global _visits
    if not AUDIT or _stats is None:
        return
    _visits += 1
    # Sample the initial requests and the final unscored drain.
    final = _visits % 8 == 0 and os.path.isfile(
        os.path.join(route.audit_dir(), "MOE_CHECK")
    )
    if _visits in (1, 8, 48, 96) or final:
        import json

        vals = _stats.cpu().tolist()
        line = "AB_D_REPLAY %d %s" % (_visits, json.dumps(vals))
        os.write(1, (line + "\n").encode("ascii"))
        device = torch.cuda.current_device()
        name = "routes_%02d.jsonl" % device
        with open(os.path.join(route.audit_dir(), name), "a") as f:
            f.write(
                json.dumps(dict(step=_visits, device=device, drain=final, values=vals))
                + "\n"
            )


@triton.jit
def _extra(
    F8,
    RAW,
    ROPE,
    E,
    J,
    OUT,
    COUNT,
    PS: tl.constexpr,
    STRIDE: tl.constexpr,
    CAP: tl.constexpr,
):
    r = tl.program_id(0)
    if r >= 4 * tl.load(COUNT):
        return
    v = tl.program_id(1) * 4 + tl.arange(0, 4)
    ind = r * 512 + v
    n = tl.load(J + r)
    ok = v < n
    idx = tl.load(E + ind, mask=ok, other=-1)
    ok = ok & (idx >= 0) & (idx < CAP)
    j = tl.where(ok, idx, 0)
    page = (j // PS).to(tl.int64) * STRIDE
    src = page + (j % PS) * 576
    scale = page + PS * 576 + (j % PS) * 8
    src = tl.multiple_of(src, 16)
    d = tl.arange(0, 512)
    e = tl.load(
        RAW + scale[:, None] + tl.arange(0, 8)[None, :], mask=ok[:, None], other=0
    ).to(tl.int32)
    m = tl.where(e == 0, 0x00400000, e << 23).to(tl.float32, bitcast=True)
    fp = tl.load(
        F8 + src[:, None] + d[None, :], mask=ok[:, None] & (d[None, :] < 448), other=0.0
    )
    x = tl.reshape(tl.reshape(fp.to(tl.float32), (4, 8, 64)) * m[:, :, None], (4, 512))
    u = tl.arange(0, 64)
    y = tl.load(
        ROPE + (src // 2)[:, None] + 224 + u[None, :], mask=ok[:, None], other=0.0
    )
    tl.store(
        OUT + ind[:, None] * 512 + d[None, :], x.to(tl.bfloat16), mask=d[None, :] < 448
    )
    tl.store(OUT + ind[:, None] * 512 + 448 + u[None, :], y)


class ZeroExtra(Tuned):
    def allocate(self):
        assert self.nc == self.n and self.t == 4 and self.live is not None
        self.ws = self.b * 132
        self.work = torch.empty(
            (self.ws + self.n * 512, 1, 512), device=self.device, dtype=torch.bfloat16
        )

    def __call__(self, i, **a):
        self.lengths = a.get("extra_topk_length")
        self.maximum = None
        return super().__call__(i, **a)

    def sparse(self, q, sink, sw, w, ex, e, pe, refresh):
        n = len(q)
        assert n == self.nc and self.live is not None
        o = torch.empty_like(q)
        m = torch.empty(n, 64, device=q.device, dtype=torch.float32)
        z = torch.empty_like(m)
        self.maximum = m
        if refresh:
            b = decode._pages(ex, pe)
            _extra[(n, 128)](
                b.view(torch.float8_e4m3fn),
                b,
                b.view(torch.bfloat16),
                e,
                self.lengths,
                self.work[self.ws :],
                self.live,
                pe,
                b.stride(0),
                len(b) * pe,
                num_warps=1,
            )
        raw = decode._pages(sw, 256)
        leanwin.pack(raw, w, self.work[: self.ws], 4, self.live)
        p = xkernel.empty()
        p.n = n
        p.q = q.data_ptr()
        p.ix = w.data_ptr()
        p.kv = self.work.data_ptr()
        p.sink = sink.data_ptr()
        p.scale = 512**-0.5
        p.scale2 = p.scale * math.log2(math.e)
        p.out = o.data_ptr()
        p.mx = m.data_ptr()
        p.lse = z.data_ptr()
        set_count(p, self.live)
        xkernel.Call(
            self.selected(0, 4, True),
            min(28, n),
            p,
            [q, sink, sw, w, ex, e, self.work, self.live, o, m, z],
            threads=512,
        )()
        return o[:, None], z[:, :, None]


class Bound:
    def __init__(self, b, dev, partial):
        # One fresh scalar for a forward or graph capture. The generator supports up to 128 requests per rank.
        self.b = b
        self.live = torch.full((1,), b, device=dev, dtype=torch.int32)
        self.partial = partial
        op = ZeroExtra if partial else Tuned
        self.op = op(
            b,
            dev,
            t=4,
            maximum=128,
            checked=True,
            half=False,
            live=self.live,
            tiles=(b + 6) // 7,
        )
        assert self.op.nc == b * 4

    def step(self, i, a):
        global _stats
        t = 3 if i < 0 else 4
        r = stack.ratio(i)
        q = a["q"]
        w = a["indices"]
        l = a["topk_length"]
        e = a["extra_indices_in_kvcache"] if r else w
        j = a["extra_topk_length"] if r else l
        raw = decode._pages(a["k_cache"], 256)
        pe = 256 // r if r else 256
        other = decode._pages(a["extra_k_cache"], pe) if r else raw
        swcap = len(raw) * 256
        excap = len(other) * pe
        width = w.size(-1)
        _certify[(len(q),)](
            w,
            l,
            e,
            j,
            self.live,
            t,
            131 if t == 3 else 128,
            width,
            self.partial,
            bool(r),
            swcap,
            excap,
            num_warps=1,
        )
        y, z = self.op(i, **a)
        assert (
            y.is_contiguous()
            and z.is_contiguous()
            and y.numel() == len(q) * 32768
            and z.numel() == len(q) * 64
        )
        if AUDIT and _stats is None and not torch.cuda.is_current_stream_capturing():
            _stats = torch.zeros((4, 3), device=q.device, dtype=torch.int32)
        label = 0 if i < 0 else 1 if r == 0 else r + 1
        audit = AUDIT and _stats is not None
        _finish[(len(q), 4)](
            q,
            raw.view(torch.float8_e4m3fn),
            raw,
            raw.view(torch.bfloat16),
            w,
            l,
            other.view(torch.float8_e4m3fn),
            other,
            other.view(torch.bfloat16),
            e,
            j,
            a["attn_sink"],
            y,
            z,
            self.live,
            _stats if audit else l,
            self.real,
            self.seq,
            self.op.maximum if self.partial and r else z,
            t,
            width,
            bool(r),
            pe,
            swcap,
            excap,
            raw.stride(0),
            other.stride(0),
            self.partial,
            16,
            audit,
            label,
            num_warps=4,
            num_stages=1,
        )
        return y, z


def bind(backend, layer_id, batch, r, stock):
    draft = bool(getattr(backend, "is_dspark_draft", False))
    i = (-1 - int(layer_id) % 3) if draft else int(layer_id)
    # The original path stays in charge of other models, ordinary decode, incompatible layouts and non-static DSPARK.
    if (
        not batch.forward_mode.is_target_verify()
        or not 1 <= batch.batch_size <= route.MAX_VERIFY_BS
        or not (draft or 0 <= i < 40)
        or r != stack.ratio(i)
    ):
        backend._c600u_verify = None
        return stock

    def apply(**a):
        t = 3 if draft else 4
        q = a["q"]
        b = batch.batch_size
        valid = (
            len(q) == b * t
            and stack.supported(a, t, r)
            and a["k_cache"].stride(0) == 256 * 585
            and not (a["k_cache"].data_ptr() | a["indices"].data_ptr()) % 16
            and (
                not r
                or (
                    a["extra_k_cache"].stride(0) == (256 // r) * 585
                    and not a["extra_k_cache"].data_ptr() % 16
                )
            )
        )
        if AUDIT:
            k = (
                i in (0, 2, 8, 20, 39),
                i < 0,
                r,
                b,
                valid,
                torch.cuda.is_current_stream_capturing(),
            )
            if k not in _seen:
                _seen.add(k)
                print(
                    "AB_D_BIND",
                    i,
                    b,
                    tuple(q.shape),
                    str(q.dtype),
                    tuple(a["k_cache"].stride()),
                    tuple(a["indices"].shape),
                    "selected",
                    valid,
                    "captured",
                    k[-1],
                    flush=True,
                )
        if not valid:
            backend._c600u_verify = None
            return stock(**a)
        old = getattr(backend, "_c600u_verify", None)
        if not old or i <= 0 or old[0] != i or old[1] is not batch:
            op = Bound(b, q.device, not draft and route.partial_capture.get())
        else:
            op = old[2]
        try:
            from sglang.srt.runtime_context import get_parallel

            raw = getattr(batch, "num_token_non_padded", None)
            seq = getattr(batch, "seq_lens", None)
            usable = bool(
                raw is not None
                and raw.device == q.device
                and raw.numel() == 1
                and raw.dtype == torch.int32
                and seq is not None
                and seq.device == q.device
                and seq.dtype in (torch.int32, torch.int64)
                and seq.numel() == b
                and seq.is_contiguous()
                and (
                    not getattr(batch, "attn_tp_sequence_sharded", False)
                    or get_parallel().attn_tp_size == 1
                )
            )
            # No usable counts means no skipping, even for a 1-token request.
            op.real = (
                raw
                if usable
                else torch.full((1,), len(q), device=q.device, dtype=torch.int32)
            )
            op.seq = seq if usable else a["topk_length"]
            result = op.step(i, a)
            backend._c600u_verify = (i + 1, batch, op) if 0 <= i < 39 else None
            return result
        except BaseException:
            backend._c600u_verify = None
            raise

    return apply
