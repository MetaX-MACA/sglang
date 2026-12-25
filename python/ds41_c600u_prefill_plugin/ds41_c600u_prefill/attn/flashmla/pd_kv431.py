"""Whole and shared-history V4 gathers with independent RoPE loads.
Consume valid slots as 448 FP8 values, seven scale bytes and 64 BF16
coordinates. Both FP8 and RoPE stores mask rows and write disjoint columns.
This only reorders independent memory operations, never attention terms.
"""

from .pd_kbank31 import (
    Bank,
    Planned,
    linked,
    clone,
    Quick,
    direct,
    window,
    compact,
    _dispatcher,
    guard,
    host,
)
from .pd_shortbind31 import Binding
from .pd_shortplan31 import Quick as Original
from .pd_ktail31 import output_buffer
from .pd_kzero31 import extended, setup
from .pd_leadchecked31 import ahead
from .pd_iris31 import arrange
from .pd_phys31 import collected
from .pd_share31 import pages
from .pd_wave31 import use_vector
from .pd_gatherv31 import validate_pool, torch, triton, tl, _scale


@triton.jit
def _tile(
    block,
    f8,
    sc,
    bf,
    ids,
    out,
    n,
    slots,
    PS: tl.constexpr,
    STRIDE: tl.constexpr,
    B: tl.constexpr,
    FRONT: tl.constexpr,
):
    i = block * B + tl.arange(0, B)
    tok = tl.load(ids + i, mask=i < n, other=-1)
    ok = (tok >= 0) & (tok < slots)
    j = tl.where(ok, tok, 0)
    p = (j // PS).to(tl.int64) * STRIDE
    k = j % PS
    src = tl.multiple_of(p + k * 576, 16)
    eb = tl.multiple_of(p + PS * 576 + k * 8, 8)
    start = i.to(tl.int64) * 512

    hi = tl.arange(0, 64)
    rope = tl.load(bf + (src // 2)[:, None] + 224 + hi[None, :])
    group = tl.arange(0, 8)
    e = tl.load(sc + eb[:, None] + group[None, :])
    c = tl.arange(0, 512)
    x = tl.load(f8 + src[:, None] + c[None, :])
    a = tl.reshape(
        tl.reshape(x.to(tl.float32), (B, 8, 64)) * _scale(e, 0)[:, :, None], (B, 512)
    )
    v = tl.where(ok[:, None], a, 0.0).to(tl.bfloat16)
    r = tl.where(ok[:, None], rope, 0.0).to(tl.bfloat16)
    if FRONT:
        tl.store(out + start[:, None] + 448 + hi[None, :], r, i[:, None] < n)
    tl.store(
        out + start[:, None] + c[None, :], v, (i[:, None] < n) & (c[None, :] < 448)
    )
    if not FRONT:
        tl.store(out + start[:, None] + 448 + hi[None, :], r, i[:, None] < n)


@triton.jit
def _single(
    f8,
    sc,
    bf,
    ids,
    out,
    n,
    slots,
    PS: tl.constexpr,
    STRIDE: tl.constexpr,
    B: tl.constexpr,
    EXP: tl.constexpr,
    K: tl.constexpr,
):
    tl.static_assert(EXP == 0)
    tl.static_assert(K == 1)
    _tile(tl.program_id(0), f8, sc, bf, ids, out, n, slots, PS, STRIDE, B, True)


@triton.jit
def _both(
    ef,
    es,
    eb,
    eids,
    sf,
    ss,
    sb,
    sids,
    out,
    nc,
    nw,
    ecap,
    scap,
    PS: tl.constexpr,
    E: tl.constexpr,
    S: tl.constexpr,
    B: tl.constexpr,
    FRONT: tl.constexpr,
):
    g = tl.program_id(0)
    k = (nc + B - 1) // B
    if g < k:
        _tile(g, ef, es, eb, eids, out, nc, ecap, PS, E, B, FRONT)
    else:
        _tile(g - k, sf, ss, sb, sids, out + 512 * nc, nw, scap, 256, S, B, FRONT)


def paired(sw, ex, ps, wi, ids, v, front=True):
    nc, nw = len(ids), len(wi)
    if (
        not nc
        or (sw.stride(0) | sw.data_ptr() | ex.stride(0) | ex.data_ptr() | v.data_ptr())
        % 16
    ):
        if nc:
            use_vector(ex, ids, ps, v[:nc])
        use_vector(sw, wi, 256, v[nc:])
        return
    validate_pool(sw, wi, 256, v[nc:])
    validate_pool(ex, ids, ps, v[:nc])
    _both[((nc + 7) // 8 + (nw + 7) // 8,)](
        ex.view(torch.float8_e4m3fn),
        ex,
        ex.view(torch.bfloat16),
        ids,
        sw.view(torch.float8_e4m3fn),
        sw,
        sw.view(torch.bfloat16),
        wi,
        v,
        nc,
        nw,
        len(ex) * ps,
        len(sw) * 256,
        ps,
        ex.stride(0),
        sw.stride(0),
        8,
        front,
        num_warps=1,
    )


def alternative(sw, ex, ps, wi, ids, v):
    return paired(sw, ex, ps, wi, ids, v, False)


v4 = Binding(_single, 5)


class Wider(Original):
    issue = clone(Original.issue, _v4=v4)


class Tail(Wider):
    def issue(self, sw, q, s, prebind):
        self.first = output_buffer(q, self.n, self.physical)
        return super().issue(sw, q, s, prebind)


FusedTail = extended(Tail)


def wider(b, q, s, v, plan, nc, stream, mask):
    n = q.shape[0]
    if n <= 256:
        return Quick(b, q, s, v, plan, nc, stream, mask)
    physical = getattr(b, "physical", n)
    op = (FusedTail if n < physical <= n + 8 else Wider)(
        b, q, s, v, plan, nc, stream, mask
    )
    op.physical = physical
    if op.masked and n < physical <= n + 8:
        op.ext += 32 * (physical - n)
    return op


def make(pair, read):
    lookup = clone(
        arrange, pages=clone(pages, pair=pair), collected=clone(collected, pair=pair)
    )
    return clone(
        _dispatcher,
        Local=Bank,
        RowsPlan=Planned,
        Quick=read,
        direct=direct,
        compact=clone(compact, WindowLaunch=window),
        linked=linked,
        ahead=clone(ahead, arrange=lookup, pair=pair),
    )()


source = make(paired, Quick)
fast = make(paired, wider)
reverse = make(alternative, wider)
