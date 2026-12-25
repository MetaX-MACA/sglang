"""Reuse only prechecked compressed indices from the immediately preceding group.
Keep all source, pointer, shape, stream and per-call numerical guards in force.
"""

from functools import lru_cache
from .pd_accel31 import configured as prior, clone, fast, aligned, _factory
from .pd_firstreuse31 import execute
from .pd_panelmap31 import Panel
from .pd_counts31 import _finite
from .pd_adaptive31 import panels


def kept(f, args, sw, index, length):
    if (
        getattr(f, "geom", None) is None
        or f.ratio != 2
        or not f.ragged
        or f.rejected
        or f.mode != "segments"
        or not f.last.startswith("rows_")
    ):
        return execute(f, args, sw, index, length)
    q, k, r, fb, p, m, s = args
    n = len(q)
    aligned(sw, f.wi, 256, f.v[f.active :], standard=True)
    # The group fast path has already checked the immutable private copies in
    # clean and clipped. Window contents and query/sink may change on each call.
    op = Panel((q[:, 0], f.v, f.clean, s, f.clipped[:n]), f.schedule, f.code)
    y, mx, l = op()
    _finite[((n + 15) // 16,)](mx, l, f.flags2, n, num_warps=4)
    status = int(f.flags2[n:].cpu().numpy().max())
    if status:
        f.rejected += 1
        f.last = "row_native"
        return f.original_mla(
            q=q[:, 0],
            kv=f.v,
            indices=index[:, None],
            sm_scale=f.b.softmax_scale,
            d_v=512,
            attn_sink=s,
            topk_length=length,
        )[0]
    f.ragged += 1
    f.kept = getattr(f, "kept", 0) + 1
    return y


def smaller(n, bs, r, shortest, longest):
    if not r or n > 1024:
        return panels(n, bs, r, shortest, longest)
    if n < 768 or shortest > 8 * n + 127 or longest > 8 * n:
        return False
    if 2 * longest > 8 * n and bs > 2:
        return bs >= (14 if r == 2 else 16)
    # For short, near-equal sequences the fixed per-CTA work of even the
    # eight-stage mask is poorly amortized relative to the native short path.
    if longest * bs <= 12 * n:
        return 5 <= bs <= 11
    return 5 <= bs <= 23 and longest >= 2048


def choose(policy=smaller, execute_reader=kept):
    reuse = clone(_factory, execute=execute_reader)
    schedule = clone(fast, _factory=reuse)
    return lru_cache(None)(clone(prior.__wrapped__, strategy=schedule, policy=policy))


configured = choose()
keep_all = choose(panels)
