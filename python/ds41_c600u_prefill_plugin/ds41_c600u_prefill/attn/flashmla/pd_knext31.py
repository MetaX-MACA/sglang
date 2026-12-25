"""C600-U V4.1 1214 SGLang 0.5.21 Prefill P12. Only eager CP8 EXTEND.
Activation is opt-in. No provider, CPU extension or GPU state is created
until preload or a matching call in a worker on the selected device.
"""

from functools import lru_cache
from .pd_kwarm31 import host, guard, decode
from .pd_kjoint31 import dec, scan
from .pd_kv431 import v4
from .pd_kserve31 import device_plan
from .pd_kroute31 import image as short_image
from .pd_kbands31 import kernel as band
from .pd_ksfast31 import load as general_window
from .pd_fan31 import load as rows
from .pd_vversion31 import prove
import torch

from .pd_klink31 import positions, gather
from .pd_kshape31 import load as masked_image
from . import pd_kstage31 as sw
from . import pd_ksource31 as src
from . import pd_kjoint31 as j
from . import pd_kwarm31 as w
from .pd_klink31 import bound, decoded
from .pd_ktail31 import _dispatcher
from .pd_kfull31 import replace
from .pd_lane31 import validate
from .pd_kmerge31 import assembly as full
from .pd_kswing31 import assembly as window
from .pd_kstop31 import assembly as tiny
from .pd_kshape31 import reader as masked, data, COST, OWNER, IMAGES as TABLE
from . import pd_kpadding31 as kp
import numpy as np

clone = w.clone

SOURCE = src.SOURCE.replace(
    "n<1||n>256||nc<0||nc>1048576", "n<1||n>(pitch==128?2048:256)||nc<0||nc>1048576"
)
assert SOURCE != src.SOURCE
SOURCE = kp.inject(SOURCE)
backend = lru_cache(None)(clone(j.original.__wrapped__, SOURCE=SOURCE))
enabled = lru_cache(None)(clone(j.discover.__wrapped__, backend=backend))
valid = clone(j.old_valid, host=enabled)
collect = clone(src.pack, init=valid)
packet = clone(src.packet, host=enabled, collect=collect)
create = clone(sw.create, enabled=enabled)


class Main(src.Inline):
    wrapped = clone(j.Inline.issue, packet=packet)
    issue = clone(src.Inline.issue, host=enabled)


IMAGES = {
    "b3n16x3": [
        "pd_kmerge31",
        {
            "grid": 28,
            "q": {"gap": 1, "first": 38, "late": 3},
            "first": [20, 10, 1, 4],
            "hop": [16, 1],
            "out": {
                "timeline": [0, 1, 2, 3, 3, 4],
                "first": 1,
                "lds": 1,
                "keep": 1,
                "stride": 3,
            },
        },
        "493ce2730e62b3f819923a16c7d9c362ed368f7c4f20043bee3d28da7fa09304",
        "7937cf3c16575ad52baefa59f6486aaaa95299a608c54e28da30b5ba6619fe26",
    ],
    "m1c3l1v0": [
        "pd_kstop31",
        {"grid": 28, "mode": 1, "cut": 3, "lean": 1, "vector": 0},
        "7104df97372ddc9368536daa028dab2059cf9c6e232a406a306502955e7e4bd1",
        "2e822bd3c8f3f44ae5f2b06b2e8aa478a993ae48507348106cbb6e971ae32b29",
    ],
    "c5q3a1": [
        "pd_kswing31",
        {"grid": 28, "norm": 1, "lean": 1, "cut": 5, "QK5": 3, "QK6": 1},
        "0f68763a56de2edec2fce198735c94b4392fd02a03a2e55277090d8df431fbbf",
        "2ae10769d8860c0228296ab63db070db5bfae4d7c3298dd00173001095872f32",
    ],
}


@lru_cache(None)
def image(key, dev):
    name, c, a, b = IMAGES[key]
    fn = {"pd_kmerge31": full, "pd_kswing31": window, "pd_kstop31": tiny}[name]
    return validate(fn(c), a, b, dev)


def binary(key):
    return lru_cache(None)(lambda dev: image(key, dev))


def narrow(b, q, s, v, spec, nc, stream, mask):
    n = q.shape[0]
    if (
        n <= 28
        and not mask
        and b.r == 2
        and n == getattr(b, "physical", n)
        and getattr(b, "short_arena", False)
        and j.host() is not None
        and enabled() is not None
    ):
        return src.inline(b, q, s, v, spec, nc, stream, mask, Main)
    return j.wider(b, q, s, v, spec, nc, stream, mask)


reserve = clone(kp.reserve, padded=enabled)
prepare = clone(kp.issue_frame, padded=enabled)


class Local(kp.Local):
    __init__ = clone(kp.Local.__init__, reserve=reserve)


def candidate(spec, n, mode):
    # Use the validated per-row vector only. Different requests and
    # ranks may use different schedules, with identical FP32 reduction.
    lengths, high = data(spec, n)
    total = spec.useful
    if high <= 192:
        return None
    if high <= 256:
        # 28 persistent blocks revisit every 28th local query. A block
        # with all tails scheduled at 256 cannot use the early exit.
        if n < 384:
            return None
        peak = np.bincount(OWNER[:n], COST[6][lengths] + 160).max()
        k = "b3c3d12" if peak * 100 >= 98 * 416 * ((n + 27) // 28) else "b6c5d8"
    elif high <= 448:
        return None
    elif total <= 310 * n or (
        high == 640 and not np.any((lengths > 256) & (lengths < 640))
    ):
        k = "b6c5d8"
    elif mode == "near" and total >= 570 * n:
        k = "b4c0d8"
    else:
        return None
    return k, int(COST[TABLE[k][0]["levels"]][lengths].sum())


def dispatch():
    kernel = binary("b3n16x3")
    early = binary("m1c3l1v0")
    score = binary("c5q3a1")
    select = clone(w.select, wider=narrow)
    rd = clone(w.plan, make=lambda p, f: f, select=select)(1, 1)
    base = clone(masked, target=candidate)("near", rd)

    def read(b, q, s, v, spec, nc, stream, mask):
        op = base(b, q, s, v, spec, nc, stream, mask)
        if op.masked:
            return op
        return replace(op, q, early if op.n <= 128 else kernel)

    def win(f, q, s, stream):
        if f.window.useful < 128 * f.window.n and f.window.n <= 256:
            return j.window(f, q, s, stream)
        return create(f, q, s, stream, score)

    maker = clone(bound, window=win, _dispatcher=clone(_dispatcher, Fused=sw.Received))
    maker = clone(maker, frame=prepare, Wrapped=Local)
    return maker(decoded, read)


fast = dispatch()


def p12_preload():
    """Call on the assigned device, after worker initialization. No KV,
    layer data, or transient model tensors are read by this helper.
    """
    version = prove()["version"]
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("P12 preload does not support capture")
    dev = torch.cuda.current_device()
    if "C600-U" not in torch.cuda.get_device_name(dev):
        raise RuntimeError("P12 expects C600-U")
    native = host() is not None
    for tag in ("mini", "slim", "mid", "row6"):
        rows(dev, tag)
    general_window(dev)
    band(dev)
    count = size = 0
    if native:
        short_image(dev, 0)
        short_image(dev, 1)
        index, buffer, _ = device_plan(torch.device("cuda", dev))
        count = len(index)
        size = buffer.numel() * buffer.element_size()
    extension = enabled() is not None
    for tag in IMAGES:
        image(tag, dev)
    for tag in ("b3c3d12", "b6c5d8", "b4c0d8"):
        masked_image(dev, tag)
    return dict(
        version=version,
        device=dev,
        native=native,
        extended=extension,
        lists=count,
        bytes=size,
    )


__all__ = ["fast", "host", "p12_preload"]
