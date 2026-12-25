"""C600-U ordinary-layout, 128 valid BF16 keys per Prefill row."""

from functools import lru_cache
import ctypes as ct
import math
from .pd_window31 import assembly, replay
from .pd_lane31 import validate, mla31, torch

TESTED = {
    0: (
        "89e7d64a52d06a6c84b282ba145e0f16ee502a6018d5f717395e6f054e0b5221",
        "a1480b85772f6985cd3c0aa18c84a4e62d9eba2874f4547bcc3617ee38c4688e",
    ),
    1: (
        "44969a3ffe91bbac1fb5253b49157c8563edab1b9ccf53d89a75988778d0a532",
        "0ac5d041b8d6e7f1ef9300419b8491d08337093104258db48549a984071a28d7",
    ),
    16: (
        "7f38d640380df82f533b321d6c03da22cced4406bbead869941267251a7f451b",
        "f65ae81a16e5cb0a0c860c518a9c930e809884fcde0a3e011bbc659e00eba628",
    ),
}


@lru_cache(None)
def load(device, key):
    asm, elf = TESTED[key]
    return validate(assembly() if key == 0 else replay(key), asm, elf, device)


class Window:
    """Caller already validated every length, index and shape in the current stream."""

    def __init__(self, q, kv, ix, sink, lens, *, loader=load):
        self.inputs = q, kv, ix, sink, lens
        self.device = q.device.index
        n = len(q)
        group = 1 if n % 16 else 16
        self.launches = (loader(self.device, 0), loader(self.device, group))
        self.grids = (n, n // group)
        self.out = (
            torch.empty_like(q),
            torch.empty((n, 64), device=q.device, dtype=torch.float32),
            torch.empty((n, 64), device=q.device, dtype=torch.float32),
        )

    def __call__(self):
        q, v, ix, s, l = self.inputs
        o, m, h = self.out
        if torch.cuda.current_device() != self.device:
            raise ValueError("device mismatch")
        stream = torch.cuda.current_stream().cuda_stream
        scale = 512**-0.5
        p = mla31.Params(
            len(q),
            len(v),
            64,
            1,
            512,
            512,
            128,
            scale,
            scale * math.log2(math.e),
            0,
            q.data_ptr(),
            v.data_ptr(),
            ix.data_ptr(),
            l.data_ptr(),
            s.data_ptr(),
            None,
            *q.stride()[:2],
            *v.stride()[:2],
            128,
            128,
            *o.stride()[:2],
            o.data_ptr(),
            m.data_ptr(),
            h.data_ptr(),
            stream,
        )
        size = ct.c_size_t(ct.sizeof(p))
        extra = (mla31.PTR * 5)(1, ct.addressof(p), 2, ct.addressof(size), None)
        for grid, (rt, _, fn) in zip(self.grids, self.launches):
            mla31._check(
                rt,
                rt.mcModuleLaunchKernel(
                    fn, grid, 1, 1, 512, 1, 1, 131072, stream, None, extra
                ),
            )
        return self.out


def prepare(q, v, i, s, l, **kw):
    if q.ndim != 3 or v.ndim != 3:
        raise ValueError("expected flattened query and KV")
    n = len(q)
    if (
        not q.is_cuda
        or not 1 <= n <= 16384
        or not 1 <= len(v) <= 1048576
        or "C600-U" not in torch.cuda.get_device_name(q.device)
    ):
        raise ValueError("unsupported number of tokens, layout or device")
    for t, shape, dtype in zip(
        (q, v, i, s, l),
        ((n, 64, 512), (len(v), 1, 512), (n, 1, 128), (64,), (n,)),
        (torch.bfloat16, torch.bfloat16, torch.int32, torch.float32, torch.int32),
    ):
        if (
            t.dtype != dtype
            or t.shape != shape
            or t.device != q.device
            or t.data_ptr() % 16
            or not t.is_contiguous()
        ):
            raise ValueError("wrong tensor layout")
    if not bool(((l == 128).all() & (i >= 0).all() & (i < len(v)).all()).item()):
        raise ValueError("full 128-key window required")
    return Window(q, v, i, s, l, **kw)
