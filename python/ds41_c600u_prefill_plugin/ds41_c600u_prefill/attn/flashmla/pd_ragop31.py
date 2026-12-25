"""Launch one dynamic span/rank masked primary without reinterpreting pointers.
Only use in the sandbox harness after sanitizing all indices. The main operator
must be followed by a max check and the masked native fallback.
"""

import ctypes as ct
import math
from .pd_ragged31 import shape
from .pd_lane31 import torch, mla31

_fields = []
for key, t in mla31.Params._fields_:
    if key == "hint":
        _fields.extend([("span_mask", ct.c_int32), ("first", ct.c_int32)])
    else:
        _fields.append((key, t))


class Param(ct.Structure):
    _fields_ = _fields


if not (
    ct.sizeof(Param) == ct.sizeof(mla31.Params) == 152
    and Param.span_mask.offset == 64
    and Param.first.offset == 68
    and Param.out.offset == 120
):
    raise RuntimeError("invalid P parameter layout")


class Mask:
    def __init__(self, z, span, r, rank, code):
        self.z = z
        q, v, i, s, l = z
        n = len(q)
        pitch = 640 if r else 128
        self.tiles = shape(span, r)
        self.device = q.device.index
        if not (
            0 < n <= 2048
            and n % span == 0
            and 0 <= rank < 8
            and q.is_cuda
            and torch.cuda.current_device() == self.device
            and "C600-U" in torch.cuda.get_device_name(self.device)
            and len(v) > 0
            and not torch.cuda.is_current_stream_capturing()
        ):
            raise ValueError("invalid P geometry or device")
        for t, geom, typ in [
            (q, (n, 64, 512), torch.bfloat16),
            (v, (len(v), 1, 512), torch.bfloat16),
            (i, (n, 1, pitch), torch.int32),
            (s, (64,), torch.float32),
            (l, (n,), torch.int32),
        ]:
            if (
                t.shape != geom
                or t.dtype != typ
                or t.device != q.device
                or not t.is_contiguous()
                or t.data_ptr() % 16
            ):
                raise ValueError("shape, stride, type or alignment")
        self.out = (
            torch.empty_like(q),
            torch.empty((n, 64), device=q.device, dtype=torch.float32),
            torch.empty((n, 64), device=q.device, dtype=torch.float32),
        )
        self.span, self.rank, self.pitch = span, rank, pitch
        self.code = code

    def __call__(self):
        q, v, i, s, l = self.z
        o, m, h = self.out
        w = self.pitch
        scale = 512**-0.5
        if torch.cuda.current_device() != self.device:
            raise ValueError("device mismatch")
        stream = torch.cuda.current_stream().cuda_stream
        p = Param(
            len(q),
            len(v),
            64,
            1,
            512,
            512,
            w,
            scale,
            scale * math.log2(math.e),
            0,
            q.data_ptr(),
            v.data_ptr(),
            i.data_ptr(),
            self.span - 1,
            self.rank + 1,
            s.data_ptr(),
            l.data_ptr(),
            *q.stride()[:2],
            *v.stride()[:2],
            w,
            w,
            *o.stride()[:2],
            o.data_ptr(),
            m.data_ptr(),
            h.data_ptr(),
            stream,
        )
        size = ct.c_size_t(ct.sizeof(p))
        extra = (mla31.PTR * 5)(1, ct.addressof(p), 2, ct.addressof(size), None)
        rt, mod, fn = self.code
        mla31._check(
            rt,
            rt.mcModuleLaunchKernel(
                fn, min(28, len(q)), 1, 1, 512, 1, 1, 131072, stream, None, extra
            ),
        )
        return self.out
