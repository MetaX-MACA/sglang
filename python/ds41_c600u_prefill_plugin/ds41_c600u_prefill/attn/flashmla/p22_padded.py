"""CP8 scratch scoped to one source workspace, stream and attention step.
Same P19 images and masks. Share the launch descriptor and reduction scratch,
never Q/V/sink pointers or output storage, between sequential decoder layers.
"""

import ctypes as ct, math
import torch
from .pd_lane31 import mla31
from .p_bridge import code
from .pd_scan31 import _scan
from .p_gate import _conditional
from . import p_duo_build
from .p_gate_prepare import binary as guarded
from functools import lru_cache

Param = mla31.Params
assert ct.sizeof(Param) == 152 and Param.hint.offset == 64 and Param.out.offset == 120


def args(n, pitch, stream, m, h):
    scale = 512**-0.5
    p = Param(
        n,
        0,
        64,
        1,
        512,
        512,
        pitch,
        scale,
        scale * math.log2(math.e),
        0,
        None,
        None,
        None,
        None,
        None,
        None,
        32768,
        512,
        512,
        512,
        pitch,
        pitch,
        32768,
        512,
        None,
        m,
        h,
        stream,
    )
    size = ct.c_size_t(ct.sizeof(p))
    extra = (mla31.PTR * 5)(1, ct.addressof(p), 2, ct.addressof(size), None)
    return p, size, extra


class Plan:
    max_rows = 2048

    @staticmethod
    def masked_image(device, pitch, kind, n):
        return code(device, pitch, kind)

    def __init__(self, device, n, pitch, kind, offset=0):
        assert (
            torch.cuda.current_device() == device
            and "C600-U" in torch.cuda.get_device_name(device)
        )
        assert (
            not torch.cuda.is_current_stream_capturing()
            and 0 <= offset < n <= self.max_rows
            and offset % 16 == 0
        )
        assert pitch in (640, 128) and ((kind == "window") == (pitch == 128))
        self.matched = kind in ("split", "select")
        assert not offset or self.matched
        assert (
            not self.matched or n <= 2048
        )  # device selector reads lengths[2048 + offset]
        self.n = n
        self.pitch = pitch
        self.offset = offset
        self.dev = torch.device("cuda", device)
        self.stream = torch.cuda.current_stream().cuda_stream
        x = torch.empty((2, n, 64), device=self.dev, dtype=torch.float32)
        self.m, self.h = x[0], x[1]
        self.params = args(
            n - offset,
            pitch,
            self.stream,
            self.m.data_ptr() + offset * 256,
            self.h.data_ptr() + offset * 256,
        )
        self.grid = min(n - offset, 28)
        if self.matched:
            self.primary = p_duo_build.binary(device, "dense")
            self.rescue = p_duo_build.binary(
                device, "standard16" if (n - offset) % 16 == 0 else "standard1"
            )
            self.g2 = (n - offset) // (16 if (n - offset) % 16 == 0 else 1)
            self.body = guarded(device)
        else:
            assert kind in ("window", "b6c5d8", "b4c0d8", "b3c3d12")
            self.body = self.masked_image(device, pitch, kind, n)
        if offset:
            self.head = args(
                offset, pitch, self.stream, self.m.data_ptr(), self.h.data_ptr()
            )
            self.before = code(device, pitch, "b6c5d8")
        self.inuse = False

    def _run(self, desc, kernel, grid):
        rt, mod, fn = kernel
        mla31._check(
            rt,
            rt.mcModuleLaunchKernel(
                fn, grid, 1, 1, 512, 1, 1, 131072, self.stream, None, desc[2]
            ),
        )

    def _issue(self, q, v, i, s, l, counter, flag, physical):
        # All pointers are rebound on every call. Parameters are copied by the
        # launch API. No pointer survives into a later layer as an input.
        n = self.n
        y = torch.empty((physical, 64, 512), dtype=q.dtype, device=self.dev)
        q0, kv, ix, sink, lengths, out = map(torch.Tensor.data_ptr, (q, v, i, s, l, y))
        m = self.m
        h = self.h
        off = self.offset
        if off:
            p = self.head[0]
            p.nk = len(v)
            p.q = q0
            p.kv = kv
            p.ix = ix
            p.hint = lengths
            p.sink = sink
            p.lens = lengths
            p.out = out
            self._run(self.head, self.before, min(off, 28))
            _scan[((off + 15) // 16,)](
                q,
                v,
                i,
                s,
                l,
                y,
                m,
                h,
                counter,
                off,
                16,
                640,
                16,
                32,
                True,
                num_warps=4,
                num_stages=1,
            )
        p = self.params[0]
        p.nk = len(v)
        p.q = q0 + off * 65536
        p.kv = kv
        p.ix = ix + off * 2560
        p.hint = lengths + off * 4
        p.sink = sink
        p.out = out + off * 65536
        groups = ((n - off + 15) // 16,)
        if self.matched:
            p.lens = None
            self._run(self.params, self.primary, self.grid)
            self._run(self.params, self.rescue, self.g2)
            p.lens = p.hint
            self._run(self.params, self.body, self.grid)
            if off:
                _conditional[groups](
                    q[off:],
                    v,
                    i[off:],
                    s,
                    l[off:],
                    y[off:],
                    m[off:],
                    h[off:],
                    counter,
                    n - off,
                    flag,
                    num_warps=4,
                    num_stages=1,
                )
            else:
                _conditional[groups](
                    q, v, i, s, l, y, m, h, counter, n, flag, num_warps=4, num_stages=1
                )
        else:
            p.lens = lengths
            self._run(self.params, self.body, self.grid)
            _scan[groups](
                q,
                v,
                i,
                s,
                l,
                y,
                m,
                h,
                counter,
                n,
                16,
                self.pitch,
                16,
                32,
                True,
                num_warps=4,
                num_stages=1,
            )
        if n < physical:
            y[n:].zero_()
        return y

    def run(self, q, v, i, s, l, counter, flag, physical=0):
        # Q/V/sink are validated in kernels.supported before preparing.
        # Verify every shape and bound here too; this is an internal reader.
        n = self.n
        assert torch.cuda.current_device() == self.dev.index
        assert self.stream == torch.cuda.current_stream().cuda_stream and not self.inuse
        assert (
            q.shape == (n, 64, 512)
            and v.shape[1:] == (1, 512)
            and 0 < len(v) <= 1048576
            and s.shape == (64,)
        )
        assert (
            i.shape == (n, 1, self.pitch) and l.shape == (n,) and counter.shape == (1,)
        )
        assert (
            q.dtype == v.dtype == torch.bfloat16
            and s.dtype == torch.float32
            and i.dtype == l.dtype == counter.dtype == torch.int32
        )
        assert all(
            t.device == self.dev and t.is_contiguous() and not t.data_ptr() % 16
            for t in (q, v, i, s, l)
        )
        assert counter.device == self.dev
        assert l.untyped_storage().nbytes() >= 4 * (l.storage_offset() + 2048)
        if self.matched:
            assert (
                flag is not None
                and flag.shape == (1,)
                and flag.device == self.dev
                and flag.dtype == l.dtype
            )
            assert l.data_ptr() + (self.offset + 2048) * 4 == flag.data_ptr()
            assert flag.untyped_storage().data_ptr() == l.untyped_storage().data_ptr()
            assert l.untyped_storage().nbytes() >= 4 * (
                l.storage_offset() + self.offset + 2049
            )
        else:
            assert flag is None
        self.inuse = True
        try:
            assert physical == 0 or self.n <= physical <= 2048
            return self._issue(q, v, i, s, l, counter, flag, physical or n)
        finally:
            self.inuse = False
