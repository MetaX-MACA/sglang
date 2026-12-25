"""Exact row counts for arbitrary P chunks. One extra QK read already
has the scalar pointer in s46:s47. Use only with physically valid indices.
"""

import ctypes as ct
import re, math
from .pd_ragged31 import bare, masks, STABLE, g


def read(nextrow):
    if not nextrow:
        return [
            "mov_b32 r244, s4",
            "and_b32 r244, 0x7ff, r244",
            "shl_b32 r244, 2, r244",
            "snop 5",
            "ldg_b32 r242, s46, r244, 0x0",
            "arrive gvmcnt(0)",
        ]
    return [
        "sadd_co_i32 s38, -1, s5",
        "sadd_co_u32 s39, 28, s4",
        "smin_u32 s38, s39, s38",
        "mov_b32 r244, s38",
        "and_b32 r244, 0x7ff, r244",
        "shl_b32 r244, 2, r244",
        "snop 5",
        "ldg_b32 r242, s46, r244, 0x0",
    ]


def init():
    return [
        "shr_b32 r252, 7, r243",
        "and_b32 r244, 16, r252",
        "and_b32 r252, 3, r252",
        "shl_add_u32 r244, 2, r252, r244",
        "snop 5",
        "sub_i32 r244, r242, r244",
        "mov_b32 r242, 0xff800000",
        "snop 5",
    ]


def program(c):
    tiles = c["tiles"]
    a = bare(0 if tiles == 4 else 2, tiles)
    assert "ldu_b256 s40, s0, 0x28" in a and not any(
        re.search(r"\bs(46|47)\b", t) for t in a
    )
    end = a.index("bra_smsks QKLrow")
    pos = [
        j
        for j, t in enumerate(a[:end])
        if t in ("max_f32 r209, r209, r192", "max_f32 r209, r209, r200")
    ]
    assert len(pos) == min(14, tiles) + 1
    first = a.index("bra LdoneSink")
    assert not any(re.search(r"\br(242|244)\b", t) for t in a[first:end])
    assert not any(
        re.search(r"\bs(34|35|38|39|54|55|56|57)\b", t) for t in a[pos[0] : end]
    )
    prev, most = [i for i in range(pos[-2], pos[-1]) if a[i] == "barrier"]
    # Prefetch in D21 before the next five loads. Its original wait counter
    # consumes this additional, older fetch before the D22 normalization.
    assert a[most - 2] in ("arrive gvmcnt(5)", "arrive gvmcnt(0)")
    assert sum(t.startswith("ldg_") for t in a[prev + 1 : most]) >= int(a[most - 2][-2])
    assert not any("r252" in t for t in a[prev:end])
    for j, i in reversed(list(enumerate(pos))):
        k = int(a[i].rsplit("r", 1)[1])
        assert k == 192 + j % 2 * 8
        extra = init() if j in (0, len(pos) - 1) else []
        ops = masks(dict(block=True), k)
        if c.get("pad") is not None:
            pad = c["pad"]
            assert pad in range(6)
            ops = [f"snop {pad}" if t == "snop 5" else t for t in ops]
        a[i:i] = extra + ops
        if j == len(pos) - 1:
            a[prev + 1 : prev + 1] = read(True)
    a[first:first] = read(False)
    return a


def assembly(c):
    return (
        (STABLE / "envelope.s.in")
        .read_text()
        .replace("@MAIN_BODY@", g.emit(program(c)))
    )


from .pd_lane31 import torch, mla31


class Rows:
    def __init__(self, z, tiles, code):
        self.z = z
        q, v, i, s, l = z
        n = len(q)
        pitch = 128 if tiles == 4 else 640
        self.tiles = tiles
        self.device = q.device.index
        if not (
            0 < n <= 2048
            and tiles in (4, 8, 14, 20)
            and q.is_cuda
            and torch.cuda.current_device() == self.device
            and "C600-U" in torch.cuda.get_device_name(self.device)
            and 0 < len(v) <= 1048576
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
        if l.untyped_storage().nbytes() - 4 * l.storage_offset() < 2048 * 4:
            raise ValueError("use a padded length buffer")
        self.out = (
            torch.empty_like(q),
            torch.empty((n, 64), device=q.device, dtype=torch.float32),
            torch.empty((n, 64), device=q.device, dtype=torch.float32),
        )
        self.pitch = pitch
        self.code = code

    def __call__(self):
        q, v, i, s, l = self.z
        o, m, h = self.out
        w = self.pitch
        scale = 512**-0.5
        if torch.cuda.current_device() != self.device:
            raise ValueError("device mismatch")
        stream = torch.cuda.current_stream().cuda_stream
        p = mla31.Params(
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
            l.data_ptr(),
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
