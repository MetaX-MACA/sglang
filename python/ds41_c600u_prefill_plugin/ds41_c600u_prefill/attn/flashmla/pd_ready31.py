"""Bound reader launches for contiguous CP8 EXTEND groups.
No saved activations. A producer, stream change, layout change or layer mismatch
invalidates the binding. The optional compiled launcher is private to this batch.
"""

import ctypes as ct, math
from .pd_nf31 import both as first, code, row
from .pd_wave31 import joint
from .pd_scan31 import Panel, Rows, repair, layout, _scan
from .pd_lane31 import mla31, torch
from .pd_gatherv31 import _v4, gather

FP = torch.float8_e4m3fn
BF = torch.bfloat16
U8 = torch.uint8
F32 = torch.float32


class Reader:
    def __init__(self, b, q, s, v, plan, nc, stream, mask):
        dev = q.device.index
        self.v = v
        self.wi = b.wi
        self.dst = v[nc:]
        self.nw = self.wi.numel()
        self.stream = stream
        self.plan = plan
        n = self.n = q.shape[0]
        self.shape = (n, 64, 512)
        self.ext = (n + 15) // 16
        self.scan = None
        self.decode = None
        self.decode_layout = None
        if mask:
            ((a, j, rows, w, ix, l, words, src),) = plan.slabs
            if src is not None or a or j != n or rows != n:
                raise ValueError("not a single contiguous plan")
        else:
            w, ix, l = 640, b.combined[:, None], b.lens
        self.ix, self.l = ix, l
        z = q[:, 0], v, ix, s, l
        self.masked = w != 640
        if self.masked:
            op = (
                Panel(z, words, code(dev, "all"))
                if words
                else Rows(z, -w // 32, row(dev, -w // 32))
            )
            launches = [(min(n, 28), op.code)]
            strides = (
                words
                if words
                else [
                    *q[:, 0].stride()[:2],
                    *v.stride()[:2],
                    640,
                    640,
                    *q[:, 0].stride()[:2],
                ]
            )
            self.counter = plan.counter
        else:
            layout(*z)
            op = b.cls(*z, "direct3")
            launches = zip(op.grids, op.launches)
            strides = [
                *q[:, 0].stride()[:2],
                *v.stride()[:2],
                640,
                640,
                *q[:, 0].stride()[:2],
            ]
        self.first, self.mx, self.lse = op.out
        scale = 512**-0.5
        pp = self.params = mla31.Params(
            n,
            v.shape[0],
            64,
            1,
            512,
            512,
            640,
            scale,
            scale * math.log2(math.e),
            0,
            None,
            v.data_ptr(),
            ix.data_ptr(),
            l.data_ptr(),
            None,
            l.data_ptr() if self.masked else None,
            *strides,
            None,
            self.mx.data_ptr(),
            self.lse.data_ptr(),
            stream,
        )
        self.sized = ct.c_size_t(ct.sizeof(pp))
        self.extra = (mla31.PTR * 5)(
            1, ct.addressof(pp), 2, ct.addressof(self.sized), None
        )
        self.launch = [
            (
                rt,
                rt.mcModuleLaunchKernel,
                (fn, grid, 1, 1, 512, 1, 1, 131072, stream, None, self.extra),
            )
            for grid, (rt, _, fn) in launches
        ]

    def issue(self, sw, q, s, prebind):
        n = self.n
        ptr = sw.data_ptr()
        layout_key = (sw.shape[0], sw.stride(0))
        stride = layout_key[1]
        slots = layout_key[0] * 256
        nw = self.nw
        stream = self.stream
        if self.decode is not None and layout_key == self.decode_layout:
            self.decode(
                ptr,
                ptr,
                ptr,
                self.wi.data_ptr(),
                self.dst.data_ptr(),
                nw,
                slots,
                256,
                stride,
                8,
                0,
                1,
                stream=stream,
            )
        elif prebind:
            grid = (nw + 7) // 8
            compiled = _v4[(grid,)](
                sw.view(FP),
                sw,
                sw.view(BF),
                self.wi,
                self.dst,
                nw,
                slots,
                256,
                stride,
                8,
                0,
                1,
                num_warps=1,
            )
            self.decode = compiled[(grid, 1, 1)]
            self.decode_layout = layout_key
        else:
            gather(sw, self.wi, 256, self.dst, (1, 8, 1, 0))
        p = self.params
        y = self.first
        if y is None:
            y = q.new_empty(self.shape)
        else:
            self.first = None
        p.q, p.sink, p.out = q.data_ptr(), s.data_ptr(), y.data_ptr()
        for rt, run, args in self.launch:
            status = run(*args)
            if status:
                mla31._check(rt, status)
        if self.masked:
            if self.scan is not None:
                self.scan(
                    p.q,
                    p.kv,
                    p.ix,
                    p.sink,
                    p.hint,
                    p.out,
                    p.mx,
                    p.lse,
                    self.counter.data_ptr(),
                    n,
                    16,
                    640,
                    16,
                    32,
                    True,
                    stream=stream,
                )
            elif prebind:
                compiled = _scan[(self.ext,)](
                    q,
                    self.v,
                    self.ix,
                    s,
                    self.l,
                    y,
                    self.mx,
                    self.lse,
                    self.counter,
                    n,
                    16,
                    640,
                    16,
                    32,
                    True,
                    num_warps=4,
                    num_stages=1,
                )
                self.scan = compiled[(self.ext, 1, 1)]
            else:
                repair(
                    (q[:, 0], self.v, self.ix, s, self.l),
                    y,
                    self.mx,
                    self.lse,
                    self.counter,
                )
        p.q = p.sink = p.out = None
        return y


def checked(x, k, fb, pool, m, sw, ex, q, s, prebind):
    n = x.n
    dev = x.dev
    if (
        x.real != n
        or not 0 < n <= 2048
        or not x.reuse_groups
        or x.expected != k
        or x.packed.pool is not pool
        or x.pool is not x.packed
        or x.cache is not x.b.forward_metadata.sparse_prefill_cache
        or x.b.forward_metadata.late_layer_tail is not None
        or pool.request_window is not None
        or getattr(x.b, "is_dspark_draft", False)
        or x.b.head_dim_v != 512
        or not math.isclose(x.b.softmax_scale, 512**-0.5, rel_tol=1e-7)
        or q.device != dev
        or q.dtype != BF
        or q.shape != (n, 1, 64, 512)
        or not q.is_contiguous()
        or q.data_ptr() % 16
        or s is None
        or s.device != dev
        or s.dtype != F32
        or s.shape != (64,)
        or not s.is_contiguous()
        or s.data_ptr() % 16
        or torch.cuda.is_current_stream_capturing()
        or torch.cuda.current_device() != dev.index
        or torch.cuda.current_stream().cuda_stream != x.stream
    ):
        return
    piece = x.pieces[0]
    b = piece.plans.get(2)
    if b is None or b.saved is None or len(b.entries) != 1:
        return
    key, next_id = b.saved
    if (
        next_id != k
        or key[0] != 2 + 6 * ((k - 2) // 6)
        or pool.source_layer_of(k) != key[0]
    ):
        return
    prev, prior, raw, table = b.rawref
    if (
        m is not prev
        or m.page_table is not table
        or m.sparse_raw_indices(2) is not raw
        or raw.data_ptr() != key[3]
        or not raw.is_contiguous()
        or raw.device != dev
        or raw.dtype != torch.int32
        or raw.ndim != 2
        or raw.shape[1] != 512
        or raw.shape[0] < n
        or (table.data_ptr(), table.stride(), table.shape) != key[4:7]
        or table.device != dev
        or table.dtype != torch.int32
    ):
        return
    if (
        pool.get_extra_key_layout(k) != b.v4
        or pool.get_swa_key_layout() != b.v4
        or pool.get_extra_key_page_size(k) != 128
        or ex is None
        or sw is None
        or ex.device != dev
        or sw.device != dev
        or sw.dtype not in (FP, U8)
        or ex.dtype not in (FP, U8)
        or ex.shape != (b.spec[1], 128, 1, 584)
        or ex.stride(0) != key[2][0]
        or ex.stride(1) != 584
        or ex.stride(3) != 1
        or ex.data_ptr() != key[1]
        or sw.shape != (b.spec[0], 256, 1, 584)
        or sw.stride(0) < 256 * 584
        or sw.stride(1) != 584
        or sw.stride(3) != 1
        or (sw.stride(0) | sw.data_ptr()) % 16
    ):
        return
    a, j, nc, mask, v = b.entries[0]
    plan = b.maps.get(0)
    if a or j != n or (mask and (plan is None or len(plan.slabs) != 1)):
        return
    reader = getattr(b, "reader", None)
    if reader is None:
        b.reader = reader = Reader(b, q, s, v, plan, nc, x.stream, mask)
    if reader.plan is not plan or reader.v is not v or reader.wi is not b.wi:
        raise ValueError("reader plan lifetime changed")
    sv = sw.view(b.spec[0], 256 * 584)
    if sv.dtype != U8:
        sv = sv.view(U8)
    x.packed.window = sv
    x.packed.extra = prior
    x.packed.current = k
    y = reader.issue(sv, q, s, prebind)
    b.saved = (key, k + 1)
    b.hits += 1
    piece.hits += 1
    x.hits += 1
    b.last = piece.last = x.last = b.pick + ("_masked" if mask else "_full") + "_reader"
    x.expected = k + 1
    x.fast_hits = getattr(x, "fast_hits", 0) + 1
    return y


def make(producer, prebind):
    def dispatch(b, mode, q, layer, ratio, fb, pool, meta, sink, sw, ex, rank):
        x = getattr(b, "_hey_prefill_group", None)
        if x is not None:
            if ratio == 2 and 2 < layer < 20 and (layer - 2) % 6 and mode == "group":
                try:
                    y = checked(x, layer, fb, pool, meta, sw, ex, q, sink, prebind)
                except BaseException:
                    b._hey_prefill_group = None
                    raise
                if y is not None:
                    return y
            if 1 < layer <= 20:
                for part in x.pieces:
                    bank = part.plans.get(2)
                    if bank is not None:
                        bank.reader = None
        return producer(b, mode, q, layer, ratio, fb, pool, meta, sink, sw, ex, rank)

    return dispatch


bound = make(first, False)
quick = make(first, True)
both = make(joint, True)
