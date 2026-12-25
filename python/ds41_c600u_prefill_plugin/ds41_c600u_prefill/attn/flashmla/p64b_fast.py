"""CP8 late Prefill. Prebind the Triton launcher for 0.5.21 on C600-U.
One owner per (stream, device, pool sizes). Kernel constants, scratch and
alignment classes are invariant. Each call binds fresh Q/K/V, mask and output.
Use the same stream and the same repair scan as the original P22 reader.
"""

from . import p22_padded
from .p47_pages import _slots, _pack, _gather
from .pd_scan31 import _scan
import torch
from triton import knobs


def bind(fn, args, st, warps, stages=None):
    opts = dict(num_warps=warps)
    if stages is not None:
        opts["num_stages"] = stages
    k = fn.warmup(*args, grid=(1,), **opts)
    h = k.run
    assert h.global_scratch_size == h.profile_scratch_size == 0
    assert k.function and k.metadata.num_warps == warps
    return (
        k,
        h.launch,
        (1, 1, st, k.function, None, None, k.packed_metadata, None, None, None),
    )


def supported():
    return (
        not knobs.runtime.launch_enter_hook.calls
        and not knobs.runtime.launch_exit_hook.calls
    )


class Reader:
    def __init__(self, q, sw, w, l, ex, e, j, s):
        # Inputs validated by p64_read.run. The following warmup tensors are
        # referenced by type and alignment only. Nothing reads uninitialized KV.
        assert supported()
        self.st = st = torch.cuda.current_stream().cuda_stream
        self.device = d = q.device
        self.cs, self.ce = cs, ce = len(sw) * 256, len(ex) * 256

        def ints(*sz):
            return torch.empty(sz, dtype=torch.int32, device=d)

        self.seq = seq = ints(512 * 640)
        self.ids = ids = ints(512, 1, 640)
        self.owners = owners = ints(cs + ce)
        self.stats = ints(2).zero_()
        self.bad = bad = self.stats[:1]
        self.repairs = count = self.stats[1:]
        self.lens = lens = ints(2048).zero_()
        self.kv = v = torch.empty((512 * 640, 1, 512), device=d, dtype=torch.bfloat16)
        self.plan = plan = p22_padded.Plan(d.index, 512, 640, "b6c5d8")
        self.pack1 = bind(_slots, (w, l, e, j, seq, owners, bad, cs, ce, True), st, 4)
        self.pack2 = bind(_pack, (seq, owners, ids, lens, bad, True), st, 4)

        def gather(x, base, width):
            return bind(
                _gather,
                (
                    x.view(torch.float8_e4m3fn),
                    x.view(torch.uint8),
                    x.view(torch.bfloat16),
                    v,
                    seq,
                    owners,
                    base,
                    width,
                    4,
                    True,
                ),
                st,
                4,
                1,
            )

        self.window = gather(sw, 0, 128)
        self.extra = gather(ex, cs, 512)
        # n==1 is never selected. Other integers split only by 16-alignment.
        self.scan = [
            bind(
                _scan,
                (
                    q,
                    v,
                    ids,
                    s,
                    lens,
                    q,
                    plan.m,
                    plan.h,
                    count,
                    n,
                    16,
                    640,
                    16,
                    32,
                    True,
                ),
                st,
                4,
                1,
            )
            for n in (15, 16)
        ]
        ptr = torch.Tensor.data_ptr
        self.slots = ptr(seq), ptr(owners), ptr(bad), cs, ce, True
        self.map = ptr(seq), ptr(owners), ptr(ids), ptr(lens), ptr(bad), True
        self.small = ptr(v), ptr(seq), ptr(owners), 0, 128, 4, True
        self.big = ptr(v), ptr(seq), ptr(owners), cs, 512, 4, True
        self.mx = ptr(plan.m), ptr(plan.h), ptr(count)
        self.kv_ptr = ptr(v)
        self.ix = ptr(ids)
        self.len_ptr = ptr(lens)
        self.p = plan.params[0]
        self.p.nk = len(v)
        self.p.kv = self.kv_ptr
        self.p.ix = self.ix
        self.p.hint = self.len_ptr
        self.p.lens = self.len_ptr
        self.rt, _, self.entry = plan.body
        self.driver = self.rt.mcModuleLaunchKernel
        self.checked = p22_padded.mla31._check
        self.args = plan.params[2]

    def gather(self, n, sw, w, l, ex, e, j, fresh):
        if fresh:
            _, a, x = self.pack1
            a(n, *x, w, l, e, j, *self.slots)
            _, a, x = self.pack2
            a(n, *x, *self.map)
        _, a, x = self.window
        a(n * 32, *x, sw, sw, sw, *self.small)
        if fresh:
            _, a, x = self.extra
            a(n * 128, *x, ex, ex, ex, *self.big)

    def read(self, n, q, s):
        # Rebind the assembly descriptor. Launch parameters are copied by MACA.
        y = torch.empty((n, 64, 512), dtype=torch.bfloat16, device=self.device)
        o = y.data_ptr()
        p = self.p
        p.n = n
        p.q = q
        p.sink = s
        p.out = o
        self.checked(
            self.rt,
            self.driver(
                self.entry,
                min(n, 28),
                1,
                1,
                512,
                1,
                1,
                131072,
                self.st,
                None,
                self.args,
            ),
        )
        _, a, x = self.scan[int((n & 15) == 0)]
        a(
            (n + 15) // 16,
            *x,
            q,
            self.kv_ptr,
            self.ix,
            s,
            self.len_ptr,
            o,
            *self.mx,
            n,
            16,
            640,
            16,
            32,
            True,
        )
        return y
