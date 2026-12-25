"""P11 experimental batch of short synchronous launches. The C routine
enqueues three existing checked kernels in their existing stream order.
Only a validated reader in this forward may hold a packet. No metadata
or address in the packet comes from a previous request.
"""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import tempfile, subprocess
from .pd_khead31 import make, paired, wider, host, guard, clone
from .pd_kbands31 import reader
from .pd_nimble31 import Tight, mla31
from .pd_shortbind31 import compatible, bind, dec, scan, free, knobs
from .pd_shortplan31 import Quick
from .pd_ktail31 import output_buffer

SUBMIT = r"""
/* Enqueue V4 SWA, checked attention, and the numerical guard on one MACA
   stream. Match the ABI of the installed launcher. All pointers to current
   q, sink, window and output are stack-local. No stream capture or caching. */
#include <stdint.h>
#include <stddef.h>
typedef void *Ptr;
typedef int (*Launch)(Ptr,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,Ptr,Ptr*,Ptr*);
typedef struct {
    int32_t n,nk,h,hk,d,v,k;
    float scale,scale2;
    int32_t arch;
    Ptr q,kv,ix,hint,sink,lens;
    int32_t qr,qh,kr,kh,ir,ih,outr,outh;
    Ptr out,mx,lse,stream;
} Params;
typedef struct {
    Launch submit;
    const Params *p;
    Ptr swa,main,guard,scan;
    Ptr wi,dst,count;
    int32_t nw,slots,grid,tail,swa_shared,scan_shared;
    int32_t one_window,one_scan;
} Work;
_Static_assert(sizeof(Params)==152 && offsetof(Params,out)==120, "bad attention ABI");
_Static_assert(sizeof(Work)==104 && offsetof(Work,nw)==72, "bad work ABI");

int issue_short(const Work *j,Ptr sw,Ptr q,Ptr sink,Ptr out) {
    Params p=*j->p;
    if (!j->submit || !q || !out || !sink || !sw || !j->main || !j->swa ||
        !j->wi || !j->dst || !p.hint || !p.kv || !p.ix || !p.mx || !p.lse ||
        p.n<1 || p.n>256 || p.nk<=j->nw || j->slots<=0 ||
        p.k!=640 || p.h!=64 || p.d!=512 || j->nw<1 || j->nw>32768 ||
        ((uintptr_t)q|(uintptr_t)sink|(uintptr_t)sw|(uintptr_t)out)%16 ||
        (j->one_scan && p.n!=1) || (j->one_window && j->nw!=1) ||
        (j->scan && (!j->count || p.lens!=p.hint || j->tail<(p.n+15)/16 || j->tail>(p.n+15)/16+32*8)) ||
        (!j->scan && !j->guard)) return -999;
    p.q=q; p.sink=sink; p.out=out;
    int32_t nw=j->nw,slots=j->slots;
    Ptr scratch=0;
    Ptr args[12]={&sw,&sw,&sw,(Ptr)&j->wi,(Ptr)&j->dst};
    int i=5;
    if(!j->one_window)args[i++]=&nw;
    args[i++]=&slots; args[i++]=&scratch; args[i++]=&scratch;
    int rc=j->submit(j->swa,(nw+7)/8,1,1,64,1,1,j->swa_shared,p.stream,args,0);
    if (rc) return rc;
    size_t bytes=sizeof(p);
    Ptr extra[]={(Ptr)1,&p,(Ptr)2,&bytes,0};
    rc=j->submit(j->main,j->grid,1,1,512,1,1,131072,p.stream,0,extra);
    if (rc) return rc;
    if (j->guard) {
        rc=j->submit(j->guard,j->tail,1,1,512,1,1,131072,p.stream,0,extra);
        if (rc) return rc;
    }
    if (j->scan) {
        Ptr test[12]={&p.q,&p.kv,&p.ix,&p.sink,&p.hint,&p.out,&p.mx,&p.lse,(Ptr)&j->count};
        i=9;
        if (!j->one_scan)test[i++]=&p.n;
        test[i++]=&scratch; test[i++]=&scratch;
        rc=j->submit(j->scan,j->tail,1,1,256,1,1,j->scan_shared,p.stream,test,0);
    }
    return rc;
}
"""
P = ct.c_void_p
I = ct.c_int32


class Work(ct.Structure):
    _fields_ = [
        (k, P)
        for k in ("submit", "p", "swa", "main", "guard", "scan", "wi", "dst", "count")
    ] + [
        (k, I)
        for k in (
            "nw",
            "slots",
            "grid",
            "tail",
            "swa_shared",
            "scan_shared",
            "one_window",
            "one_scan",
        )
    ]


@lru_cache(None)
def init():
    if (
        ct.sizeof(Work) != 104
        or Work.nw.offset != 72
        or ct.sizeof(mla31.Params) != 152
        or mla31.Params.out.offset != 120
    ):
        return None
    with tempfile.TemporaryDirectory() as td:
        so = Path(td) / "short.so"
        c = Path(td) / "launch.c"
        c.write_text(SUBMIT)
        subprocess.run(
            [
                "gcc",
                "-std=c11",
                "-O3",
                "-Wall",
                "-Werror",
                "-shared",
                "-fPIC",
                str(c),
                "-o",
                str(so),
            ],
            check=True,
        )
        call = ct.CDLL(str(so)).issue_short
        call.argtypes = [ct.POINTER(Work), P, P, P, P]
        call.restype = I
    return call


@lru_cache(maxsize=512)
def eligible(op, name, fixed):
    if (
        type(op.run).__name__ != "MacaLauncher"
        or op.run.global_scratch_size
        or op.run.profile_scratch_size
        or type(op.function) is not int
        or not op.function
    ):
        return False
    if name == "decode":
        prefix = ("*fp8e4nv", "*u8", "*bf16", "*i32", "*bf16")
        last = fixed[0]
        tail = ("constexpr" if last else "i32", "i32") + ("constexpr",) * 5
        meta = (1, 1, 2048, 1, 1, 1)
    else:
        prefix = (
            "*bf16",
            "*bf16",
            "*i32",
            "*fp32",
            "*i32",
            "*bf16",
            "*fp32",
            "*fp32",
            "*i32",
        )
        last = fixed[0]
        tail = ("constexpr" if last else "i32",) + ("constexpr",) * 5
        meta = (4, 1, 81920, 1, 1, 1)
    if (
        tuple(op.src.signature.values()) != prefix + tail
        or tuple(op.packed_metadata) != meta
    ):
        return False
    expect = {(i,): v for i, v in enumerate(fixed, len(prefix)) if v is not None}
    return op.src.constants == expect


def pack(t, key):
    if (
        t.n > 256
        or t.n <= 0
        or t.params.nk <= t.nw
        or t.nw < 1
        or t.nw > 32768
        or key[0] * 256 >= 2**31
        or t.params.stream not in (t.stream, None)
        or (t.masked and len(t.launch) != 1)
        or (not t.masked and len(t.launch) != 2)
    ):
        return
    if not compatible() or t.first is not None:
        return
    op = getattr(t.decode, "_compiled", None)
    if op is None:
        return
    if not eligible(
        op, "decode", (1 if t.nw == 1 else None, None, 256, key[1], 8, 0, 1)
    ):
        return
    if t.masked and not getattr(t.scan, "_compiled", None):
        return
    if t.masked and not eligible(
        t.scan._compiled, "scan", (1 if t.n == 1 else None, 16, 640, 16, 32, True)
    ):
        return
    call = init()
    if call is None:
        return
    rt, run, args = t.launch[0]
    extra = t.launch[1][2] if not t.masked else (None, t.ext)
    j = Work(
        ct.cast(run, P),
        ct.addressof(t.params),
        op.function,
        args[0],
        extra[0],
        t.scan._compiled.function if t.masked else None,
        t.wi.data_ptr(),
        t.dst.data_ptr(),
        t.counter.data_ptr() if t.masked else None,
        t.nw,
        key[0] * 256,
        args[1],
        extra[1],
        2048,
        81920,
        int(t.nw == 1),
        int(t.n == 1 and t.masked),
    )
    t.bundle = (call, ct.pointer(j), rt, key, t.scan, t.decode)
    t.job = j


def linked(kernel, n, stream):
    fn = bind(kernel, n, stream)
    if compatible() and getattr(fn, "__name__", "") == "start":
        fn._compiled = kernel
    return fn


def eligible_hooks():
    rt = knobs.runtime
    return free(rt.launch_enter_hook) and free(rt.launch_exit_hook)


class Burst(Quick):
    bundle = None
    bundled = 0
    plain = clone(Tight.issue, _v4=dec, _scan=scan, bind=linked)
    tail = clone(Tight.issue, _v4=dec, _scan=guard, bind=linked)

    def issue(self, sw, q, s, prebind):
        n = self.n
        m = self.physical
        if (
            sw is not None
            and prebind
            and self.bundle is not None
            and self.first is None
        ):
            call, packet, rt, key, old_scan, old_decode = self.bundle
            if (
                key == (sw.shape[0], sw.stride(0))
                and self.scan is old_scan
                and self.decode is old_decode
                and eligible_hooks()
            ):
                y = (
                    q.new_empty(self.shape)
                    if n == m
                    else (
                        q.new_empty((m, 64, 512))
                        if self.masked
                        else output_buffer(q, n, m)
                    )
                )
                result = call(
                    packet, sw.data_ptr(), q.data_ptr(), s.data_ptr(), y.data_ptr()
                )
                if result == -999:
                    raise ValueError("stale P11 descriptor")
                if result:
                    mla31._check(rt, result)
                self.bundled += 1
                return y
        full = n == m
        if not full:
            if self.masked and prebind:
                self.first = q.new_empty((m, 64, 512))
            else:
                self.first = output_buffer(q, n, m)
        fn = self.tail if not full and self.masked and prebind else self.plain
        out = fn(sw, q, s, prebind)
        if (
            sw is not None
            and prebind
            and self.decode is not None
            and eligible_hooks()
            and (self.bundle is None or self.bundle[3] != self.decode_layout)
        ):
            self.bundle = None
            pack(self, self.decode_layout)
        return out


large = reader(False)


def bands(b, q, s, v, plan, nc, stream, mask):
    if len(q) <= 256:
        return wider(b, q, s, v, plan, nc, stream, mask)
    return large(b, q, s, v, plan, nc, stream, mask)


def burst(b, q, s, v, plan, nc, stream, mask):
    n = q.shape[0]
    if n > 256:
        return large(b, q, s, v, plan, nc, stream, mask)
    if b.r != 2 or host() is None:
        return wider(b, q, s, v, plan, nc, stream, mask)
    m = getattr(b, "physical", n)
    if not n <= m <= n + 8:
        return wider(b, q, s, v, plan, nc, stream, mask)
    op = Burst(b, q, s, v, plan, nc, stream, mask)
    op.physical = m
    if op.masked:
        op.ext += 32 * (m - n)
    return op


fast = make(paired, burst)
stable = make(paired, bands)
