"""P11 intra-layer launch coalescing. Retain tensor layout, ownership,
stream and hooks checks. The host work descriptor lives as long as its
reader in this forward. All output allocations stay on the caller stream.
"""

import math
import ctypes as ct
from .pd_khead31 import (
    make as model,
    paired,
    wider,
    clone,
    guard,
    checked,
    choose,
    original,
    discover,
    frame as old_frame,
    Bank,
    Quick,
    SOURCE as frame_src,
)
from .pd_kpacket31 import mla31, Burst, eligible_hooks, pack, SUBMIT, lru_cache, Work
from .pd_kmeta31 import torch, U8, current, pad
from .pd_kblend31 import plain

EXT = (
    SUBMIT[SUBMIT.index("typedef void *Ptr;") :].replace(
        "_Static_assert", "static_assert"
    )
    + r"""

// The reader owns this capsule. A local copy of the validated parameters
// replaces the original host pointer. Keep the compiled operations and
// storage references alive even while a diagnostic inspects the capsule.
constexpr char short_id[]="FlashMLA.Prefill.P11.CheckedShort.V1";
struct ShortPacket {
    Work w;
    Params p;
    PyObject *refs;
    int device;
    int64_t stride;
    ~ShortPacket(){Py_XDECREF(refs);}
};
static void drop_packet(PyObject *obj){
    if(PyCapsule_IsValid(obj,short_id))
        delete static_cast<ShortPacket*>(PyCapsule_GetPointer(obj,short_id));
}
static PyObject* capture_short(PyObject*,PyObject*const*a,Py_ssize_t argc){
    try{
        if(argc!=5||!PyBytes_CheckExact(a[0])||PyBytes_GET_SIZE(a[0])!=sizeof(Work)||
           !PyBytes_CheckExact(a[1])||PyBytes_GET_SIZE(a[1])!=sizeof(Params)||
           !PyTuple_CheckExact(a[2])||PyTuple_GET_SIZE(a[2])!=11)
            throw std::invalid_argument("invalid launch metadata");
        Work w;
        Params p;
        std::memcpy(&w,PyBytes_AS_STRING(a[0]),sizeof(w));
        std::memcpy(&p,PyBytes_AS_STRING(a[1]),sizeof(p));
        const auto dev=integer(a[3]),stride=integer(a[4]);
        const int64_t n=p.n;
        if(n<1||n>64||p.nk<=w.nw||w.nw<1||w.nw>32768||p.nk>1048576||
           p.h!=64||p.hk!=1||p.d!=512||p.v!=512||p.k!=640||
           w.grid!=std::min<int64_t>(n,28)||!w.submit||!w.main||!w.swa||
           !w.scan||w.guard||p.lens!=p.hint||p.q||p.out||p.sink||
           w.slots<256||w.slots%256||w.swa_shared!=2048||w.scan_shared!=81920||
           w.one_window!=(w.nw==1)||w.one_scan!=(n==1)||stride<256*584||stride%16)
            throw std::invalid_argument("invalid launch plan");
        const void* ptr[]={w.wi,w.dst,p.kv,p.ix,p.hint,p.mx,p.lse,w.count};
        const int64_t dims[]={w.nw,w.nw*512,p.nk*512,n*640,n,n*64,n*64,1};
        for(int i=0;i<8;i++){
            auto *obj=PyTuple_GET_ITEM(a[2],i);
            if(!THPVariable_CheckExact(obj))Py_RETURN_NONE;
            auto &t=THPVariable_Unpack(obj);
            const auto type=(i==1||i==2)?at::kBFloat16:(i==5||i==6)?at::kFloat:at::kInt;
            if(!t.defined()||!t.is_cuda()||t.get_device()!=dev||!t.is_contiguous()||
               t.scalar_type()!=type||t.numel()!=dims[i]||!ptr[i]||t.const_data_ptr()!=ptr[i])
                throw std::invalid_argument("stale scratch in short packet");
        }
        if(static_cast<char*>(p.kv)+(p.nk-w.nw)*1024!=w.dst)
            throw std::invalid_argument("invalid window start");
        auto *pkt=new ShortPacket{w,p,a[2],static_cast<int>(dev),stride};
        Py_INCREF(pkt->refs);
        pkt->w.p=&pkt->p;
        auto *cap=PyCapsule_New(pkt,short_id,drop_packet);
        if(!cap)delete pkt;
        return cap;
    }catch(const std::exception&e){
        if(!PyErr_Occurred())PyErr_SetString(PyExc_ValueError,e.what());
        return nullptr;
    }
}
static PyObject* issue_layer(PyObject*,PyObject*const*a,Py_ssize_t count){
    try{
        if(count!=13||!PyCapsule_IsValid(a[12],short_id))
            throw std::invalid_argument("short launch descriptor");
        if(!ok(a,12))Py_RETURN_NONE;
        const T& q=THPVariable_Unpack(a[0]);
        const T& s=THPVariable_Unpack(a[1]);
        const T& sw=THPVariable_Unpack(a[2]);
        const auto n=integer(a[8]),physical=integer(a[9]);
        auto* cap=static_cast<const ShortPacket*>(PyCapsule_GetPointer(a[12],short_id));
        if(!cap||cap->device!=q.get_device()||cap->stride!=sw.stride(0))Py_RETURN_NONE;
        const Work& plan=cap->w;
        if(n!=plan.p->n||n>64||physical>n+8||plan.slots!=sw.size(0)*256||
            (plan.scan && plan.tail!=(n+15)/16+(physical-n)*32)||
            (!plan.scan && n!=physical))Py_RETURN_NONE;
        auto out=at::empty({physical,64,512},q.options());
        int rc=issue_short(&plan,(Ptr)addr(sw),(Ptr)addr(q),(Ptr)addr(s),out.mutable_data_ptr());
        if(rc){
            PyErr_Format(PyExc_RuntimeError,"checked P11 launch returned %d",rc);
            return nullptr;
        }
        return THPVariable_Wrap(out);
    }catch(const std::exception&e){
        if(!PyErr_Occurred())PyErr_SetString(PyExc_ValueError,e.what());
        return nullptr;
    }
}

"""
)
SOURCE = frame_src.replace(
    'static PyMethodDef methods[]={{"frame"',
    EXT
    + '''
static PyMethodDef methods[]={{"capture",reinterpret_cast<PyCFunction>(capture_short),METH_FASTCALL,nullptr},
    {"issue",reinterpret_cast<PyCFunction>(issue_layer),METH_FASTCALL,nullptr},
    {"frame"''',
)
assert "issue_layer" in SOURCE
backend = lru_cache(None)(clone(original.__wrapped__, SOURCE=SOURCE))
host = lru_cache(None)(clone(discover.__wrapped__, backend=backend))
frame = clone(old_frame, host=host)


class Wrapped(Bank):
    __init__ = clone(Bank.__init__, host=host)


# Use identical ABI validation and bound Triton metadata as Burst. The
# actual method launch occurs inside issue_layer in the host extension.
def valid():
    assert ct.sizeof(Work) == 104 and Work.nw.offset == 72
    if ct.sizeof(mla31.Params) != 152 or mla31.Params.out.offset != 120:
        return None
    return host().issue


def packet(t, key):
    collect(t, key)
    if t.bundle is not None:
        call, buf, rt, layout, scan, decoder = t.bundle
        refs = (t.wi, t.dst, t.v, t.ix, t.l, t.mx, t.lse, t.counter, rt, scan, decoder)
        handle = host().capture(
            bytes(t.job), bytes(t.params), refs, t.v.device.index, layout[1]
        )
        t.native = (call, handle, layout, scan, decoder) if handle is not None else None
        del t.job
    else:
        t.native = None
    t.bundle = None


collect = clone(pack, init=valid)


class Inline(Burst):
    native = None

    def issue(self, sw, q, s, prebind):
        # Also used by non-direct dispatch for a source gather and when
        # hooks are active. These use the normal checked launcher.
        fn = (
            self.tail
            if self.masked and self.n != self.physical and prebind
            else self.plain
        )
        if self.n != self.physical:
            if self.masked and prebind:
                self.first = q.new_empty((self.physical, 64, 512))
            else:
                from .pd_ktail31 import output_buffer

                self.first = output_buffer(q, self.n, self.physical)
        y = fn(sw, q, s, prebind)
        if (
            sw is not None
            and prebind
            and self.decode is not None
            and eligible_hooks()
            and (self.native is None or self.native[2] != self.decode_layout)
        ):
            packet(self, self.decode_layout)
        return y


def checked_host():
    return host().check


ordinary = clone(checked, backend=checked_host, Reused=Quick)


def improved(x, k, fb, pool, m, sw, ex, q, s, prebind):
    n = x.real
    if x.n != n:
        if not x.small or q.shape[0] != x.n:
            return
    dev = x.dev
    if (
        not 0 < n <= 2048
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
        or torch.cuda.is_current_stream_capturing()
        or torch.cuda.current_device() != dev.index
        or current(dev.index) != x.stream
    ):
        return
    piece = x.pieces[0]
    b = piece.plans.get(2)
    if (
        b is None
        or x.cache.swa_token_ids is not b.wi
        or b.saved is None
        or len(b.entries) != 1
    ):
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
        or pool.get_extra_key_layout(k) != b.v4
        or pool.get_swa_key_layout() != b.v4
        or pool.get_extra_key_page_size(k) != 128
    ):
        return
    a, j, nc, mask, v = b.entries[0]
    plan = b.maps.get(0)
    if a or j != n or (mask and (plan is None or len(plan.slabs) != 1)):
        return
    reader = getattr(b, "reader", None)
    # A checked, non-overlapped source (e.g. sorted slot gather) makes
    # its reader on the first group member. Preserve this transition.
    if reader is None:
        return ordinary(x, k, fb, pool, m, sw, ex, q, s, prebind)
    if (
        reader.n != n
        or reader.plan is not plan
        or reader.v is not v
        or reader.wi is not b.wi
    ):
        raise ValueError("reader plan lifetime changed")
    data = getattr(reader, "native", None)
    y = None
    if data is not None and isinstance(sw, torch.Tensor) and sw.ndim == 2:
        call, desc, key_sw, scan, decoder = data
        if (
            prebind
            and reader.first is None
            and reader.scan is scan
            and reader.decode is decoder
            and (sw.shape[0], sw.stride(0)) == key_sw
            and eligible_hooks()
        ):
            y = call(
                q, s, sw, ex, raw, table, prior, dev.index, n, x.n, b.spec[0], key, desc
            )
            if y is not None:
                reader.bundled += 1
    if y is None:
        if not host().check(
            q, s, sw, ex, raw, table, prior, dev.index, n, x.n, b.spec[0], key
        ):
            return
    sv = sw
    if sv.dtype != U8:
        sv = sv.view(U8)
    x.packed.window = sv
    x.packed.extra = prior
    x.packed.current = k
    if y is None:
        y = reader.issue(sv, q, s, prebind)
    b.saved = (key, k + 1)
    b.hits += 1
    piece.hits += 1
    x.hits += 1
    b.last = piece.last = x.last = b.pick + ("_masked" if mask else "_full") + "_reader"
    x.expected = k + 1
    x.custom_hits = getattr(x, "custom_hits", 0) + 1
    x.fast_hits = getattr(x, "fast_hits", 0) + 1
    return y if n == x.n else pad(y, x.n)


def direct(x, k, fb, pool, m, sw, ex, q, s, prebind):
    if x.small and x.real <= 256 and host() is not None:
        return (improved if x.real <= 64 else ordinary)(
            x, k, fb, pool, m, sw, ex, q, s, prebind
        )
    return plain(x, k, fb, pool, m, sw, ex, q, s, prebind)


make = clone(model, host=host, Wrapped=Wrapped, direct=direct, frame=frame)
