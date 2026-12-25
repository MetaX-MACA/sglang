"""P12 candidate. A validated packet may be issued on source layers
after the checked coalesced metadata kernel has populated both the
window and selected history. It can only skip the already-completed
window read. No address from a previous forward is used.
"""

from . import pd_kwide31 as w
from . import pd_kjoint31 as j
from . import pd_kwarm31 as r
from .pd_ksealed31 import eligible_hooks
from .pd_klink31 import bound, decoded
from .pd_kpacket31 import pack
from .pd_kv431 import torch
from functools import lru_cache

clone = j.clone

# Reuse the exact main kernel and numerical checker launch ABI.
tail = w.SOURCE.split("    size_t bytes=sizeof(p);", 1)[1].split(
    "    return rc;\n}", 1
)[0]
assert (
    "j->main" in tail
    and "j->guard" in tail
    and "j->scan" in tail
    and "j->swa" not in tail
)
add = (
    r"""
static int source_kernel(const Work *j,Ptr q,Ptr sink,Ptr out) {
    Params p=*j->p;
    if(!j->submit||!j->main||!p.hint||!p.kv||!p.ix||!p.mx||!p.lse||
       !q||!sink||!out||((uintptr_t)q|(uintptr_t)sink|(uintptr_t)out)%16||
       p.n<1||p.n>256||p.k!=640||p.nk<=j->nw||p.h!=64||p.d!=512||
       (j->scan?(!j->count||!p.lens||j->guard):(!j->guard||p.lens)))return -998;
    p.q=q; p.sink=sink; p.out=out;
    int rc,i;
    Ptr scratch=0;
    size_t bytes=sizeof(p);"""
    + tail
    + r"""    return rc;
}
static PyObject* source_checked(PyObject*,PyObject*const*a,Py_ssize_t count){
    try{
        if(count!=7||!PyCapsule_IsValid(a[6],short_id))
            throw std::invalid_argument("source packet");
        if(!THPVariable_CheckExact(a[0])||!THPVariable_CheckExact(a[1]))Py_RETURN_NONE;
        const T& q=THPVariable_Unpack(a[0]);
        const T& s=THPVariable_Unpack(a[1]);
        const auto id=integer(a[2]),n=integer(a[3]),physical=integer(a[4]),stream=integer(a[5]);
        auto* cap=static_cast<const ShortPacket*>(PyCapsule_GetPointer(a[6],short_id));
        if(!cap||cap->device!=id||!q.defined()||!s.defined()||!q.is_cuda()||!s.is_cuda()||
            q.get_device()!=id||s.get_device()!=id||q.layout()!=at::kStrided||s.layout()!=at::kStrided||
            q.scalar_type()!=at::kBFloat16||q.dim()!=4||q.size(1)!=1||q.size(2)!=64||q.size(3)!=512||
            q.size(0)!=n||!q.is_contiguous()||addr(q)%16||s.scalar_type()!=at::kFloat||
            s.dim()!=1||s.size(0)!=64||!s.is_contiguous()||addr(s)%16)Py_RETURN_NONE;
        const Work& j=cap->w;
        if(!j.p||n!=j.p->n||physical<n||physical>n+8||n>256||n<=0||physical>2048||
           j.p->stream!=(Ptr)stream||j.grid!=std::min<int64_t>(n,28)||
           (j.scan?j.tail!=(n+15)/16+(physical-n)*32:n!=physical))Py_RETURN_NONE;
        auto out=at::empty({physical,64,512},q.options());
        int rc=source_kernel(&j,(Ptr)addr(q),(Ptr)addr(s),out.mutable_data_ptr());
        if(rc){
            PyErr_Format(PyExc_RuntimeError,"checked source returned %d",rc);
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
needle = 'static PyMethodDef methods[]={{"seat"'
assert w.SOURCE.count(needle) == 1
SOURCE = w.SOURCE.replace("P12.CheckedReader.V1", "P12.CheckedSource.V1").replace(
    needle,
    add
    + '''static PyMethodDef methods[]={{"source",reinterpret_cast<PyCFunction>(source_checked),METH_FASTCALL,nullptr},
    {"seat"''',
)
backend = lru_cache(None)(clone(j.original.__wrapped__, SOURCE=SOURCE))
host = lru_cache(None)(clone(j.discover.__wrapped__, backend=backend))
valid = clone(j.old_valid, host=host)
collect = clone(pack, init=valid)
packet = clone(w.packet, host=host, collect=collect)


class Inline(j.Inline):
    wrapped = clone(j.Inline.issue, packet=packet)
    issued = 0

    def issue(self, sw, q, s, prebind):
        d = self.native
        if (
            sw is None
            and d is not None
            and prebind
            and self.first is None
            and self.scan is d[3]
            and self.decode is d[4]
            and eligible_hooks()
            and not torch.cuda.is_current_stream_capturing()
            and torch.cuda.current_device() == self.v.device.index
            and j.current(self.v.device.index) == self.stream
        ):
            y = host().source(
                q, s, self.v.device.index, self.n, self.physical, self.stream, d[1]
            )
            if y is not None:
                self.issued += 1
                return y
        return self.wrapped(sw, q, s, prebind)


def inline(b, q, s, v, spec, nc, stream, mask, cls):
    op = cls(b, q, s, v, spec, nc, stream, mask)
    op.physical = getattr(b, "physical", len(q))
    if op.masked:
        op.ext += 32 * (op.physical - op.n)
    return op


def choose(upper, first, dec, extra):
    # Use the same ordinary masked-reader plan, including assignments
    # and separate terminal code. Only aligned full layers may bypass
    # a physical-tail fill, and only with the checked new descriptor.
    cls = Inline if first else w.Inline

    def wider(b, q, s, v, spec, nc, stream, mask):
        n = len(q)
        m = getattr(b, "physical", n)
        if (
            b.r == 2
            and n <= upper
            and getattr(b, "short_arena", False)
            and (
                (not mask and n == m and n <= 28)
                or (mask and extra and n <= m <= n + 8)
            )
            and (host() if first else w.host()) is not None
        ):
            return inline(b, q, s, v, spec, nc, stream, mask, cls)
        return j.wider(b, q, s, v, spec, nc, stream, mask)

    make = bound if dec else r.make
    if upper > 64:
        make = clone(make, direct=w.direct)
    select = clone(r.select, Inline=cls if extra else j.Inline, wider=wider)
    return clone(
        r.plan,
        make=lambda pair, read: make(decoded if dec else pair, read),
        select=select,
    )(1, 1)


aligned = choose(28, 0, 0, 0)
allshort = choose(160, 1, 0, 1)
main = choose(64, 1, 0, 1)
source = choose(64, 1, 1, 1)
