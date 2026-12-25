"""P11: validate all launcher tensor arguments together. The bounded
specialization table only holds compiled code, non-tensor arguments, and
per-argument scalar type/alignment. All addresses are read anew per call.
"""

from .pd_ksealed31 import (
    SUBMIT,
    clone,
    Work,
    SOURCE as v1,
    original,
    discover,
    old_frame,
    checked,
    Quick,
    improved as old_improved,
    direct as old_direct,
    make as old_make,
    Bank,
    paired,
    wider,
    guard as oldguard,
    Inline as First,
    valid as old_valid,
    collect as old_collect,
    packet as old_packet,
    lru_cache,
    current,
)
from .pd_shortbind31 import (
    Binding,
    compatible,
    bind,
    knobs,
    free,
    dec as olddec,
    scan as oldscan,
)
from .pd_kmap31 import _one as one, _prepare as prepare, _source as source
from .pd_kbank31 import linked
from .pd_ktail31 import WindowLaunch as choose_window, TailWindow
from .pd_shortplan31 import Win
from .pd_khead31 import window as large_window
from .pd_kzero31 import setup
from .pd_kserve31 import select as original_select
from .pd_kpacket31 import linked as launch

CHECK = r"""

static PyObject* short_seat(PyObject*,PyObject*const*a,Py_ssize_t argc) {
    try{
        if(argc!=10)throw std::invalid_argument("invalid short seat arguments");
        for(int i=0;i<6;i++)if(!THPVariable_CheckExact(a[i]))Py_RETURN_NONE;
        const auto &q=THPVariable_Unpack(a[0]), &s=THPVariable_Unpack(a[1]),
                   &v=THPVariable_Unpack(a[2]), &wi=THPVariable_Unpack(a[3]),
                   &ix=THPVariable_Unpack(a[4]), &l=THPVariable_Unpack(a[5]);
        auto nc=integer(a[6]), pitch=integer(a[7]), n=q.size(0);
        auto stream=integer(a[8]), mode=integer(a[9]);
        if(n<1||n>256||nc<0||nc>1048576||(pitch!=128&&pitch!=640)||mode!=(pitch==640)||
            !q.is_cuda()||q.scalar_type()!=at::kBFloat16||q.dim()!=4||q.size(1)!=1||
            q.size(2)!=64||q.size(3)!=512||s.dim()!=1||s.size(0)!=64||s.scalar_type()!=at::kFloat||
            v.scalar_type()!=at::kBFloat16||v.dim()!=3||v.size(1)!=1||v.size(2)!=512||
            v.size(0)<1||v.size(0)>1048576||wi.dim()!=1||wi.size(0)<1||wi.size(0)!=v.size(0)-nc||
            ix.dim()!=3||ix.size(0)!=n||ix.size(1)!=1||ix.size(2)!=pitch||l.dim()!=1||l.size(0)!=n)
            throw std::invalid_argument("invalid short seat shape");
        for(int i=0;i<6;i++){
            auto& t=THPVariable_Unpack(a[i]);
            if(!t.defined()||t.device()!=q.device()||t.layout()!=at::kStrided||!t.is_contiguous()||
               (i>=3&&t.scalar_type()!=at::kInt)||(i!=3&&(addr(t)&15)))
                throw std::invalid_argument("invalid short seat, index or length layout");
        }
        if(l.storage().nbytes()<size_t(4*l.storage_offset()+8192))
            throw std::invalid_argument("invalid short length padding");
        auto stats=at::empty({2,n,64},q.options().dtype(at::kFloat));
        const T out[]={v.narrow(0,nc,v.size(0)-nc),stats.select(0,0),stats.select(0,1)};
        Params p{};
        p.n=n;p.nk=v.size(0);p.h=64;p.hk=1;p.d=p.v=512;p.k=pitch;
        constexpr double scale=0.044194173824159220275052772631553;
        p.scale=scale;p.scale2=scale*1.4426950408889634074;
        p.kv=(Ptr)addr(v);p.ix=(Ptr)addr(ix);p.hint=p.lens=(Ptr)addr(l);
        p.mx=(Ptr)addr(out[1]);p.lse=(Ptr)addr(out[2]);p.stream=(Ptr)stream;
        p.qr=p.outr=mode?-1:32768;
        p.qh=p.kr=p.kh=p.outh=mode?-1:512;
        p.ir=p.ih=mode?-1:128;
        auto* result=PyTuple_New(4);
        if(!result)return nullptr;
        for(int i=0;i<4;i++){
            auto* obj=i==3?PyBytes_FromStringAndSize((const char*)&p,sizeof(p)):THPVariable_Wrap(out[i]);
            if(!obj){Py_DECREF(result);return nullptr;}
            PyTuple_SET_ITEM(result,i,obj);
        }
        return result;
    }catch(const std::exception&e){
        if(!PyErr_Occurred())PyErr_SetString(PyExc_ValueError,e.what());
        return nullptr;
    }
}

static PyObject* inputs_short(PyObject*,PyObject*const*a,Py_ssize_t argc) {
    try{
        if(argc!=3||!PyTuple_CheckExact(a[0]))throw std::invalid_argument("invalid launch arguments");
        const int64_t p=integer(a[1]), extra=integer(a[2]);
        const auto n=PyTuple_GET_SIZE(a[0]);
        if(p<1||p>19||n<p||extra>=n||(extra>=0&&extra<p)||extra< -1)
            throw std::invalid_argument("invalid launch argument count");
        const auto len=p+(extra>=0);
        uintptr_t addr_now[20];
        char key[40];
        int dev=-1;
        for(int i=0;i<len;i++){
            auto* obj=PyTuple_GET_ITEM(a[0],i<p?i:extra);
            if(!THPVariable_CheckExact(obj))Py_RETURN_NONE;
            const T& t=THPVariable_Unpack(obj);
            if(!t.defined()||!t.is_cuda()||t.layout()!=at::kStrided)Py_RETURN_NONE;
            if(i==0)dev=t.get_device();
            if(t.get_device()!=dev)throw std::invalid_argument("mixed devices in prefill");
            addr_now[i]=addr(t);
            if(!addr_now[i])Py_RETURN_NONE;
            key[2*i]=static_cast<char>(t.scalar_type());
            key[2*i+1]=addr_now[i]&15;
        }
        auto *ptrs=PyTuple_New(extra<0?p:0);
        if(!ptrs)return nullptr;
        if(extra<0)for(int i=0;i<p;i++){
            auto *a=PyLong_FromUnsignedLongLong(addr_now[i]);
            if(!a){Py_DECREF(ptrs);return nullptr;}
            PyTuple_SET_ITEM(ptrs,i,a);
        }
        return Py_BuildValue("(iy#N)",dev,key,Py_ssize_t(2*len),ptrs);
    }catch(const std::exception&e){
        if(!PyErr_Occurred())PyErr_SetString(PyExc_ValueError,e.what());
        return nullptr;
    }
}
"""
SOURCE = ("#define PY_SSIZE_T_CLEAN\n" + v1).replace(
    'static PyMethodDef methods[]={{"capture"',
    CHECK
    + '''static PyMethodDef methods[]={{"seat",reinterpret_cast<PyCFunction>(short_seat),METH_FASTCALL,nullptr},
    {"inputs",reinterpret_cast<PyCFunction>(inputs_short),METH_FASTCALL,nullptr},
    {"capture"''',
)
assert "inputs_short" in SOURCE
backend = lru_cache(None)(clone(original.__wrapped__, SOURCE=SOURCE))
host = lru_cache(None)(clone(discover.__wrapped__, backend=backend))


class Group(Binding):
    def __init__(self, base):
        super().__init__(base.op, base.p, base.extra)

    def __getitem__(self, grid):
        def submit(*args, **kw):
            rt = knobs.runtime
            if (
                not compatible()
                or not free(rt.launch_enter_hook)
                or not free(rt.launch_exit_hook)
                or len(grid) != 1
                or not isinstance(grid[0], int)
                or host() is None
            ):
                return self.op[grid](*args, **kw)
            p = self.p
            extra = self.extra
            data = host().inputs(args, p, extra)
            if data is None:
                return self.op[grid](*args, **kw)
            dev, items, ptrs = data
            scalars = args[p:] if extra < 0 else args[p:extra] + args[extra + 1 :]
            key = (dev, grid, scalars, tuple(kw.items()), items)
            pair = self.codes.get(key)
            if pair is not None:
                obj, start = pair
                if extra < 0:
                    start(*ptrs, *scalars, stream=current(dev))
                else:
                    start(*args, stream=current(dev))
                self.hits += 1
                return obj
            obj = self.op[grid](*args, **kw)
            driver = obj.run
            if (
                type(driver).__name__ == "MacaLauncher"
                and hasattr(driver, "launch")
                and not getattr(driver, "global_scratch_size", 1)
                and not getattr(driver, "profile_scratch_size", 1)
            ):
                if len(self.codes) >= 192:
                    self.codes.clear()
                self.codes[key] = (obj, bind(obj, grid[0], current(dev)))
            return obj

        return submit


dec, scan, guard = Group(olddec), Group(oldscan), Group(oldguard)
prepack, decode, multi = Group(source), Group(one), Group(prepare)
frame = clone(old_frame, host=host, _one=decode, _prepare=multi)


class Wrapped(Bank):
    __init__ = clone(Bank.__init__, host=host)


def checked_host():
    return host().check


ordinary = clone(checked, backend=checked_host, Reused=Quick)
improved = clone(old_improved, ordinary=ordinary, host=host)
direct = clone(old_direct, improved=improved, ordinary=ordinary, host=host)
valid = clone(old_valid, host=host)
collect = clone(old_collect, init=valid)
packet = clone(old_packet, collect=collect, host=host)

from .pd_shortplan31 import (
    seat as original_seat,
    Quick as Basic,
    load,
    row,
    PackedWords,
    mla31,
    ct,
)
from .pd_ktail31 import Quick as choose_quick, TailQuick
from .pd_kv431 import wider as large_read


def seat(op, q, s, v, wi, plan, nc, stream, pitch):
    n = q.shape[0]
    if not (0 < n <= 256 and plan is not None and len(plan.slabs) == 1):
        return False
    a, j, r, w, ix, l, words, src = plan.slabs[0]
    if src is not None or a or j != n or r != n or w == pitch:
        return False
    mode = int(pitch == 640)
    if (
        host() is None
        or (mode and not (type(words) is PackedWords and not w and words == [-1] * 8))
        or (not mode and not (words is None and w == -128 and pitch == 128))
    ):
        return original_seat(op, q, s, v, wi, plan, nc, stream, pitch)
    views = host().seat(q, s, v, wi, ix, l, nc, pitch, stream, mode)
    if views is None:
        return original_seat(op, q, s, v, wi, plan, nc, stream, pitch)
    op.dst, op.mx, op.lse, packed = views
    op.v, op.wi, op.plan = v, wi, plan
    op.nw, op.n = wi.shape[0], n
    op.stream = stream
    op.shape = (n, 64, 512)
    op.ext = (n + 15) // 16
    op.scan = op.decode = op.decode_layout = None
    op.ix, op.l, op.counter = ix, l, plan.counter
    op.masked = True
    op.first = None
    p = op.params = mla31.Params.from_buffer_copy(packed)
    op.sized = ct.c_size_t(ct.sizeof(p))
    op.extra = (mla31.PTR * 5)(1, ct.addressof(p), 2, ct.addressof(op.sized), None)
    rt, _, fn = load(q.device.index, words.tag) if mode else row(q.device.index, 4)
    op.launch = [
        (
            rt,
            rt.mcModuleLaunchKernel,
            (fn, min(n, 28), 1, 1, 512, 1, 1, 131072, stream, None, op.extra),
        )
    ]
    return True


qinit = clone(Basic.__init__, seat=seat)
winit = clone(Win.__init__, seat=seat)


class NormalReader(Basic):
    __init__ = qinit
    issue = clone(Basic.issue, _v4=dec, _scan=scan)


class EndReader(TailQuick):
    __init__ = qinit
    withzero = clone(Basic.issue, _v4=dec, _scan=guard)

    def issue(self, sw, q, s, prebind):
        if self.masked and prebind:
            self.first = q.new_empty((self.physical, 64, 512))
            return self.withzero(sw, q, s, prebind)
        return super().issue(sw, q, s, prebind)


basic_read = setup(clone(choose_quick, BaseQuick=NormalReader, TailQuick=EndReader))
wider = clone(large_read, Quick=basic_read)


class Inline(First):
    __init__ = qinit
    plain = clone(First.plain, _v4=dec, _scan=scan, bind=launch)
    tail = clone(First.tail, _v4=dec, _scan=guard, bind=launch)
    issue = clone(First.issue, packet=packet)


class Normal(Win):
    __init__ = winit
    issue = clone(Win.issue, _v4=dec, _scan=scan)


class Tail(TailWindow):
    __init__ = winit
    withzero = clone(Win.issue, _v4=dec, _scan=guard)

    def issue(self, sw, q, s, prebind):
        if self.masked and prebind:
            self.first = q.new_empty((self.physical, 64, 512))
            return self.withzero(sw, q, s, prebind)
        return super().issue(sw, q, s, prebind)


new_window = setup(clone(choose_window, BaseWin=Normal, TailWindow=Tail))
window = clone(large_window, WindowLaunch=new_window)

make = clone(
    old_make,
    host=host,
    Wrapped=Wrapped,
    direct=direct,
    frame=frame,
    linked=clone(linked, _source=prepack),
    window=window,
)
select = clone(original_select, host=host, Inline=Inline, make=make, wider=wider)
fast = select(0.08, True)
