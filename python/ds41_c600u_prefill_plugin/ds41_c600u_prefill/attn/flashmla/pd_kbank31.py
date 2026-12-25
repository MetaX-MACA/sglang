"""Private tensor arena and host flag inspection for small CP8 slabs.
No value, tensor or pointer is kept by the extension after returning.
All operators are eager and have the usual framework stream semantics.
"""

from typing import TYPE_CHECKING, Any

# Kernel factories bind these globals when cloning the template functions.
if TYPE_CHECKING:
    Prepared: Any = ...

from .pd_kmeta31 import (
    SOURCE as ORIGINAL,
    compatible,
    Path,
    lru_cache,
    torch,
    sysconfig,
    tempfile,
    subprocess,
    importlib,
    direct as checked,
)
from .pd_kblend31 import (
    host as discover,
    Quick,
    direct as choose,
    window,
    compact,
    plain,
    clone,
    _dispatcher,
    guard,
)
from .pd_ktail31 import Local, held as eligible, current
from .pd_nimble31 import CAP, NW
from .pd_kmap31 import _source, BF, FP
from .pd_shortplan31 import RowsPlan, PackedWords
from itertools import accumulate

MORE = r"""
static PyObject* scratch(PyObject*,PyObject*const*a,Py_ssize_t argc) {
    try {
        if(argc!=4 || !THPVariable_CheckExact(a[0])) throw std::invalid_argument("invalid scratch reference");
        const auto n=integer(a[1]), nc=integer(a[2]), nw=integer(a[3]);
        const auto& t=THPVariable_Unpack(a[0]);
        if(!t.is_cuda()||t.scalar_type()!=at::kBFloat16||t.dim()!=4||t.size(0)!=n||
           n<1||n>256||nc<0||nc>65536||nw<1||nw>32768)
            throw std::invalid_argument("short scratch shape");
        const auto opts=t.options().dtype(at::kInt);
        // Within each per-call arena all intervals are non-overlapping.
        // _pack_at publishes every active count before inspection.
        // Unread length padding is fixed to the maximum permitted value.
        auto sizes=at::full({4096+n},640,opts);
        const auto f=n+(nc+255)/256, h=n+(nc+7)/8;
        int64_t off=0;
        auto storage=at::empty({640*n+nc+f+h+3*4},opts);
        auto slice=[&](int64_t size) {
            auto view=storage.narrow(0,off,size);
            off+=(size+3)&~int64_t(3);
            return view;
        };
        auto ix=slice(640*n).view({n,640});
        auto ids=slice(nc), flags=slice(f), stat=slice(h);
        auto v=at::empty({(nc+nw+511)/512*512,1,512},t.options()).narrow(0,0,nc+nw);
        const T items[]={ix,sizes.narrow(0,4096,n),ids,flags,v,sizes.narrow(0,0,4096),stat};
        auto result=PyTuple_New(7);
        if(!result)return nullptr;
        for(int j=0;j<7;j++){
            auto y=THPVariable_Wrap(items[j]);
            if(!y){Py_DECREF(result);return nullptr;}
            PyTuple_SET_ITEM(result,j,y);
        }
        return result;
    }catch(const std::exception&e){
        if(!PyErr_Occurred())PyErr_SetString(PyExc_RuntimeError,e.what());
        return nullptr;
    }
}

static PyObject* inspect_rows(PyObject*,PyObject*const*a,Py_ssize_t argc) {
    try {
        if(argc!=3||!THPVariable_CheckExact(a[0]))throw std::invalid_argument("bad CPU flags");
        const auto& t=THPVariable_Unpack(a[0]);
        const auto n=integer(a[1]),g=integer(a[2]);
        if(n<1||n>160||g<0||g>8192||!t.device().is_cpu()||t.scalar_type()!=at::kInt||
           t.dim()!=1||t.size(0)!=n+g||!t.is_contiguous())throw std::invalid_argument("bad CPU flag shape");
        auto z=t.const_data_ptr<int32_t>();
        int useful=0,pad=0,high=0,low=640;
        for(int j=0;j<n;j++){
            if(z[j]<=0||z[j]>2048)throw std::invalid_argument("invalid compressed position, window or physical page");
            useful+=z[j];
            high=std::max(high,z[j]);
            low=std::min(low,z[j]);
        }
        for(int j=n;j<n+g;j++)if(z[j]!=0)throw std::invalid_argument("invalid compressed position, window or physical page");
        if(high>640||low==640)return Py_BuildValue("(iiiO)",high,useful,0,Py_None);
        for(int j=0;j<n;j++){
            const auto c=z[j];
            pad+=c<=128?128:high<=192?192:c<=256?256:c<=320?320:c<=448?448:c<=512?512:640;
        }
        return Py_BuildValue("(iiiN)",high,useful,pad,PyBytes_FromStringAndSize((const char*)z,n*4));
    }catch(const std::exception&e){
        if(!PyErr_Occurred())PyErr_SetString(PyExc_ValueError,e.what());
        return nullptr;
    }
}

"""
SOURCE = (
    (
        r"""
#include <ATen/ops/empty.h>
#include <ATen/ops/full.h>
#include <cstring>

"""
        + ORIGINAL
    )
    .replace("_p10meta", "_p10bank")
    .replace(
        'static PyMethodDef methods[]={{"check"',
        MORE
        + '''static PyMethodDef methods[]={{"scratch",reinterpret_cast<PyCFunction>(scratch),METH_FASTCALL,nullptr},
    {"inspect_rows",reinterpret_cast<PyCFunction>(inspect_rows),METH_FASTCALL,nullptr},
    {"check"''',
    )
)


@lru_cache(None)
def backend():
    if not compatible() or not torch.compiled_with_cxx11_abi():
        raise RuntimeError("unexpected torch ABI")
    root = Path(torch.__file__).resolve().parent
    lib = root / "lib"
    with tempfile.TemporaryDirectory(prefix="p10meta-") as d:
        p = Path(d) / "meta.cpp"
        p.write_text(SOURCE)
        o = Path(d) / ("_p10bank" + sysconfig.get_config_var("EXT_SUFFIX"))
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O2",
                "-g0",
                "-fPIC",
                "-shared",
                "-fvisibility=hidden",
                "-DUSE_MACA",
                "-D_GLIBCXX_USE_CXX11_ABI=1",
                "-I" + str(root / "include"),
                "-I" + sysconfig.get_path("include"),
                str(p),
                "-o",
                str(o),
                "-L" + str(lib),
                "-Wl,-rpath," + str(lib),
                "-ltorch_python",
                "-ltorch_cpu",
                "-lc10",
            ],
            check=True,
        )
        spec = importlib.util.spec_from_file_location("_p10bank", str(o))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


host = lru_cache(None)(clone(discover.__wrapped__, backend=backend))


def test():
    return host().check


direct = clone(choose, native=clone(checked, backend=test, Reused=Quick), host=host)


class Bank(Local):
    def __init__(self, b, args, starts, core, choice, align, policy):
        c = b.forward_metadata.sparse_prefill_cache
        if (
            len(args[0]) > 256
            or not hasattr(c, "_p_offsets")
            or c._p_offsets[args[2]][0] > 65536
            or policy(c, args, starts) != "whole"
            or host() is None
        ):
            return super().__init__(b, args, starts, core, choice, align, policy)
        self.begin = args
        self.verified = None
        from sglang.srt.layers.attention.deepseek_v4_backend import KVLayout

        c = self.cache = b.forward_metadata.sparse_prefill_cache
        proof = b.verified
        if not (
            proof[0] is c
            and proof[1] is c.swa_token_ids
            and proof[2] == tuple(starts)
            and len(starts) == c.num_reqs + 1
            and starts[-1] == len(args[0])
            and starts[0] == 0
            and 0 < len(c.swa_token_ids) <= NW
            and c.num_reqs == len(c.seq_lens_cpu)
            and c.seq_lens.shape == (c.num_reqs,)
            and c.query_start_loc.shape == (c.num_reqs + 1,)
            and eligible(b, args)
            and choice in ("auto", "panel", "runs", "single")
            and align == 1
        ):
            raise ValueError("invalid or expired local proof")
        self.v4 = KVLayout.V4
        self.b = b
        self.choice = choice
        self.align = align
        self.starts = starts
        self.pick = policy(c, args, starts)
        if self.pick not in ("whole", "direct", "compact"):
            raise ValueError("unknown access route")
        self.unique = self.pick == "compact"
        self.cls = core
        q, k, r, fb, p, m, s = args
        # Live.check reads only the pool identity. The query is never held.
        self.args = (None, None, None, None, p, None, None)
        self.r = r
        self.ps = 256 // r
        self.n = len(q)
        self.dev = q.device
        self.stream = current(q.device.index)
        self.wi = c.swa_token_ids
        self.nw = len(self.wi)
        self.entries = []
        self.state = self.rawref = self.saved = self.v = None
        self.mode = "live"
        self.last = "empty"
        self.gathers = self.hits = 0
        pools = self.check(args)
        if pools is None:
            raise ValueError("invalid KV or indices")
        sw, ex, raw, table = pools
        self.begin = None
        self.spec = (len(sw), len(ex))
        slots = len(ex) * self.ps
        if not 0 < slots <= CAP * 64 or len(sw) != proof[3]:
            raise ValueError("KV pool size changed")
        self.ready = True
        self.maps = {}
        self.prepared = self.last_layout = self.page_key = None
        self.special = self.holes = 0
        self.nc, self.base = c._p_offsets[r]
        if self.nc + self.nw > CAP:
            raise ValueError("oversize history")
        (
            self.combined,
            self.lens,
            self.ids,
            self.flags,
            self.v,
            self.counts,
            self.short_flags,
        ) = host().scratch(q, self.n, self.nc, self.nw)
        self.short_arena = True


class Planned(RowsPlan):
    def __init__(self, ix, lengths, counts, core, choice):
        if type(counts) is not tuple:
            return super().__init__(ix, lengths, counts, core, choice)
        high, self.useful, self.padded, self.signature = counts
        self.n, self.w = ix.shape
        if (
            self.w != 640
            or len(self.signature) != 4 * self.n
            or self.n > 160
            or choice != "panel"
        ):
            raise ValueError("invalid host row analysis")
        self.ix, self.lengths = ix, lengths
        self.core = core
        self.dev = ix.device
        self.repairs = 0
        self.grouped = False
        tag = (
            "mini"
            if high <= 192
            else ("slim" if high <= 256 else ("mid" if high <= 448 else "row6"))
        )
        words = PackedWords(tag, [-1] * 8, high)
        self.kind = tag
        self.counter = torch.zeros(1, device=self.dev, dtype=torch.int32)
        self.slabs = [
            (0, self.n, self.n, 0, ix[:, None], lengths[: self.n], words, None)
        ]


def linked(self, sw, ex, raw, table):
    # The bank has checked the V4 dtype, dimensions, stream, slots and
    # strides. Only the private disjoint scratch is a valid destination.
    self.pending = None
    if self.pick != "whole" or self.n > self.limit or self.nc > self.ceiling:
        return self.overlap(sw, ex, raw, table)
    e, s = ex.stride(0), sw.stride(0)
    if (e | s | sw.data_ptr() | ex.data_ptr() | self.v.data_ptr()) % 16:
        return self.ordinary(sw, ex, raw, table)
    if self.v.untyped_storage().data_ptr() in (
        sw.untyped_storage().data_ptr(),
        ex.untyped_storage().data_ptr(),
    ):
        raise ValueError("cache aliases attention scratch")
    c, n, nc = self.cache, self.n, self.nc
    self.maps.clear()
    b = self.tile
    groups = (nc + b - 1) // b
    jobs = n + groups + (self.nw + b - 1) // b
    if not hasattr(self, "short_flags"):
        self.short_flags = torch.empty(n + groups, device=self.dev, dtype=torch.int32)
    _source[(jobs,)](
        table,
        raw,
        c.c0_combined_indices,
        c.c0_combined_lens,
        c.query_start_loc,
        self.base,
        c.query_pos,
        c.seq_lens,
        self.combined,
        self.counts,
        self.short_flags,
        ex.view(FP),
        ex,
        ex.view(BF),
        sw.view(FP),
        sw,
        sw.view(BF),
        self.wi,
        self.v,
        c.num_reqs,
        n,
        self.nw,
        nc,
        table.stride(0),
        table.shape[1],
        ex.shape[0],
        sw.shape[0],
        self.r,
        self.ps,
        c.num_reqs.bit_length(),
        e,
        s,
        b,
        num_warps=self.warps,
    )

    if getattr(self, "short_arena", False) and n <= 160 and self.choice == "panel":
        stats = host().inspect_rows(self.short_flags.cpu(), n, groups)
        if stats[0] > 640:
            self.page_key = None
            self.unusual = getattr(self, "unusual", 0) + 1
            return self.ordinary(sw, ex, raw, table)
        if stats[-1] is not None:
            if self.prepared is None or self.prepared.signature != stats[-1]:
                self.prepared = Prepared(
                    self.combined, self.counts, stats, self.cls, self.choice
                )
            self.maps[0] = self.prepared
    else:
        status = self.short_flags.cpu().numpy()
        counts = status[:n]
        high = int(counts.max())
        if high > 2048 or (groups and status[n:].max() != 0):
            raise ValueError("invalid compressed position, window or physical page")
        if high > 640:
            self.page_key = None
            self.unusual = getattr(self, "unusual", 0) + 1
            return self.ordinary(sw, ex, raw, table)
        if counts.min() < 640:
            if self.prepared is None or self.prepared.signature != counts.tobytes():
                self.prepared = Prepared(
                    self.combined, self.counts, counts, self.cls, self.choice
                )
            self.maps[0] = self.prepared
    self.linked = getattr(self, "linked", 0) + 1
    self.special += 1
    self.entries.append((0, n, nc, int(bool(self.maps)), self.v))
    return True


def make(which, work=linked, plan=Planned):
    return clone(
        _dispatcher,
        Local=which,
        RowsPlan=plan,
        Quick=Quick,
        direct=direct,
        compact=clone(compact, WindowLaunch=window),
        linked=work,
    )()


from .pd_kmap31 import linked as standard

fast = make(Bank)
arena = make(Bank, standard, RowsPlan)
