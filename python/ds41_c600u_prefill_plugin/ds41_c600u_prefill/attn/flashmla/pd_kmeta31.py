"""Single host-side check for validated group reads. This translation unit
owns no tensor, reference or launch pointer, and never launches on a GPU.
"""

from pathlib import Path
import importlib.util, subprocess, tempfile, sysconfig, math
from .pd_ktail31 import current, torch, U8, pad
from .pd_kzero31 import (
    Quick as Reused,
    WindowLaunch,
    compact,
    clone,
    _dispatcher,
    guard,
)
from .pd_shortbind31 import compatible
from functools import lru_cache

SOURCE = r"""
#include <torch/csrc/autograd/python_variable.h>
#include <cstdint>
#include <stdexcept>
namespace {
using T = at::Tensor;
static inline int64_t integer(PyObject* p) {
    if (!PyLong_CheckExact(p)) throw std::invalid_argument("expected an integer");
    auto n=PyLong_AsLongLong(p);
    if (PyErr_Occurred()) throw std::overflow_error("integer metadata");
    return n;
}
static inline bool pair_equal(at::IntArrayRef a,PyObject* p) {
    return a.size()==2 && PyTuple_Check(p) && PyTuple_GET_SIZE(p)==2 &&
        a[0]==integer(PyTuple_GET_ITEM(p,0)) && a[1]==integer(PyTuple_GET_ITEM(p,1));
}
static inline uintptr_t addr(const T& t){return reinterpret_cast<uintptr_t>(t.const_data_ptr());}
static inline bool bytes(const T& t) {
    return t.scalar_type()==at::kByte||t.scalar_type()==at::ScalarType::Float8_e4m3fn;
}
static bool ok(PyObject*const*a, Py_ssize_t count){
    if(count!=12)return false;
    for(int i=0;i<7;i++)if(!THPVariable_CheckExact(a[i]))return false;
    const int64_t id=integer(a[7]),n=integer(a[8]),physical=integer(a[9]),rows=integer(a[10]);
    auto* key=a[11];
    if(!PyTuple_CheckExact(key)||PyTuple_GET_SIZE(key)!=8||n<=0||physical<n||physical>2048)return false;
    for(int i=0;i<7;i++){
        const T& t=THPVariable_Unpack(a[i]);
        if(!t.defined()||!t.is_cuda()||t.get_device()!=id||t.layout()!=at::kStrided)return false;
    }
    const T& q=THPVariable_Unpack(a[0]);
    const T& s=THPVariable_Unpack(a[1]);
    const T& sw=THPVariable_Unpack(a[2]);
    const T& ex=THPVariable_Unpack(a[3]);
    const T& raw=THPVariable_Unpack(a[4]);
    const T& table=THPVariable_Unpack(a[5]);
    const T& old=THPVariable_Unpack(a[6]);
    return q.scalar_type()==at::kBFloat16 && q.dim()==4 &&
        q.size(0)==physical&&q.size(1)==1&&q.size(2)==64&&q.size(3)==512&&q.is_contiguous()&&!(addr(q)&15) &&
        s.scalar_type()==at::kFloat && s.dim()==1&&s.size(0)==64 &&s.is_contiguous()&&!(addr(s)&15) &&
        bytes(sw)&&sw.dim()==2&&sw.size(0)==rows&&sw.size(1)>=256*584&&!(sw.size(1)&1) &&
        sw.stride(1)==1 && sw.stride(0)>=sw.size(1)&&!((sw.stride(0)|addr(sw))&15) &&
        bytes(ex)&&ex.dim()==2&&ex.sizes().equals(old.sizes())&&ex.size(0)>0 &&
        ex.size(1)>=128*584&&ex.stride(1)==1&&ex.stride(0)>=ex.size(1)&&
        addr(ex)==(uintptr_t)integer(PyTuple_GET_ITEM(key,1)) && pair_equal(ex.strides(),PyTuple_GET_ITEM(key,2)) &&
        raw.scalar_type()==at::kInt&&raw.dim()==2&&raw.size(0)>=n&&raw.size(1)==512&&raw.is_contiguous()&&
        addr(raw)==(uintptr_t)integer(PyTuple_GET_ITEM(key,3)) &&
        table.scalar_type()==at::kInt&&table.dim()==2&&table.size(0)>=n&&
        addr(table)==(uintptr_t)integer(PyTuple_GET_ITEM(key,4)) &&
        pair_equal(table.strides(),PyTuple_GET_ITEM(key,5))&&pair_equal(table.sizes(),PyTuple_GET_ITEM(key,6));
}
static PyObject* check(PyObject*,PyObject*const*a,Py_ssize_t count) {
    try {return PyBool_FromLong(ok(a,count));}
    catch(const std::exception& e) {
        if(!PyErr_Occurred())PyErr_SetString(PyExc_ValueError,e.what());
        return nullptr;
    }
}
static PyMethodDef methods[]={{"check",reinterpret_cast<PyCFunction>(check),METH_FASTCALL,nullptr},{nullptr}};
static PyModuleDef module={PyModuleDef_HEAD_INIT,"_p10meta",nullptr,-1,methods};
}
PyMODINIT_FUNC PyInit__p10meta(){return PyModule_Create(&module);}
"""


@lru_cache(None)
def backend():
    if not compatible() or not torch.compiled_with_cxx11_abi():
        raise RuntimeError("unexpected torch ABI")
    root = Path(torch.__file__).resolve().parent
    lib = root / "lib"
    with tempfile.TemporaryDirectory(prefix="p10meta-") as d:
        p = Path(d) / "meta.cpp"
        p.write_text(SOURCE)
        o = Path(d) / ("_p10meta" + sysconfig.get_config_var("EXT_SUFFIX"))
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
        spec = importlib.util.spec_from_file_location("_p10meta", str(o))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.check


def direct(x, k, fb, pool, m, sw, ex, q, s, prebind):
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
        or not backend()(
            q, s, sw, ex, raw, table, prior, dev.index, n, x.n, b.spec[0], key
        )
    ):
        return
    a, j, nc, mask, v = b.entries[0]
    plan = b.maps.get(0)
    if a or j != n or (mask and (plan is None or len(plan.slabs) != 1)):
        return
    reader = getattr(b, "reader", None)
    if reader is None:
        b.reader = reader = Reused(
            b, q if x.n == n else q[:n], s, v, plan, nc, x.stream, mask
        )
    if (
        reader.n != n
        or reader.plan is not plan
        or reader.v is not v
        or reader.wi is not b.wi
    ):
        raise ValueError("reader plan lifetime changed")
    sv = sw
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
    x.custom_hits = getattr(x, "custom_hits", 0) + 1
    x.fast_hits = getattr(x, "fast_hits", 0) + 1
    return y if n == x.n else pad(y, x.n)


fast = clone(
    _dispatcher,
    direct=direct,
    Quick=Reused,
    compact=clone(compact, WindowLaunch=WindowLaunch),
)()
