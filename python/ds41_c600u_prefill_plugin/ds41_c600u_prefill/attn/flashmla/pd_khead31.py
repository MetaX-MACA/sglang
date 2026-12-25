"""Checked, short-lived CP metadata and SWA temporaries.
A stateless host helper creates nonoverlapping tensor views. The identity,
time and range checks are unchanged and each forward has its own memory.
"""

from .pd_kbank31 import (
    clone,
    choose,
    checked,
    Quick,
    Planned,
    linked,
    Bank,
    discover,
    backend as original,
    SOURCE as ORIGINAL,
    window,
    compact,
    _dispatcher,
    guard,
    lru_cache,
    torch,
)
from .pd_kmap31 import build as legacy, _one, _prepare, NW, accumulate
from .pd_kv431 import wider, paired
from .pd_wave31 import pair as builtin
from .pd_leadchecked31 import ahead
from .pd_iris31 import arrange
from .pd_share31 import pages
from .pd_phys31 import collected

FRAME = r"""
static PyObject* allocate_frame(PyObject*,PyObject*const*a,Py_ssize_t argc){
    try{
        if(argc!=14)throw std::invalid_argument("metadata count");
        for(int i=0;i<6;i++)if(!THPVariable_CheckExact(a[i]))Py_RETURN_NONE;
        auto id=integer(a[6]),nr=integer(a[7]),n=integer(a[8]),nw=integer(a[9]);
        auto count=integer(a[10]),width=integer(a[11]),extra=integer(a[12]);
        if(nr<1||nr>32||n<1||n>2048||count<1||count>n||nw<1||nw>65536||
            (extra!=0&&extra!=nr*8)||width<1||width>1048576)
            throw std::invalid_argument("metadata shape");
        for(int i=0;i<6;i++){
            auto& t=THPVariable_Unpack(a[i]);
            if(!t.defined()||!t.is_cuda()||t.get_device()!=id||t.layout()!=at::kStrided||
               t.scalar_type()!=(i==4?at::kLong:at::kInt))Py_RETURN_NONE;
            if(i==3){
                if(t.dim()!=2||!t.size(0)||t.stride(1)!=1||t.stride(0)<t.size(1)||t.size(1)<width)
                    Py_RETURN_NONE;
            }else{
                if(t.dim()!=1||!t.is_contiguous()||(i<=2&&t.size(0)!=nr)||
                   (i==5&&t.size(0)<count)||!t.size(0))Py_RETURN_NONE;
            }
        }
        const auto size=n+(nw+127)/128+nr+extra;
        const auto opts=THPVariable_Unpack(a[0]).options();
        const auto nr1=nr+1;
        auto data=at::empty({8*nr+4},opts);
        if(nr!=1){
            const auto length=8*nr+4;
            if(!PyList_CheckExact(a[13])||PyList_GET_SIZE(a[13])!=length)
                throw std::invalid_argument("unrecognized metadata");
            auto cpu=at::empty({length},opts.device(at::kCPU));
            auto at=cpu.mutable_data_ptr<int32_t>();
            for(int64_t i=0;i<length;i++){
                auto x=integer(PyList_GET_ITEM(a[13],i));
                if(x<0||x>33554432)throw std::invalid_argument("invalid metadata extent");
                at[i]=x;
            }
            data.copy_(cpu,false);
        }
        auto mem=at::empty({2048+n+nw+size},opts);
        auto pair=at::empty({2,n,128},opts);
        auto lengths=mem.narrow(0,0,2048);
        const T out[]={data,data.narrow(0,0,nr1),data.narrow(0,nr1,nr1),
            data.narrow(0,2*nr1,nr),data.narrow(0,2*nr1+nr,nr),
            data.narrow(0,2*nr1+2*nr,nr),data.narrow(0,2*nr1+3*nr,nr),
            data.narrow(0,2*nr1+4*nr,nr1),data.narrow(0,3*nr1+4*nr,nr1),
            lengths,mem.narrow(0,2048,n),mem.narrow(0,2048+n,nw),
            mem.narrow(0,2048+n+nw,size),pair.select(0,0),pair.select(0,1),lengths.narrow(0,0,n)};
        auto obj=PyTuple_New(16);
        if(!obj)return nullptr;
        for(int q=0;q<16;q++){
            auto v=THPVariable_Wrap(out[q]);
            if(!v){Py_DECREF(obj);return nullptr;}
            PyTuple_SET_ITEM(obj,q,v);
        }
        return obj;
    }catch(const std::exception&e){
        if(!PyErr_Occurred())PyErr_SetString(PyExc_RuntimeError,e.what());
        return nullptr;
    }
}

static PyObject* check_frame(PyObject*,PyObject*const*a,Py_ssize_t argc){
    try{
        if(argc!=3||!THPVariable_CheckExact(a[0]))
            throw std::invalid_argument("invalid geometry return");
        auto &t=THPVariable_Unpack(a[0]);
        auto count=integer(a[1]),n=integer(a[2]);
        if(t.scalar_type()!=at::kInt||!t.device().is_cpu()||t.dim()!=1||!t.is_contiguous()||
           count<1||count>2048||n<=count||n>t.numel()||n>4096)
            throw std::invalid_argument("invalid geometry buffer");
        auto z=t.const_data_ptr<int32_t>();
        int pairs=0;
        for(int i=0;i<count;i++){
            if(z[i]<1||z[i]>1048576)
                throw std::invalid_argument("invalid CP8 window, request address or sequence length");
            pairs+=std::min(z[i],128);
        }
        for(int i=count;i<n;i++)if(z[i]!=0)
            throw std::invalid_argument("invalid CP8 window, request address or sequence length");
        return PyLong_FromLong(pairs);
    }catch(const std::exception&e){
        if(!PyErr_Occurred())PyErr_SetString(PyExc_ValueError,e.what());
        return nullptr;
    }
}

"""

SOURCE = ORIGINAL.replace(
    'static PyMethodDef methods[]={{"scratch"',
    FRAME
    + '''
static PyMethodDef methods[]={{"frame",reinterpret_cast<PyCFunction>(allocate_frame),METH_FASTCALL,nullptr},
    {"status",reinterpret_cast<PyCFunction>(check_frame),METH_FASTCALL,nullptr},
    {"scratch"''',
)
backend = lru_cache(None)(clone(original.__wrapped__, SOURCE=SOURCE))
host = lru_cache(None)(clone(discover.__wrapped__, backend=backend))


def test():
    return host().check


direct = clone(choose, native=clone(checked, backend=test, Reused=Quick), host=host)


class Wrapped(Bank):
    __init__ = clone(Bank.__init__, host=host)


def frame(b, fb, pool, meta, n, rank, dev, pages):
    from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import (
        SparsePrefillChunkCache,
    )

    if n > 2048 or n <= 0 or meta.request_window_layout is not None:
        return None
    helper = host()
    if helper is None:
        return legacy(b, fb, pool, meta, n, rank, dev, pages)
    seq = fb.seq_lens_cpu.tolist()
    app = list(map(int, fb.extend_seq_lens_cpu))
    nr = len(seq)
    if not (
        len(app) == nr
        and 0 < nr <= 32
        and 0 <= rank < 8
        and 0 < pages <= ((2**31 - 1) // 256)
        and all(
            type(p) is int and 0 <= a <= p <= 1048576 and p for p, a in zip(seq, app)
        )
    ):
        raise ValueError("invalid CPU request geometry")
    lookup = b.req_to_token
    mapping = pool.full_to_swa_index_mapping
    ids = fb.req_pool_indices
    pos1 = meta.seq_lens_casual
    seqgpu = fb.seq_lens
    addgpu = fb.extend_seq_lens
    if (
        torch.cuda.current_device() != dev.index
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    ref = None
    probe = False
    width = max(seq)
    if nr == 1:
        nw = min(seq[0], app[0] + 127)
        count = (app[0] + 7 - rank) // 8
        starts = [0, count]
        n1, n2 = seq[0], seq[0] // 2
    else:
        lens = [min(x, a + 127) for x, a in zip(seq, app)]
        nw = sum(lens)
        starts = [0] + [(s + 7 - rank) // 8 for s in accumulate(app)]
        count = starts[-1]
        if not count:
            return None
        active = [j for j in range(nr) if starts[j] != starts[j + 1]]
        common = min(seq[i] for i in active) // 256
        u1 = [
            0,
            *accumulate(
                p if lo < hi else 0 for p, lo, hi in zip(seq, starts, starts[1:])
            ),
        ]
        u2 = [
            0,
            *accumulate(
                p // 2 if lo < hi else 0 for p, lo, hi in zip(seq, starts, starts[1:])
            ),
        ]
        n1, n2 = u1[-1], u2[-1]
        tab = getattr(meta, "page_table", None)
        probe = (
            len(active) > 1
            and common >= 8
            and n1 >= 32768
            and tab is not None
            and tab.ndim == 2
            and len(tab) >= count
            and tab.device == dev
            and tab.dtype == torch.int32
            and tab.stride(1) == 1
            and tab.stride(0) >= tab.shape[1] >= common
        )
        if not probe:
            tab = lookup
        ref = (
            starts
            + [0, *accumulate(lens)]
            + [p - l for p, l in zip(seq, lens)]
            + lens
            + seq
            + app
            + u1
            + u2
        )
    if nw > NW:
        return None
    if count > n:
        raise ValueError("incomplete physical query buffer")
    if not count:
        return None
    size = n + (nw + 127) // 128 + nr
    pack = helper.frame(
        ids,
        seqgpu,
        addgpu,
        lookup,
        mapping,
        pos1,
        dev.index,
        nr,
        n,
        nw,
        count,
        width,
        8 * nr if probe else 0,
        ref,
    )
    if pack is None:
        return legacy(b, fb, pool, meta, n, rank, dev, pages)
    (
        data,
        qbase,
        woff,
        wbeg,
        wlen,
        ref_seq,
        ref_add,
        a1,
        a2,
        lengths,
        pos,
        wi,
        status,
        ix,
        clean,
        short,
    ) = pack
    if nr == 1:
        _one[(size,)](
            data,
            pos1,
            seqgpu,
            addgpu,
            ids,
            lookup,
            mapping,
            pos,
            ix,
            lengths,
            clean,
            wi,
            status,
            n,
            count,
            nw,
            lookup.shape[1],
            len(pos1),
            lookup.stride(0),
            len(lookup),
            len(mapping),
            pages * 256,
            seq[0],
            app[0],
            num_warps=1,
        )
    else:
        _prepare[(size,)](
            qbase,
            wbeg,
            woff,
            ref_seq,
            ref_add,
            pos1,
            seqgpu,
            addgpu,
            ids,
            lookup,
            mapping,
            pos,
            ix,
            lengths,
            clean,
            wi,
            status,
            n,
            count,
            nr,
            nw,
            lookup.shape[1],
            len(pos1),
            lookup.stride(0),
            len(lookup),
            len(mapping),
            pages * 256,
            tab,
            tab.stride(0),
            common,
            nr.bit_length(),
            probe,
            num_warps=1,
        )
    returned = status.cpu()
    useful = helper.status(returned, count, size)
    z = returned.numpy()
    c = SparsePrefillChunkCache(
        num_reqs=nr,
        seq_lens_cpu=seq,
        num_qo_tokens=n,
        max_seq_len=width,
        swa_window_size=128,
        swa_page_size=256,
        seq_lens=seqgpu,
        query_start_loc=qbase,
        query_pos=pos,
        swa_token_ids=wi,
        swa_first_pos=wbeg,
        swa_gather_lens=wlen,
        swa_offsets=woff,
        c0_combined_indices=ix,
        c0_combined_lens=short,
    )
    c._p_positions = z[:count]
    c._p_verified = (starts, pages, clean, lengths, useful)
    c._p_offsets = {1: (n1, a1), 2: (n2, a2)}
    if probe:
        sample = z[size:].reshape(nr, 8)[active]
        if sample.min() >= 0:
            c._p_savings = (
                sum(len(active) - len(set(col.tolist())) for col in sample.T)
                * common
                * 32
            )
    return c


def make(pair, read):
    lookup = clone(
        arrange, pages=clone(pages, pair=pair), collected=clone(collected, pair=pair)
    )
    return clone(
        _dispatcher,
        Local=Wrapped,
        RowsPlan=Planned,
        Quick=read,
        direct=direct,
        compact=clone(compact, WindowLaunch=window),
        linked=clone(linked, host=host),
        build=frame,
        ahead=clone(ahead, arrange=lookup, pair=pair),
    )()


base = make(builtin, Quick)
fast = make(paired, wider)
