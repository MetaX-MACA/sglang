"""P12 experiment. Extend the capsule to schedules with distinct row
words and to physically complete, 640-key readers. Attach a strong
reference to the exact view consumed by the main kernel, in addition
to the length tensor the independent numerical check always sees.
"""

from functools import lru_cache
from . import pd_kwarm31 as w
from . import pd_kjoint31 as j
from .pd_kpacket31 import pack
from .pd_kblend31 import plain
from .pd_kv431 import torch
from .pd_kmeta31 import current

clone = j.clone

SOURCE = j.SOURCE.replace("P11.CheckedShort.V1", "P12.CheckedReader.V1")


def edit(old, new):
    global SOURCE
    assert SOURCE.count(old) == 1, old
    SOURCE = SOURCE.replace(old, new)


edit("p.lens!=p.hint || j->tail", "!p.lens || j->tail")
edit("PyTuple_GET_SIZE(a[2])!=11", "PyTuple_GET_SIZE(a[2])!=12")
edit("n>64||p.nk<=w.nw", "n>256||p.nk<=w.nw")
edit("n>64||physical>n+8", "n>256||physical<n||physical>n+8")
edit(
    "!w.scan||w.guard||p.lens!=p.hint||p.q||p.out||p.sink||",
    """(w.scan? (w.guard||!w.count||!p.lens||w.tail<(n+15)/16||w.tail>(n+15)/16+32*8):
          (!w.guard||w.count||p.lens||w.tail!=n/(n%16?1:16)))||
           (!w.scan&&(p.ir!=640||p.ih!=640))||p.q||p.out||p.sink||""",
)
edit("w.one_scan!=(n==1)", "w.one_scan!=bool(n==1&&w.scan)")
edit("p.mx,p.lse,w.count};", "p.mx,p.lse,w.count,p.lens};")
edit("n,n*64,n*64,1};", "n,n*64,n*64,1,n};")
edit(
    "for(int i=0;i<8;i++){\n            auto *obj=PyTuple_GET_ITEM(a[2],i);",
    """for(int i=0;i<9;i++){
            auto *obj=PyTuple_GET_ITEM(a[2],i);
            if(!w.scan&&i>=7){
                if(obj!=Py_None||ptr[i])throw std::invalid_argument("full packet has a mask");
                continue;
            }""",
)
backend = lru_cache(None)(clone(j.original.__wrapped__, SOURCE=SOURCE))
host = lru_cache(None)(clone(j.discover.__wrapped__, backend=backend))
valid = clone(j.old_valid, host=host)
collect = clone(pack, init=valid)


def packet(t, key):
    if not t.masked and t.n != t.physical:
        return
    collect(t, key)
    if t.bundle is not None:
        call, buf, rt, layout, scan, decoder = t.bundle
        rr = None
        if t.masked:
            rr = t.l
            if t.params.lens != t.params.hint:
                chain = getattr(t, "chain", None)
                if (
                    chain is None
                    or t.plan.kind != "assigned6"
                    or not chain.is_contiguous()
                ):
                    raise ValueError("missing ordered row buffer")
                diff = t.params.lens - chain.data_ptr()
                if diff % 4 or diff < 0 or diff // 4 + t.n > chain.numel():
                    raise ValueError("invalid ordered row offset")
                rr = chain.narrow(0, diff // 4, t.n)
        refs = (
            t.wi,
            t.dst,
            t.v,
            t.ix,
            t.l,
            t.mx,
            t.lse,
            t.counter if t.masked else None,
            rr,
            rt,
            scan,
            decoder,
        )
        handle = host().capture(
            bytes(t.job), bytes(t.params), refs, t.v.device.index, layout[1]
        )
        t.native = (call, handle, layout, scan, decoder) if handle is not None else None
        del t.job
    else:
        t.native = None
    t.bundle = None


class Inline(j.Inline):
    issue = clone(j.Inline.issue, packet=packet)


def direct(x, k, fb, pool, m, sw, ex, q, s, prebind):
    if x.small and x.real <= 256 and j.host() is not None:
        return j.improved(x, k, fb, pool, m, sw, ex, q, s, prebind)
    return plain(x, k, fb, pool, m, sw, ex, q, s, prebind)


def create(cut, full, include):
    def wider(b, q, s, v, plan, nc, stream, mask):
        n = q.shape[0]
        m = getattr(b, "physical", n)
        if (
            n <= cut
            and b.r == 2
            and n <= m <= n + 8
            and (mask and include or full and not mask and n == m)
            and j.host() is not None
            and host() is not None
        ):
            op = Inline(b, q, s, v, plan, nc, stream, mask)
            op.physical = m
            if op.masked:
                op.ext += 32 * (m - n)
            return op
        return j.wider(b, q, s, v, plan, nc, stream, mask)

    local = clone(w.make, direct=direct)
    select = clone(w.select, wider=wider, make=local)
    return clone(w.plan, select=select, make=local)(1, 1)


wide = create(160, True, True)
wideall = create(256, True, True)
full = create(256, True, False)
masked = create(160, False, True)
