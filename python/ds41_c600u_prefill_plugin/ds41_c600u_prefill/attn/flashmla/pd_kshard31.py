"""P13 experiment. Use validated views for both CP bounds of a
packed batch. A rank with an empty request at either end can still use
the short prefill arena. The checked query and KV base offsets in each
omitted request contribute exactly zero. Never trim the gather buffer.
"""

from bisect import bisect_left, bisect_right
from types import SimpleNamespace as Obj
from functools import lru_cache
from . import pd_knext31 as prod
from . import pd_kjoint31 as j
from . import pd_kstage31 as sw
from . import pd_kwarm31 as w
from .pd_ktail31 import Segment, _dispatcher
from .pd_kpadding31 import NW, torch, accumulate, legacy, ready, single, many
from .pd_klink31 import bound

clone = w.clone


class Shard(Segment):
    def __init__(self, parent, a, b, starts):
        c = parent.cache
        if (
            not getattr(parent, "fused", False)
            or a
            or b != starts[-1]
            or b <= 0
            or not hasattr(c, "_p_offsets")
            or len(c.swa_token_ids) > NW
            or len(starts) != c.num_reqs + 1
            or c.num_reqs < 1
        ):
            return super().__init__(parent, a, b, starts)
        self.parent = parent
        self.a, self.b = a, b
        self.maps = {}
        self.window = None
        self.plans = {}
        self.hits = self.gathers = 0
        self.stream = parent.stream
        self.dev = parent.dev
        self.wi = c.swa_token_ids
        left = 0 if starts[1] else bisect_right(starts, 0) - 1
        right = len(starts) - 1 if starts[-2] != b else bisect_left(starts, b)
        if (
            not 0 <= left < right <= c.num_reqs
            or starts[left] != 0
            or starts[right] != b
        ):
            raise ValueError("invalid active extent")
        full = not left and right == c.num_reqs
        self.starts = starts if full else starts[left : right + 1]
        loc = c.query_start_loc
        seq = c.seq_lens
        lens = c.seq_lens_cpu
        if not full:
            # At both endpoints the removed requests have no local
            # rows. qbase is already relative to this CP rank.
            loc = loc[left : right + 1]
            seq = seq[left:right]
            lens = lens[left:right]
        pos = c.query_pos
        indices = c.c0_combined_indices
        sizes = c.c0_combined_lens
        if b != c.num_qo_tokens:
            pos = pos[:b]
            indices = indices[:b]
            sizes = sizes[:b]
        cache = self.cache = Obj(
            num_reqs=right - left,
            num_qo_tokens=b,
            swa_indices=None,
            swa_window_size=128,
            swa_page_size=256,
            seq_lens_cpu=lens,
            seq_lens=seq,
            query_start_loc=loc,
            query_pos=pos,
            swa_token_ids=self.wi,
            c0_combined_indices=indices,
            c0_combined_lens=sizes,
        )
        self.bk = Obj(
            forward_metadata=Obj(sparse_prefill_cache=cache),
            head_dim_v=512,
            softmax_scale=parent.b.softmax_scale,
        )
        if not full:
            cache._p_offsets = {}
            for r, (total, base) in c._p_offsets.items():
                if not (
                    r in (1, 2)
                    and total
                    == sum(
                        p // r
                        for p, i, j in zip(lens, self.starts, self.starts[1:])
                        if i < j
                    )
                    and base.shape == (len(starts),)
                    and base.dtype == torch.int32
                    and base.device == self.dev
                ):
                    raise ValueError("expired compressed offsets")
                view = base[left : right + 1]
                for t in ("_reserve_counter", "_reserve_sizes"):
                    if hasattr(base, t):
                        setattr(view, t, getattr(base, t))
                        delattr(base, t)
                cache._p_offsets[r] = (total, view)
            cache._p_positions = c._p_positions
            if hasattr(c, "_p_savings"):
                cache._p_savings = c._p_savings


def insert(s, old, new):
    assert s.count(old) == 1
    return s.replace(old, new)


def compact(s):
    s = insert(
        s,
        "auto mem=at::empty({2048+n+nw+size},opts);",
        """
        auto arena=at::empty({8704+2048+n+nw+size},opts);
        auto aux=arena.narrow(0,0,8704).view({2,4352});
        auto mem=arena.narrow(0,8704,2048+n+nw+size);
    """,
    )
    s = insert(
        s,
        "pair.select(0,1),lengths.narrow(0,0,n)};",
        "pair.select(0,1),lengths.narrow(0,0,n),aux};",
    )
    s = insert(s, "auto obj=PyTuple_New(16);", "auto obj=PyTuple_New(17);")
    return insert(s, "for(int q=0;q<16;q++){", "for(int q=0;q<17;q++){")


SOURCE = compact(prod.SOURCE)
backend = lru_cache(None)(clone(j.original.__wrapped__, SOURCE=SOURCE))
padded = lru_cache(None)(clone(j.discover.__wrapped__, backend=backend))


def frame(b, fb, pool, meta, n, rank, dev, pages):
    from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import (
        SparsePrefillChunkCache,
    )

    if n > 256 or padded() is None:
        return ready(b, fb, pool, meta, n, rank, dev, pages)
    if n <= 0 or meta.request_window_layout is not None:
        return None
    helper = padded()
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
        extra,
    ) = pack
    groups = size + 34
    if nr == 1:
        single[(groups,)](
            extra,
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
        many[(groups,)](
            extra,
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
    a1._reserve_sizes = extra
    a2._reserve_sizes = extra
    c._p_offsets = {1: (n1, a1), 2: (n2, a2)}
    if count <= 160:
        # Flags [n,size) were read on the CPU and individually checked.
        # They are not input to any later metadata or gather operation.
        assert n + 2 <= size
        a1._reserve_counter = status[n : n + 1]
        a2._reserve_counter = status[n + 1 : n + 2]
    # Reuse a word from the fully validated interval [count,size).
    # The two small plans may own n and n+1. The window owns neither.
    pos0 = count if count < n or count > 160 else n + 2
    if pos0 < size:
        assert count <= pos0 and (count > 160 or pos0 not in (n, n + 1))
        c._p_receipt = status[pos0 : pos0 + 1]
    if probe:
        sample = z[size:].reshape(nr, 8)[active]
        if sample.min() >= 0:
            c._p_savings = (
                sum(len(active) - len(set(col.tolist())) for col in sample.T)
                * common
                * 32
            )
    return c


def enter(use_views, source="both"):
    kernel = clone(_dispatcher, Segment=Shard) if use_views else _dispatcher
    args = dict(_dispatcher=kernel)
    if source == "flat":
        args.update(prepare=frame)
    elif source == "simple":
        args.update(prepare=sw.ready, Local=w.Local)
    else:
        assert source == "both"
    return clone(prod.dispatch, **args)()


aligned = enter(True)
split = enter(True, "simple")
flat = enter(True, "flat")
base = enter(False, "flat")
