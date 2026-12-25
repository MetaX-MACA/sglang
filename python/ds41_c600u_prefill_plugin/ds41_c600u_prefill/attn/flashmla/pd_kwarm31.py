"""Reuse just two successful zero status words as numerical repair
counters. A successful check returns a private CPU snapshot and all GPU
status accesses have completed. One word belongs to each ratio's first
validated short plan. Later signatures receive independent counters.
"""

from .pd_kjoint31 import (
    clone,
    make as inner,
    select as select0,
    host,
    decode as _one,
    multi as _prepare,
    guard,
    prepack,
    decode,
    Inline,
    Wrapped as Base,
    paired,
)
from .pd_kroute31 import plan as terminal
from .pd_kmap31 import build as legacy, NW, accumulate, torch
from .pd_kbank31 import RowsPlan, PackedWords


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
    if count <= 160:
        # Flags [n,size) were read on the CPU and individually checked.
        # They are not input to any later metadata or gather operation.
        assert n + 2 <= size
        a1._reserve_counter = status[n : n + 1]
        a2._reserve_counter = status[n + 1 : n + 2]
    if probe:
        sample = z[size:].reshape(nr, 8)[active]
        if sample.min() >= 0:
            c._p_savings = (
                sum(len(active) - len(set(col.tolist())) for col in sample.T)
                * common
                * 32
            )
    return c


class Local(Base):
    def __init__(self, *args):
        super().__init__(*args)
        if getattr(self, "short_arena", False) and self.n <= 160:
            slot = getattr(self.base, "_reserve_counter", None)
            if slot is not None:
                if (
                    slot.device != self.dev
                    or slot.dtype != torch.int32
                    or slot.shape != (1,)
                ):
                    raise ValueError("invalid repair slot")
                self.combined._reserve_counter = slot
                del self.base._reserve_counter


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
        slot = getattr(ix, "_reserve_counter", None)
        if slot is not None:
            self.counter = slot
            del ix._reserve_counter
        else:
            self.counter = torch.zeros(1, device=self.dev, dtype=torch.int32)
        self.slabs = [
            (0, self.n, self.n, 0, ix[:, None], lengths[: self.n], words, None)
        ]


make = clone(inner, frame=frame, Wrapped=Local, Planned=Planned)
select = clone(select0, make=make)
plan = clone(terminal, select=select, make=make)
fast = select(0.08, True)
late = plan(1, 65)
broad = plan(1, 1)
