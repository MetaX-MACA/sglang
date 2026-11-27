import torch
import torch.distributed._symmetric_memory as sym
import triton
import triton.language as tl


@triton.jit
def _physical_topk_row(
    Remote, Lengths, Pages, source_row, row, i, page_stride, page_step, K: tl.constexpr
):
    logical = tl.load(Remote + source_row * K + i)
    length = tl.load(Lengths + row)
    valid = (i < length) & (logical >= 0) & (logical < length)
    page = tl.load(
        Pages + row * page_stride + (logical // 64) * page_step, mask=valid, other=-1
    )
    return tl.where(valid & (page >= 0), page * 64 + logical % 64, -1)


@triton.jit
def _restore_peer_rows(
    Peers, LocalPhysical, Lengths, Pages, Out, page_stride, page_step, out_stride,
    rows_per_rank, RANK: tl.constexpr, WORLD: tl.constexpr, K: tl.constexpr,
    ROW_GROUP: tl.constexpr,
):
    row = tl.program_id(0)
    if not ROW_GROUP:
        # Contiguous local rows are already in Out; launch only for remote rows.
        row += (row >= RANK * rows_per_rank) * rows_per_rank
    i = tl.arange(0, K)
    if ROW_GROUP:
        owner = row // ROW_GROUP % WORLD
        source_row = row // (WORLD * ROW_GROUP) * ROW_GROUP + row % ROW_GROUP
    else:
        owner = row // rows_per_rank
        source_row = row % rows_per_rank
    if owner == RANK:
        if ROW_GROUP:
            values = tl.load(LocalPhysical + source_row * K + i)
            tl.store(Out + row * out_stride + i, values)
    else:
        for peer in tl.static_range(WORLD):
            if peer != RANK:
                if owner == peer:
                    values = _physical_topk_row(
                        Peers[peer], Lengths, Pages, source_row, row, i, page_stride, page_step, K
                    )
                    tl.store(Out + row * out_stride + i, values)


def owned_query_pair_rows(tensor, rank, world):
    """Pack contiguous two-query blocks for this rank; the original order inside each block is preserved."""
    tail = tensor.shape[1:]
    return tensor.reshape(-1, world, 2, *tail)[:, rank].contiguous().view(-1, *tail)


class PeerRows:
    def __init__(self, group, rank, rows, k):
        self.rank = rank
        self.world = group.size()
        self.rows = rows
        self.k = k
        device = torch.device("cuda", torch.cuda.current_device())
        self.local = sym.empty((max(1, rows // self.world), k), device=device, dtype=torch.int32)
        self.local_physical = torch.empty_like(self.local)
        self.handle = sym.rendezvous(self.local, group)
        self.buffers = tuple(
            self.handle.get_buffer(owner, self.local.shape, self.local.dtype)
            for owner in range(self.world)
        )

    def finish(self, lens, pages, out, row_group=None):
        rows = out.shape[0] // self.world
        assert out.shape == (self.world * rows, self.k) and rows <= self.local.shape[0]
        assert out.stride(-1) == 1 and lens.is_contiguous()
        assert row_group is None or (row_group in (1, 2) and rows % row_group == 0)
        self.handle.barrier(channel=0)
        restore_rows = out.shape[0] if row_group else out.shape[0] - rows
        _restore_peer_rows[(restore_rows,)](
            self.buffers, self.local_physical, lens, pages, out,
            pages.stride(0), pages.stride(1), out.stride(0), rows,
            self.rank, self.world, self.k, row_group or 0,
        )
        self.handle.barrier(channel=1)
