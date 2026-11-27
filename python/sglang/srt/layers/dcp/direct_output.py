"""Peer-visible output buffers for DSV4 verification across a DCP group."""

import os

import torch
import torch.distributed._symmetric_memory as sym

from sglang.kernels.ops.attention.dcp_kernels import dcp_lse_combine_triton
from sglang.srt.utils.common import round_up


class DirectOutput:
    def __init__(self, group, rank, limit, *, grouped_width, replicate_q_proj):
        self.grouped_width = grouped_width
        self.min_group_bs = int(os.environ.get("W48_VERIFY_GROUP_MIN_BS", "8"))
        self.group_state = {}
        self.limit = limit
        world = group.size()
        heads, head_dim = 64, 512
        elements = limit * heads * head_dim
        device = torch.device("cuda", torch.cuda.current_device())
        self.arena = sym.empty(
            elements + 2 * limit * heads, dtype=torch.bfloat16, device=device
        )
        self.handle = sym.rendezvous(self.arena, group)
        buffers = tuple(
            self.handle.get_buffer(owner, self.arena.shape, self.arena.dtype)
            for owner in range(world)
        )
        self.out = self.arena[:elements].view(limit, 1, heads, head_dim)
        self.lse = self.arena[elements:].view(torch.float32).view(limit, heads)
        local_heads = slice(rank * (heads // world), (rank + 1) * (heads // world))
        first = buffers[0]
        self.read_out = first[:elements].view_as(self.out)[:, 0, local_heads]
        first_lse = first[elements:].view(torch.float32).view_as(self.lse)
        self.read_lse = first_lse[:, local_heads]
        # Independent symmetric mappings need not form an arithmetic progression.
        deltas = tuple(buf.data_ptr() - first.data_ptr() for buf in buffers)
        self.rank_offsets = (
            tuple(offset // self.out.element_size() for offset in deltas),
            tuple(offset // self.lse.element_size() for offset in deltas),
        )

        self.projected_rows = None
        # Projected batches must split into whole requests across the DCP group.
        min_projected_bs = round_up(max(1, self.min_group_bs), world)
        if (
            not replicate_q_proj
            or grouped_width is None
            or min_projected_bs * grouped_width > limit
        ):
            return
        self.projected_rows = sym.empty(
            (max(1, limit // world), 8, 1024), dtype=torch.bfloat16, device=device
        )
        self.rows_handle = sym.rendezvous(self.projected_rows, group)
        self.row_buffers = tuple(
            self.rows_handle.get_buffer(
                owner, self.projected_rows.shape, self.projected_rows.dtype
            )
            for owner in range(world)
        )

    def reduce(self, lse, sink):
        self.lse[: lse.shape[0]].copy_(lse)
        return self.reduce_ready(lse.shape[0], sink)

    def reduce_ready(self, rows, sink):
        self.handle.barrier(channel=0)
        result, _ = dcp_lse_combine_triton(
            self.read_out[:rows],
            self.read_lse[:rows],
            attention_sink=sink,
            peer_rank_offsets=self.rank_offsets,
        )
        self.handle.barrier(channel=1)
        return result
