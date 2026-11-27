"""Decode query sharding over the replicated DSV4 indexer cache."""

import torch

class DcpQueryIndexerPlan:
    """Disjoint query rows share the replicated cache; no score merge is needed."""

    def __init__(self, pages, lengths, page_size, world, rank):
        assert pages.shape[0] % world == 0
        self.page_size, self.world, self.rank = page_size, world, rank
        self.source_shape = pages.shape
        count = pages.shape[0] // world
        self.rows = slice(rank * count, (rank + 1) * count)
        self.schedule = None
        self.topk_plan = None
        self.refresh(pages, lengths)

    def refresh(self, pages, lengths):
        import deep_gemm

        assert pages.shape == self.source_shape
        self.pages = pages[self.rows]
        self.lengths = lengths[self.rows].view(-1, 1)
        self.max_length = pages.shape[1] * self.page_size
        schedule = deep_gemm.get_paged_mqa_logits_metadata(
            self.lengths, self.page_size, deep_gemm.get_num_sms()
        )
        if self.schedule is None:
            self.schedule = schedule
        else:
            self.schedule.copy_(schedule)
        from sglang.srt.environ import envs
        if envs.MX_DSV4_DCP_TOPK_V2.get():
            from sglang.kernels.ops.attention.dsv4 import plan_topk_v2
            topk_plan = plan_topk_v2(self.lengths.view(-1))
            if self.topk_plan is None:
                self.topk_plan = topk_plan
            else:
                self.topk_plan.copy_(topk_plan)



def gather_indexer_rows(group, rows, output, raw=None, *, local_output=None):
    """Publish the final indices, preserving the selected backend's tie rules."""
    if local_output is not None:
        # The send buffer must not alias the receive buffer. Writing top-k into
        # a separate local tensor removes the post-collective full-table copy.
        assert raw is None and output.is_contiguous() and local_output.is_contiguous()
        assert local_output.shape == output[rows].shape
        assert local_output.dtype == output.dtype and local_output.device == output.device
        assert local_output.untyped_storage().data_ptr() != output.untyped_storage().data_ptr()
        group.all_gather_into_tensor(output, local_output)
    elif raw is None:
        output.copy_(group.all_gather(output[rows].contiguous(), dim=0))
    else:
        # One collective also when raw-index capture is requested.
        local = torch.cat((output[rows], raw[rows]), dim=1)
        gathered = group.all_gather(local, dim=0)
        output.copy_(gathered[:, :output.shape[1]])
        raw.copy_(gathered[:, output.shape[1]:])
