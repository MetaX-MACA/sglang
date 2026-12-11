# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""
Support attention backend for FlashMLA.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from itertools import groupby
from typing import TYPE_CHECKING, Callable, Optional, Tuple, Union

import torch
import triton

from sglang.kernels.ops.attention.dcp_kernels import create_mla_kv_page_table_for_dcp
from sglang.kernels.ops.attention.kv_indices import (
    create_flashmla_kv_indices_triton,
    get_num_kv_index_blocks_flashmla,
    get_num_page_per_block_flashmla,
)
from sglang.kernels.ops.quantization.fp8_kernel import scaled_fp8_quant
from sglang.srt.layers.attention.flashinfer_mla_backend import FlashInferMLAAttnBackend
from sglang.srt.layers.attention.verify_mask import VerifyMask, maybe_create_verify_mask
from sglang.srt.layers.dcp.layout import get_dcp_lens
from sglang.srt.mem_cache.layout.paged_view import paged_view
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel, get_platform, get_spec

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)

PAGE_SIZE = 64


def _flashmla_int8_causal(q, kv, block_table, lengths, scale, *, out=None):
    from flash_mla import flash_mla_dense_fwd_int8

    return flash_mla_dense_fwd_int8(
        q.contiguous(),
        kv,
        lengths,
        block_table.contiguous(),
        scale,
        d_v=512,
        is_causal=True,
        out=out,
    )


def _dcp_prefill_windows(prefixes, lengths, size, rank):
    """Group consecutive queries sharing a rank-local KV prefix."""
    offset = 0
    for prefix, length in zip(prefixes, lengths, strict=True):
        pos = prefix
        while pos < prefix + length:
            # The next owned token changes this rank's visible length.
            width = min(prefix + length - pos, (rank - pos - 1) % size + 1)
            yield (width, pos < rank), offset
            pos += width
            offset += width


def _prepare_dcp_prefill_groups(metadata, prefixes, lengths, size, rank):
    groups = []
    windows = _dcp_prefill_windows(prefixes, lengths, size, rank)
    for (width, empty), run in groupby(windows, key=lambda item: item[0]):
        starts = [start for _, start in run]
        first, end = starts[0], starts[-1] + width
        # One length and page row per window. Reuse across all MLA layers.
        lens = metadata.seq_lens_k[first:end:width].contiguous()
        pages = metadata.block_kv_indices[first:end:width].contiguous()
        groups.append((first, end, width, empty, lens, pages))
    return groups


def _dcp_dense_prefill(q, kv, groups, scale, value_dim):
    from flash_mla import flash_mla_dense_fwd_int8

    tokens, heads, dim = q.shape
    out = q.new_empty((tokens, heads, value_dim))
    lse = q.new_empty((tokens, heads), dtype=torch.float32)
    for first, end, width, empty, lens, pages in groups:
        if empty:
            out[first:end].zero_()
            lse[first:end].fill_(-torch.inf)
            continue
        queries = q[first:end].reshape(-1, width, heads, dim).contiguous()
        dst = out[first:end].view(-1, width, heads, value_dim)
        _, scores = flash_mla_dense_fwd_int8(
            queries,
            kv,
            lens,
            pages,
            scale,
            d_v=value_dim,
            is_causal=False,
            out=dst,
        )
        lse[first:end].copy_(scores.reshape(-1, heads))
    valid_tokens = groups[-1][1] if groups else 0
    if valid_tokens < tokens:
        out[valid_tokens:].zero_()
        lse[valid_tokens:].fill_(-torch.inf)
    return out.view(tokens, heads * value_dim), lse


def _expand_int8_dcp_verify_queries(req_pool_indices, seq_lens, window: int):
    """Turn static linear verify into causal single-query batches for INT8 MLA."""
    if window < 1:
        raise ValueError("INT8 DCP verify requires a positive static window")
    offsets = torch.arange(
        1, window + 1, dtype=seq_lens.dtype, device=seq_lens.device
    )
    # Query i sees prefix_len + i + 1 keys before the owner-rule DCP split.
    return (
        req_pool_indices.repeat_interleave(window),
        (seq_lens[:, None] + offsets[None, :]).reshape(-1),
    )


@dataclass
class FlashMLADecodeMetadata:
    flashmla_metadata: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    num_splits: Optional[torch.Tensor] = None
    block_kv_indices: Optional[torch.Tensor] = None
    dcp_prefill_groups: Optional[list] = None
    # K lens the kernel reads for draft-extend (window-aligned, device int32).
    # Decode/verify compute theirs inline from forward_batch.seq_lens.
    seq_lens_k: Optional[torch.Tensor] = None

    def __init__(
        self,
        flashmla_metadata: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        num_splits: Optional[torch.Tensor] = None,
        block_kv_indices: Optional[torch.Tensor] = None,
        seq_lens_k: Optional[torch.Tensor] = None,
    ):
        self.flashmla_metadata = flashmla_metadata
        self.num_splits = num_splits
        self.block_kv_indices = block_kv_indices
        self.dcp_prefill_groups = None
        self.seq_lens_k = seq_lens_k


class FlashMLABackend(FlashInferMLAAttnBackend):
    # Decode/verify/draft-extend metadata is built device-side and the
    # tree-mask scratch is preallocated, so no seq_lens_cpu / seq_lens_sum
    # D2H is needed. Prefill (EXTEND) goes through the FlashInferMLA parent,
    # whose batches always carry the CPU mirror from the scheduler.
    needs_cpu_seq_lens: bool = False

    def __init__(
        self,
        model_runner: ModelRunner,
        skip_prefill: bool = False,
        kv_indptr_buf: Optional[torch.Tensor] = None,
        kv_last_page_len_buf: Optional[torch.Tensor] = None,
    ):
        super().__init__(
            model_runner,
            skip_prefill,
            kv_indptr_buf,
            kv_last_page_len_buf,
            native_int8_kv=True,
        )

        self.num_q_heads = (
            model_runner.model_config.num_attention_heads // get_parallel().attn_tp_size
        )
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        self.num_local_heads = (
            model_runner.model_config.num_attention_heads // get_parallel().attn_tp_size
        )
        self.forward_metadata: Union[FlashMLADecodeMetadata] = None
        self.kv_lora_rank = model_runner.model_config.kv_lora_rank
        self.qk_nope_head_dim = model_runner.model_config.qk_nope_head_dim
        self.qk_rope_head_dim = model_runner.model_config.qk_rope_head_dim
        self.v_head_dim = model_runner.model_config.v_head_dim
        self.data_type = model_runner.kv_cache_dtype
        self.q_data_type = model_runner.dtype
        self.kv_cache_dim = self.kv_lora_rank + self.qk_rope_head_dim
        self.is_fp8_kvcache = self.data_type in {
            torch.float8_e4m3fn,
            torch.float8_e5m2,
        }
        self.is_int8_kvcache = self.mla_kv_cache_store_int8
        if self.is_int8_kvcache:
            if self.page_size != PAGE_SIZE or self.q_data_type != torch.bfloat16:
                raise ValueError("FlashMLA INT8 requires BF16 Q and page_size=64")
            self.kv_cache_dim = 656

        self.num_draft_tokens = get_spec().speculative_num_draft_tokens

        self.cuda_graph_kv_indices = None
        self.cuda_graph_mla_metadata = None
        self.cuda_graph_num_splits = None
        self.cuda_graph_mla_metadata_view = None
        self.cuda_graph_num_splits_view = None
        # Static K-lens buffer bound by the draft-extend graph kernel.
        self.cuda_graph_draft_extend_seq_lens_k = None
        self._verify_mask = None
        self._eager_kv_indices_buf = None
        # The worker fetches the tree-mask scratch from the target backend
        # only; draft-side instances must not allocate it.
        self.is_draft_runner = model_runner.is_draft_worker

        # get dcp info
        self.dcp_world_size = get_parallel().attn_dcp_size
        self.dcp_rank = get_parallel().attn_dcp_rank
        self.fp8_dcp = (
            get_platform().is_maca
            and self.dcp_world_size > 1
            and self.data_type == torch.float8_e4m3fn
        )
        self.cuda_graph_dcp_seq_lens = None

    # Kernel entry points. Hardware subclasses override these to route to
    # their own FlashMLA build, so the interface is imported lazily.
    def _call_get_mla_metadata(self, *args, **kwargs):
        from sglang.kernels.ops.attention.flash_mla_interface import get_mla_metadata

        return get_mla_metadata(*args, **kwargs)

    def _call_flash_mla_with_kvcache(self, **kwargs):
        from sglang.kernels.ops.attention.flash_mla_interface import (
            flash_mla_with_kvcache,
        )

        return flash_mla_with_kvcache(**kwargs)

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        forward_mode = forward_batch.forward_mode
        if self.fp8_dcp:
            self._init_fp8_dcp_metadata(
                forward_batch,
                graph=(
                    self.cuda_graph_dcp_seq_lens is not None
                    and not forward_mode.is_extend_without_speculative()
                ),
            )
            return
        if self.is_int8_kvcache and forward_mode.is_extend_without_speculative():
            self.init_forward_metadata(forward_batch)
            return
        if (
            forward_mode.is_decode_or_idle()
            or forward_mode.is_target_verify()
            or forward_mode.is_draft_extend_v2()
        ):
            self._apply_decode_target_verify_metadata(
                plan=forward_batch.iteration_ids,
                bs=forward_batch.batch_size,
                req_pool_indices=forward_batch.req_pool_indices,
                seq_lens=forward_batch.seq_lens,
                seq_lens_cpu=forward_batch.seq_lens_cpu,
                forward_mode=forward_mode,
            )
        elif self.is_int8_kvcache:
            raise ValueError(f"Unsupported FlashMLA INT8 mode: {forward_mode}")
        else:
            super().init_forward_metadata_out_graph(
                forward_batch, in_capture=in_capture
            )

    def _eager_block_kv_indices(self, bs: int, max_seqlen_pad: int) -> torch.Tensor:
        """Reused eager block-table scratch, grown to the running max shape.

        The fill kernel rewrites each row up to its current K len and the
        attention kernel reads no further, so stale tail content is unread.
        """
        buf = self._eager_kv_indices_buf
        if buf is None or buf.shape[0] < bs or buf.shape[1] < max_seqlen_pad:
            rows = bs if buf is None else max(bs, buf.shape[0])
            cols = max_seqlen_pad if buf is None else max(max_seqlen_pad, buf.shape[1])
            buf = torch.full((rows, cols), -1, dtype=torch.int32, device=self.device)
            self._eager_kv_indices_buf = buf
        return buf[:bs, :max_seqlen_pad]

    def _init_fp8_dcp_metadata(
        self, forward_batch: ForwardBatch, *, graph: bool
    ) -> None:
        parallel = get_parallel()
        mode = forward_batch.forward_mode
        requests = forward_batch.req_pool_indices
        lengths = forward_batch.seq_lens.to(torch.int32)
        if mode.is_target_verify() or mode.is_draft_extend_v2():
            # Each query sees its own global causal prefix before DCP sharding.
            window = self.num_draft_tokens
            if mode.is_draft_extend_v2():
                lengths = lengths - (
                    window if graph else forward_batch.extend_seq_lens
                )
            offsets = torch.arange(
                1, window + 1, device=lengths.device, dtype=lengths.dtype
            )
            lengths = (lengths[:, None] + offsets).flatten()
            requests = requests.repeat_interleave(window)
        elif mode.is_extend_without_speculative():
            query_lens = forward_batch.extend_seq_lens
            num_queries = sum(forward_batch.extend_seq_lens_cpu)
            request_rows = torch.arange(len(requests), device=lengths.device)
            request_rows = request_rows.repeat_interleave(
                query_lens, output_size=num_queries
            )
            starts = query_lens.cumsum(0) - query_lens
            offsets = torch.arange(num_queries, device=lengths.device)
            lengths = (
                forward_batch.extend_prefix_lens[request_rows]
                + offsets - starts[request_rows] + 1
            ).to(torch.int32)
            requests = requests[request_rows]

        local_lens = get_dcp_lens(lengths, parallel.dcp_size, parallel.dcp_rank)
        rows = local_lens.numel()
        if rows == 0:
            self.forward_metadata = FlashMLADecodeMetadata(seq_lens_k=local_lens)
            return
        if graph:
            block_table = self.cuda_graph_kv_indices[:rows]
            graph_lens = self.cuda_graph_dcp_seq_lens[:rows]
            graph_lens.copy_(local_lens)
            local_lens = graph_lens
        else:
            max_len = self.max_context_len + (self.num_draft_tokens or 0)
            width = triton.cdiv(max_len, parallel.dcp_size * PAGE_SIZE)
            block_table = self._eager_block_kv_indices(rows, width)

        v2p = self.runner_ids.full_v2p_table
        create_mla_kv_page_table_for_dcp[
            (rows, get_num_kv_index_blocks_flashmla(block_table.shape[1], PAGE_SIZE))
        ](
            self.req_to_token,
            requests,
            local_lens,
            block_table,
            v2p,
            self.req_to_token.stride(0),
            block_table.stride(0),
            PHYSICAL_PAGE_SIZE=PAGE_SIZE,
            DCP_SIZE=parallel.dcp_size,
            DCP_RANK=parallel.dcp_rank,
            PAGES_PER_BLOCK=get_num_page_per_block_flashmla(PAGE_SIZE),
            HAS_V2P=v2p is not None,
        )
        metadata, splits = self._call_get_mla_metadata(
            local_lens,
            self.num_q_heads * parallel.dcp_size,
            1,
            is_fp8_kvcache=True,
        )
        if graph:
            # Refresh the scheduler buffers bound by the captured FP8 kernel.
            graph_meta = self.cuda_graph_mla_metadata[: metadata.shape[0]]
            graph_splits = self.cuda_graph_num_splits[: splits.numel()]
            graph_meta.copy_(metadata)
            graph_splits.copy_(splits)
            metadata, splits = graph_meta, graph_splits
        self.forward_metadata = FlashMLADecodeMetadata(
            metadata, splits, block_table, local_lens
        )

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        if self.fp8_dcp:
            self._init_fp8_dcp_metadata(forward_batch, graph=False)
            return
        int8_prefill = (
            self.is_int8_kvcache
            and forward_batch.forward_mode.is_extend_without_speculative()
        )
        if self.is_int8_kvcache and self.dcp_world_size > 1:
            req_indices = forward_batch.req_pool_indices
            seq_lens = forward_batch.seq_lens
            if forward_batch.forward_mode.is_target_verify():
                req_indices, seq_lens = _expand_int8_dcp_verify_queries(
                    req_indices, seq_lens, self.num_draft_tokens
                )
            block_table = None
            if int8_prefill:
                query_lens = forward_batch.extend_seq_lens
                prefix_lens = forward_batch.extend_prefix_lens
                num_queries = sum(forward_batch.extend_seq_lens_cpu)
                rows = torch.arange(len(req_indices), device=seq_lens.device)
                rows = rows.repeat_interleave(query_lens, output_size=num_queries)
                starts = query_lens.cumsum(0) - query_lens
                offsets = torch.arange(num_queries, device=seq_lens.device)
                max_k = (
                    forward_batch.seq_lens_cpu.max().item()
                    if forward_batch.seq_lens_cpu is not None
                    else self.max_context_len
                )
                width = triton.cdiv(triton.cdiv(max_k, self.dcp_world_size), PAGE_SIZE)
                block_table = self._eager_block_kv_indices(num_queries, max(1, width))
                req_indices = req_indices[rows]
                seq_lens = prefix_lens[rows] + offsets - starts[rows] + 1
            self._init_int8_dcp_metadata(
                len(req_indices),
                req_indices,
                seq_lens,
                block_table,
                in_graph=False,
            )
            if int8_prefill:
                prefixes = forward_batch.extend_prefix_lens_cpu
                if prefixes is None:
                    prefixes = forward_batch.extend_prefix_lens.tolist()
                self.forward_metadata.dcp_prefill_groups = _prepare_dcp_prefill_groups(
                    self.forward_metadata,
                    prefixes,
                    forward_batch.extend_seq_lens_cpu,
                    self.dcp_world_size,
                    self.dcp_rank,
                )
            return
        bs = forward_batch.batch_size
        # Host max only sizes the block table: CPU mirror when published,
        # else the static bound (kernel reads are capped by seq_lens_k).
        seq_lens_cpu = forward_batch.seq_lens_cpu
        eager_max_k = (
            seq_lens_cpu.max().item()
            if seq_lens_cpu is not None
            else self.max_context_len
        )
        if forward_batch.forward_mode.is_decode_or_idle() or int8_prefill:
            max_seqlen_pad = triton.cdiv(eager_max_k, PAGE_SIZE)
            block_kv_indices = self._eager_block_kv_indices(bs, max_seqlen_pad)
            if self.runner_ids.reads_are_translated:
                assert self.page_size == PAGE_SIZE
                self.runner_ids.copy_page_table(
                    forward_batch.iteration_ids, out=block_kv_indices
                )
            else:
                create_flashmla_kv_indices_triton[
                    (bs, get_num_kv_index_blocks_flashmla(max_seqlen_pad, PAGE_SIZE))
                ](
                    self.req_to_token,
                    forward_batch.req_pool_indices,
                    forward_batch.seq_lens,
                    None,
                    block_kv_indices,
                    self.req_to_token.stride(0),
                    block_kv_indices.stride(0),
                )
            mla_metadata, num_splits = self._call_get_mla_metadata(
                forward_batch.seq_lens.to(torch.int32),
                self.num_q_heads,
                1,
                is_fp8_kvcache=self.is_fp8_kvcache,
                **({"is_int8_kvcache": True} if self.is_int8_kvcache else {}),
            )
            self.forward_metadata = FlashMLADecodeMetadata(
                mla_metadata,
                num_splits,
                block_kv_indices,
            )
        elif forward_batch.forward_mode.is_target_verify():
            seq_lens = forward_batch.seq_lens + self.num_draft_tokens

            max_seqlen_pad = triton.cdiv(eager_max_k + self.num_draft_tokens, PAGE_SIZE)
            block_kv_indices = self._eager_block_kv_indices(bs, max_seqlen_pad)
            if self.runner_ids.reads_are_translated:
                assert self.page_size == PAGE_SIZE
                self.runner_ids.copy_page_table(
                    forward_batch.iteration_ids, out=block_kv_indices
                )
            else:
                create_flashmla_kv_indices_triton[
                    (bs, get_num_kv_index_blocks_flashmla(max_seqlen_pad, PAGE_SIZE))
                ](
                    self.req_to_token,
                    forward_batch.req_pool_indices,
                    seq_lens,
                    None,
                    block_kv_indices,
                    self.req_to_token.stride(0),
                    block_kv_indices.stride(0),
                )
            mla_metadata, num_splits = self._call_get_mla_metadata(
                seq_lens.to(torch.int32),
                self.num_draft_tokens * self.num_q_heads,
                1,
                is_fp8_kvcache=self.is_fp8_kvcache,
                **({"is_int8_kvcache": True} if self.is_int8_kvcache else {}),
            )
            self.forward_metadata = FlashMLADecodeMetadata(
                mla_metadata,
                num_splits,
                block_kv_indices,
            )
        elif forward_batch.forward_mode.is_draft_extend_v2():
            # Fixed-q draft-extend: every q window is num_draft_tokens wide
            # (prepare_for_draft_extend pads the inputs); K lens window-aligned.
            window = self.num_draft_tokens
            seq_lens_k = (
                forward_batch.seq_lens - forward_batch.extend_seq_lens + window
            ).to(torch.int32)

            max_seqlen_pad = triton.cdiv(eager_max_k + window, PAGE_SIZE)
            block_kv_indices = self._eager_block_kv_indices(bs, max_seqlen_pad)
            if self.runner_ids.reads_are_translated:
                assert self.page_size == PAGE_SIZE
                self.runner_ids.copy_page_table(
                    forward_batch.iteration_ids, out=block_kv_indices
                )
            else:
                create_flashmla_kv_indices_triton[
                    (bs, get_num_kv_index_blocks_flashmla(max_seqlen_pad, PAGE_SIZE))
                ](
                    self.req_to_token,
                    forward_batch.req_pool_indices,
                    seq_lens_k,
                    None,
                    block_kv_indices,
                    self.req_to_token.stride(0),
                    block_kv_indices.stride(0),
                )
            mla_metadata, num_splits = self._call_get_mla_metadata(
                seq_lens_k,
                window * self.num_q_heads,
                1,
                is_fp8_kvcache=self.is_fp8_kvcache,
            )
            self.forward_metadata = FlashMLADecodeMetadata(
                mla_metadata,
                num_splits,
                block_kv_indices,
                seq_lens_k,
            )
        elif self.is_int8_kvcache:
            raise ValueError(
                f"Unsupported FlashMLA INT8 mode: {forward_batch.forward_mode}"
            )
        else:
            super().init_forward_metadata(forward_batch)

    def init_cuda_graph_state(
        self,
        max_bs: int,
        max_num_tokens: int,
        block_kv_indices: Optional[torch.Tensor] = None,
    ):
        # Static DSPARK verify needs one metadata row per query token.
        metadata_rows = (
            max(max_bs, max_num_tokens)
            if self.is_int8_kvcache and self.dcp_world_size > 1
            else max_bs
        )
        if self.fp8_dcp:
            metadata_rows = max(
                max_num_tokens, max_bs * (self.num_draft_tokens or 1)
            )
            max_len = self.max_context_len + (self.num_draft_tokens or 0)
            width = triton.cdiv(max_len, self.dcp_world_size * PAGE_SIZE)
            self.cuda_graph_kv_indices = torch.zeros(
                (metadata_rows, width), dtype=torch.int32, device=self.device
            )
            self.cuda_graph_dcp_seq_lens = torch.zeros(
                metadata_rows, dtype=torch.int32, device=self.device
            )
        elif block_kv_indices is None:
            self.cuda_graph_kv_indices = torch.full(
                (metadata_rows, (self.max_context_len + PAGE_SIZE) // PAGE_SIZE),
                1,
                dtype=torch.int32,
                device="cuda",
            )
        else:
            self.cuda_graph_kv_indices = block_kv_indices

        device_props = torch.cuda.get_device_properties(self.req_to_token.device)
        max_num_sm_parts = device_props.multi_processor_count

        self.cuda_graph_mla_metadata = torch.empty(
            (max_num_sm_parts, 8),
            dtype=torch.int32,
            device="cuda",
        )
        self.cuda_graph_num_splits = torch.empty(
            metadata_rows + 1,
            dtype=torch.int32,
            device="cuda",
        )

        self.cuda_graph_mla_metadata_view = None
        self.cuda_graph_num_splits_view = None

        if self.is_int8_kvcache and self.dcp_world_size > 1:
            self.cuda_graph_dcp_seq_lens = torch.zeros(
                metadata_rows, dtype=torch.int32, device=self.device
            )

        if self.num_draft_tokens:
            self.cuda_graph_draft_extend_seq_lens_k = torch.ones(
                max_bs, dtype=torch.int32, device="cuda"
            )
            # Target verify never reaches the parent's mask read: every
            # init_forward_metadata* branch handles is_target_verify() itself and
            # only falls through to super() otherwise.
            self._verify_mask = maybe_create_verify_mask(
                is_draft_runner=self.is_draft_runner,
                skip_prefill=self.skip_prefill,
                max_bs=max_bs,
                max_context_len=self.max_context_len,
                num_draft_tokens=self.num_draft_tokens,
                device=self.device,
                is_read=False,
            )

    @property
    def verify_mask(self) -> Optional[VerifyMask]:
        return self._verify_mask

    def _apply_decode_target_verify_metadata(
        self,
        plan: IterationIds,
        bs: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        forward_mode: ForwardMode,
    ):
        """Shared decode/target-verify/draft-extend capture+replay body."""
        if self.is_int8_kvcache and self.dcp_world_size > 1:
            req_pool_indices = req_pool_indices[:bs]
            seq_lens = seq_lens[:bs]
            if forward_mode.is_target_verify():
                req_pool_indices, seq_lens = _expand_int8_dcp_verify_queries(
                    req_pool_indices, seq_lens, self.num_draft_tokens
                )
                bs = len(req_pool_indices)
            if bs > self.cuda_graph_kv_indices.shape[0]:
                raise ValueError(
                    "INT8 DCP graph metadata has fewer rows than verify queries"
                )
            self._init_int8_dcp_metadata(
                bs,
                req_pool_indices,
                seq_lens,
                self.cuda_graph_kv_indices[:bs],
                in_graph=True,
            )
            return
        if True:
            seq_lens = seq_lens[:bs]
            seq_lens_cpu = seq_lens_cpu[:bs] if seq_lens_cpu is not None else None

            if forward_mode.is_target_verify():
                seq_lens = seq_lens + self.num_draft_tokens
                if seq_lens_cpu is not None:
                    seq_lens_cpu = seq_lens_cpu + self.num_draft_tokens
            # draft_extend_v2 graph batches arrive with the padded q window
            # already included in seq_lens; use them as-is.

            # Tight block-table slice when the CPU mirror is free; static
            # bound otherwise (no D2H; kernel reads are capped by seq_lens_k).
            if seq_lens_cpu is not None:
                max_seqlen_pad = triton.cdiv(seq_lens_cpu.max().item(), PAGE_SIZE)
            else:
                max_seqlen_pad = self.cuda_graph_kv_indices.shape[1]

            if self.runner_ids.reads_are_translated:
                assert self.page_size == PAGE_SIZE
                # The plan's table reaches a verify's draft tail.
                self.runner_ids.copy_page_table(
                    plan, out=self.cuda_graph_kv_indices[:bs]
                )
            else:
                create_flashmla_kv_indices_triton[
                    (
                        bs,
                        get_num_kv_index_blocks_flashmla(
                            self.cuda_graph_kv_indices.stride(0), PAGE_SIZE
                        ),
                    )
                ](
                    self.req_to_token,
                    req_pool_indices[:bs],
                    seq_lens,
                    None,
                    self.cuda_graph_kv_indices,
                    self.req_to_token.stride(0),
                    self.cuda_graph_kv_indices.stride(0),
                )

            q_head_mult = (
                self.num_draft_tokens
                if forward_mode.is_target_verify() or forward_mode.is_draft_extend_v2()
                else 1
            )
            mla_metadata, num_splits = self._call_get_mla_metadata(
                seq_lens.to(torch.int32),
                q_head_mult * self.num_q_heads,
                1,
                is_fp8_kvcache=self.is_fp8_kvcache,
                **({"is_int8_kvcache": True} if self.is_int8_kvcache else {}),
            )

            from sglang.kernels.ops.attention.flash_mla_interface import (
                FlashMLASchedMeta,
            )

            seq_lens_k = None
            if not self.is_int8_kvcache and forward_mode.is_draft_extend_v2():
                seq_lens_k = self.cuda_graph_draft_extend_seq_lens_k[:bs]
                seq_lens_k.copy_(seq_lens)

            if self.is_int8_kvcache or isinstance(mla_metadata, FlashMLASchedMeta):
                self.forward_metadata = FlashMLADecodeMetadata(
                    mla_metadata,
                    num_splits,
                    self.cuda_graph_kv_indices[:bs, :max_seqlen_pad],
                    seq_lens_k,
                )
                return

            actual_num_sm_parts = mla_metadata.shape[0]
            assert actual_num_sm_parts <= self.cuda_graph_mla_metadata.shape[0], (
                f"num_sm_parts {actual_num_sm_parts} exceeds preallocated max "
                f"{self.cuda_graph_mla_metadata.shape[0]}"
            )

            if (
                self.cuda_graph_mla_metadata_view is None
                or actual_num_sm_parts != self.cuda_graph_mla_metadata_view.shape[0]
            ):
                if self.cuda_graph_mla_metadata_view is not None:
                    logger.warning(
                        f"num_sm_parts mismatch in CUDA Graph replay: "
                        f"capture={self.cuda_graph_mla_metadata_view.shape[0]}, "
                        f"replay={actual_num_sm_parts}. "
                        f"This may indicate batch size changed between capture and replay."
                    )
                self.cuda_graph_mla_metadata_view = self.cuda_graph_mla_metadata[
                    :actual_num_sm_parts
                ]
            # num_splits has shape (bs+1,) — always update for the current bs.
            self.cuda_graph_num_splits_view = self.cuda_graph_num_splits[: bs + 1]

            self.cuda_graph_mla_metadata[:actual_num_sm_parts].copy_(mla_metadata)
            self.cuda_graph_num_splits[: bs + 1].copy_(num_splits)

            self.forward_metadata = FlashMLADecodeMetadata(
                self.cuda_graph_mla_metadata_view,
                self.cuda_graph_num_splits_view,
                self.cuda_graph_kv_indices[:bs, :max_seqlen_pad],
                seq_lens_k,
            )

    def _init_int8_dcp_metadata(
        self, bs, req_pool_indices, seq_lens, block_table=None, *, in_graph=False
    ):
        from sglang.srt.layers.dcp.layout import get_dcp_lens

        # INT8 DCP is limited to the static pool (unified memory is rejected
        # by argument validation). Both the scheduler and kernel need local lengths.
        local_lens = get_dcp_lens(
            seq_lens[:bs], self.dcp_world_size, self.dcp_rank
        ).to(torch.int32)
        if block_table is None:
            width = triton.cdiv(
                triton.cdiv(self.max_context_len, self.dcp_world_size), PAGE_SIZE
            )
            block_table = self._eager_block_kv_indices(bs, max(1, width))
        if in_graph:
            # Replay updates the same storage that the decode graph captured.
            self.cuda_graph_dcp_seq_lens[:bs].copy_(local_lens)
            local_lens = self.cuda_graph_dcp_seq_lens[:bs]
        create_mla_kv_page_table_for_dcp[
            (bs, get_num_kv_index_blocks_flashmla(block_table.shape[1], PAGE_SIZE))
        ](
            self.req_to_token,
            req_pool_indices[:bs],
            local_lens,
            block_table,
            None,
            self.req_to_token.stride(0),
            block_table.stride(0),
            PHYSICAL_PAGE_SIZE=PAGE_SIZE,
            DCP_SIZE=self.dcp_world_size,
            DCP_RANK=self.dcp_rank,
            PAGES_PER_BLOCK=get_num_page_per_block_flashmla(PAGE_SIZE),
            HAS_V2P=False,
        )
        metadata, splits = self._call_get_mla_metadata(
            local_lens,
            self.num_q_heads * self.dcp_world_size,
            1,
            is_int8_kvcache=True,
        )
        self.forward_metadata = FlashMLADecodeMetadata(
            metadata, splits, block_table, local_lens
        )

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch):
        from sglang.kernels.ops.attention.flash_mla_interface import (
            FlashMLASchedMeta,
        )

        metadata = self.forward_metadata.flashmla_metadata
        if self.is_int8_kvcache or isinstance(metadata, FlashMLASchedMeta):
            # A warm-up call fills the schedule tensors. Capture must record
            # their creation so replay recomputes them for the new lengths.
            self.forward_metadata.flashmla_metadata = type(metadata)()

    def _forward_fp8_dcp(
        self, q, k, layer, forward_batch, save_kv_cache
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if k is not None and save_kv_cache:
            self.kv_layers.layer(layer.layer_id).store_mla(
                layer,
                KVWriteLoc.for_batch(forward_batch),
                k[..., : self.kv_lora_rank],
                k[..., self.kv_lora_rank :],
            )
        metadata = self.forward_metadata
        local_lens = metadata.seq_lens_k
        heads = layer.tp_q_head_num
        q = q.reshape(-1, 1, heads, layer.head_dim)
        rows = local_lens.numel()
        padding = q.shape[0] - rows
        if padding < 0:
            raise ValueError("FlashMLA FP8 DCP metadata has more rows than queries.")
        if rows == 0:
            return (
                q.new_zeros((padding, heads * layer.v_head_dim)),
                q.new_full((padding, heads), -torch.inf, dtype=torch.float32),
            )
        q = q[:rows]
        cache = self.kv_layers.read(layer.layer_id).key()
        scale = (
            layer.k_scale.reshape(1)
            if layer.k_scale is not None
            else q.new_ones((1,), dtype=torch.float32)
        )
        q_shape = q.shape
        q, _ = scaled_fp8_quant(q.reshape(-1, q_shape[-1]), scale)

        output, lse = self._call_flash_mla_with_kvcache(
            q=q.reshape(q_shape),
            k_cache=paged_view(cache, PAGE_SIZE),
            block_table=metadata.block_kv_indices,
            cache_seqlens=local_lens,
            head_dim_v=self.kv_lora_rank,
            tile_scheduler_metadata=metadata.flashmla_metadata,
            num_splits=metadata.num_splits,
            softmax_scale=layer.scaling,
            causal=True,
            descale_q=scale,
            descale_k=scale,
        )
        # An empty shard contributes zero probability mass in the DCP merge.
        empty = local_lens == 0
        output = output.reshape(-1, heads * layer.v_head_dim)
        lse = lse.reshape(-1, heads)
        output = torch.where(empty[:, None], 0.0, output)
        lse = torch.where(empty[:, None], -torch.inf, lse)
        if padding:
            output = torch.nn.functional.pad(output, (0, 0, 0, padding))
            lse = torch.nn.functional.pad(lse, (0, 0, 0, padding), value=-torch.inf)
        return output, lse

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
    ):
        if self.fp8_dcp:
            return self._forward_fp8_dcp(
                q, k, layer, forward_batch, save_kv_cache
            )

        if k is not None:
            assert v is not None
            if save_kv_cache:
                if self.is_int8_kvcache and self.dcp_world_size > 1:
                    # The split writer masks owners and translates locations on
                    # device; the combined-row writer rejects unresolved DCP locations.
                    self.kv_layers.layer(layer.layer_id).store_mla(
                        layer,
                        KVWriteLoc.for_batch(forward_batch),
                        k[..., : self.kv_lora_rank],
                        k[..., self.kv_lora_rank :],
                    )
                else:
                    self.kv_layers.layer(layer.layer_id).store(
                        layer,
                        KVWriteLoc.for_batch(forward_batch),
                        k,
                        v,
                    )
        bs = forward_batch.batch_size
        if self.is_int8_kvcache and self.dcp_world_size > 1:
            # Metadata is flattened to (request, query-position) for verify.
            bs = self.forward_metadata.seq_lens_k.numel()
        k_cache = self.kv_layers.read(layer.layer_id).key()

        if (
            self.is_int8_kvcache
            and self.dcp_world_size > 1
            and forward_batch.forward_mode.is_extend_without_speculative()
        ):
            return _dcp_dense_prefill(
                q.reshape(-1, layer.tp_q_head_num, layer.head_dim),
                k_cache.view(-1, PAGE_SIZE, 1, self.kv_cache_dim),
                self.forward_metadata.dcp_prefill_groups,
                layer.scaling,
                layer.v_head_dim,
            )

        reshape_q = q.view(bs, -1, layer.tp_q_head_num, layer.head_dim)
        if self.is_int8_kvcache:
            local_lens = (
                self.forward_metadata.seq_lens_k
                if self.dcp_world_size > 1
                else forward_batch.seq_lens.to(torch.int32)
            )
            if (
                self.dcp_world_size == 1
                and forward_batch.forward_mode.is_target_verify()
            ):
                local_lens = local_lens + self.num_draft_tokens
            o, lse = self._call_flash_mla_with_kvcache(
                q=reshape_q,
                k_cache=k_cache.view(-1, PAGE_SIZE, 1, 656),
                block_table=self.forward_metadata.block_kv_indices[:bs],
                cache_seqlens=local_lens,
                head_dim_v=self.kv_lora_rank,
                tile_scheduler_metadata=self.forward_metadata.flashmla_metadata,
                num_splits=self.forward_metadata.num_splits,
                softmax_scale=layer.scaling,
                causal=True,
                is_int8_kvcache=True,
            )
            if o.dtype != torch.bfloat16:
                raise RuntimeError("FlashMLA dense INT8 kernel must return BF16 output")
            if self.dcp_world_size > 1:
                # Empty shards can return uninitialized data, including NaNs.
                # Selection, rather than multiplication by zero, is required.
                empty = local_lens == 0
                o = torch.where(empty[:, None, None, None], 0.0, o)
                lse = torch.where(empty[:, None, None], -torch.inf, lse)
                return o.view(-1, layer.tp_q_head_num * layer.v_head_dim), lse
            return o.view(-1, layer.tp_q_head_num * layer.v_head_dim)
        if self.is_fp8_kvcache:
            assert self.dcp_world_size == 1, (
                "FlashMLA does not support DCP for FP8 kv cache"
            )
            if layer.k_scale is not None:
                q_scale = layer.k_scale
                descale_q = layer.k_scale.reshape(1)
                descale_k = layer.k_scale.reshape(1)
            else:
                q_scale = torch.ones((1,), dtype=torch.float32, device=reshape_q.device)
                descale_q = torch.ones(
                    (1,), dtype=torch.float32, device=reshape_q.device
                )
                descale_k = torch.ones(
                    (1,), dtype=torch.float32, device=reshape_q.device
                )

            q_shape = reshape_q.shape
            reshape_q_2d = reshape_q.reshape(-1, q_shape[-1])
            reshape_q_fp8_2d, _ = scaled_fp8_quant(reshape_q_2d, q_scale)
            reshape_q_fp8 = reshape_q_fp8_2d.reshape(q_shape)
            o, _ = self._call_flash_mla_with_kvcache(
                q=reshape_q_fp8,
                k_cache=paged_view(k_cache, PAGE_SIZE),
                block_table=self.forward_metadata.block_kv_indices[:bs],
                cache_seqlens=forward_batch.seq_lens.to(torch.int32),
                head_dim_v=self.kv_lora_rank,
                tile_scheduler_metadata=self.forward_metadata.flashmla_metadata,
                num_splits=self.forward_metadata.num_splits,
                softmax_scale=layer.scaling,
                causal=True,
                descale_q=descale_q,
                descale_k=descale_k,
            )

            return o.view(-1, layer.tp_q_head_num * layer.v_head_dim)
        else:
            # todo: need check all causal True or False?
            o, lse = self._call_flash_mla_with_kvcache(
                q=reshape_q,
                k_cache=paged_view(k_cache, PAGE_SIZE),
                block_table=self.forward_metadata.block_kv_indices[:bs],
                cache_seqlens=forward_batch.seq_lens.to(torch.int32),
                head_dim_v=self.kv_lora_rank,
                tile_scheduler_metadata=self.forward_metadata.flashmla_metadata,
                num_splits=self.forward_metadata.num_splits,
                softmax_scale=layer.scaling,
                causal=True,
            )
            o = o.view(-1, layer.tp_q_head_num * layer.v_head_dim)
            # TODO uniform output for forward_decode and forward_extend to
            # return tuple instead of single output
            # decode context parallel needs lse to correct attn_output via online softmax
            if get_parallel().dcp_enabled:
                return o, lse
            return o

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
    ):
        if self.fp8_dcp:
            return self._forward_fp8_dcp(
                q, k, layer, forward_batch, save_kv_cache
            )
        if self.is_int8_kvcache:
            if (
                forward_batch.forward_mode.is_target_verify()
                or self.dcp_world_size > 1
            ):
                return self.forward_decode(q, k, v, layer, forward_batch, save_kv_cache)
            if not forward_batch.forward_mode.is_extend_without_speculative():
                raise ValueError("Unsupported FlashMLA INT8 extend mode")
            if k is not None and save_kv_cache:
                self.kv_layers.layer(layer.layer_id).store(
                    layer, KVWriteLoc.for_batch(forward_batch), k, v
                )

            q = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
            k_cache = self.kv_layers.read(layer.layer_id).key()
            k_cache = k_cache.view(-1, PAGE_SIZE, 1, self.kv_cache_dim)
            block_table = self.forward_metadata.block_kv_indices
            seq_lens = forward_batch.seq_lens.to(torch.int32)
            output = q.new_empty((q.shape[0], layer.tp_q_head_num * layer.v_head_dim))

            offset = row = 0
            for query_len, requests in groupby(forward_batch.extend_seq_lens_cpu):
                batch_size = sum(1 for _ in requests)
                end_row = row + batch_size
                end_offset = offset + batch_size * query_len
                if query_len:
                    _flashmla_int8_causal(
                        q[offset:end_offset].view(
                            batch_size, query_len, layer.tp_q_head_num, layer.head_dim
                        ),
                        k_cache,
                        block_table[row:end_row],
                        seq_lens[row:end_row],
                        layer.scaling,
                        out=output[offset:end_offset].view(
                            batch_size, query_len, layer.tp_q_head_num, layer.v_head_dim
                        ),
                    )
                row, offset = end_row, end_offset
            return output
        if forward_batch.forward_mode == ForwardMode.EXTEND:
            return super().forward_extend(q, k, v, layer, forward_batch, save_kv_cache)
        else:
            # target_verify / draft_extend_v2: fixed-q decode-style kernel.

            if k is not None:
                assert v is not None
                if save_kv_cache:
                    self.kv_layers.layer(layer.layer_id).store(
                        layer, KVWriteLoc.for_batch(forward_batch), k, v
                    )

            bs = forward_batch.batch_size
            k_cache = self.kv_layers.read(layer.layer_id).key()

            if forward_batch.forward_mode.is_draft_extend_v2():
                # prepare_for_draft_extend always emits the fixed q window.
                window = self.num_draft_tokens
                q_3d = q.view(-1, layer.tp_q_head_num, layer.head_dim)
                assert q_3d.shape[0] == bs * window
                reshape_q = q_3d.view(bs, window, *q_3d.shape[1:])
                cache_seqlens = self.forward_metadata.seq_lens_k
            else:
                reshape_q = q.view(bs, -1, layer.tp_q_head_num, layer.head_dim)
                cache_seqlens = (
                    forward_batch.seq_lens.to(torch.int32) + self.num_draft_tokens
                )
            if self.is_fp8_kvcache:
                if layer.k_scale is not None:
                    q_scale = layer.k_scale
                    descale_q = layer.k_scale.reshape(1)
                    descale_k = layer.k_scale.reshape(1)
                else:
                    q_scale = torch.ones(
                        (1,), dtype=torch.float32, device=reshape_q.device
                    )
                    descale_q = torch.ones(
                        (1,), dtype=torch.float32, device=reshape_q.device
                    )
                    descale_k = torch.ones(
                        (1,), dtype=torch.float32, device=reshape_q.device
                    )

                q_shape = reshape_q.shape
                reshape_q_2d = reshape_q.reshape(-1, q_shape[-1])
                reshape_q_fp8_2d, _ = scaled_fp8_quant(reshape_q_2d, q_scale)
                reshape_q_fp8 = reshape_q_fp8_2d.reshape(q_shape)
                o, _ = self._call_flash_mla_with_kvcache(
                    q=reshape_q_fp8,
                    k_cache=paged_view(k_cache, PAGE_SIZE),
                    block_table=self.forward_metadata.block_kv_indices[:bs],
                    cache_seqlens=cache_seqlens,
                    head_dim_v=self.kv_lora_rank,
                    tile_scheduler_metadata=self.forward_metadata.flashmla_metadata,
                    num_splits=self.forward_metadata.num_splits,
                    softmax_scale=layer.scaling,
                    causal=True,
                    descale_q=descale_q,
                    descale_k=descale_k,
                )
            else:
                o, _ = self._call_flash_mla_with_kvcache(
                    q=reshape_q,
                    k_cache=paged_view(k_cache, PAGE_SIZE),
                    block_table=self.forward_metadata.block_kv_indices[:bs],
                    cache_seqlens=cache_seqlens,
                    head_dim_v=self.kv_lora_rank,
                    tile_scheduler_metadata=self.forward_metadata.flashmla_metadata,
                    num_splits=self.forward_metadata.num_splits,
                    softmax_scale=layer.scaling,
                    causal=True,
                )
            return o.view(-1, layer.tp_q_head_num * layer.v_head_dim)


class FlashMLAMultiStepDraftBackend:
    # Read by decide_needs_cpu_seq_lens (getattr defaults missing flags to True).
    needs_cpu_seq_lens: bool = False

    def __init__(
        self,
        model_runner: ModelRunner,
        topk: int,
        speculative_num_steps: int,
    ):
        if topk > 1:
            raise ValueError(
                "Currently FlashMLA only supports topk=1 for speculative decoding"
            )
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        self.runner_ids = model_runner.runner_ids
        max_bs = model_runner.req_to_token_pool.size * self.topk
        self.kv_indptr = torch.zeros(
            (
                self.speculative_num_steps,
                max_bs + 1,
            ),
            dtype=torch.int32,
            device=model_runner.device,
        )

        self.attn_backends = []
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends.append(
                FlashMLABackend(
                    model_runner,
                    skip_prefill=True,
                    kv_indptr_buf=self.kv_indptr[i],
                    kv_last_page_len_buf=None,
                )
            )

    def common_template(
        self,
        forward_batch: ForwardBatch,
        call_fn: Callable,
    ):
        assert forward_batch.spec_info is not None

        for i in range(self.speculative_num_steps - 1):
            call_fn(i, forward_batch)

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        def call_fn(i, forward_batch):
            assert forward_batch.spec_info is not None
            self.attn_backends[i].init_forward_metadata(forward_batch)

        self.common_template(forward_batch, call_fn)

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends[i].init_cuda_graph_state(
                max_bs, max_num_tokens, block_kv_indices=None
            )

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        from sglang.srt.model_executor.forward_batch_info import build_inner_fb_view
        from sglang.srt.model_executor.forward_mode import ForwardMode

        inner_fb = build_inner_fb_view(
            forward_batch,
            bs=forward_batch.batch_size,
            forward_mode=ForwardMode.DECODE,
        )

        def call_fn(i, _forward_batch):
            self.attn_backends[i].init_forward_metadata_out_graph(
                inner_fb, in_capture=in_capture
            )

        self.common_template(forward_batch, call_fn)

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        for attn_backend in self.attn_backends:
            attn_backend.init_forward_metadata_in_graph(forward_batch)
