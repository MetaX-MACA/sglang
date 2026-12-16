# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""Adapt the existing QSA cache to the external paged attention kernel."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_indices(
    indices,
    lengths,
    row_to_sequence,
    packed,
    input_stride: tl.constexpr,
    output_stride: tl.constexpr,
    topk: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    sequence = tl.load(row_to_sequence + row)
    length = tl.load(lengths + sequence)
    positions = tl.load(indices + row * input_stride + columns, columns < topk, -1)
    valid = (columns < topk) & (positions >= 0) & (positions < length)
    # SGLang's QSA expansion emits valid selections first, then -1 padding.
    tl.store(
        packed + row * output_stride + columns,
        tl.where(valid, positions, -1),
        columns < topk,
    )
    count = tl.sum(valid.to(tl.int32), 0)
    # The wheel expects the valid count in the last column.
    tl.store(packed + row * output_stride + topk, count)


class QSAPagedAttention:
    """Adapter for qwen_sparse_attn's BF16, default-scale paged GQA contract."""

    def __init__(self):
        from qwen_sparse_attn import qsa_sparse_paged_attention

        self.kernel = qsa_sparse_paged_attention

    def __call__(
        self,
        q,
        k,
        v,
        indices,
        metadata,
        req_to_token,
        *,
        page_size,
        scaling,
        compress_ratio,
        use_prefill_config,
    ):
        if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
            raise ValueError("External QSA requires BF16 Q/K/V cache")
        if abs(scaling - q.shape[-1] ** -0.5) > 1e-8:
            raise ValueError("External QSA only supports the default attention scale")
        if k.shape[0] % page_size:
            raise ValueError("External QSA requires a page-aligned KV pool")
        rows, topk = indices.shape
        if rows == 0:
            return torch.empty_like(q)
        indices = indices.to(torch.int32).contiguous()
        # Each query row uses its sequence length to mask future positions.
        row_to_sequence = (
            metadata.token_to_batch_idx[:rows].to(torch.int32).contiguous()
        )
        packed = torch.empty((rows, topk + 1), dtype=torch.int32, device=q.device)
        _pack_indices[(rows,)](
            indices,
            metadata.sequence_lengths,
            row_to_sequence,
            packed,
            indices.stride(0),
            packed.stride(0),
            topk,
            BLOCK=triton.next_power_of_2(topk),
            num_warps=8,
        )
        if metadata.is_cuda_graph:
            # Graph metadata's token_slot_table is a dummy; use the live request
            # map. These GPU operations are recorded and refreshed on replay.
            slots = req_to_token
            token_to_req = (
                metadata.row_req_pool_indices.index_select(0, row_to_sequence.long())
                .to(torch.int32)
                .contiguous()
            )
        else:
            # Eager metadata already contains the batch-local slot table.
            slots = metadata.token_slot_table
            token_to_req = row_to_sequence
        # Convert physical token slots to the page IDs expected by the wheel.
        block_table = (
            torch.div(slots[:, ::page_size], page_size, rounding_mode="floor")
            .to(torch.int32)
            .contiguous()
        )
        # A singleton dimension can be contiguous with a non-unit stride.
        # The wheel explicitly requires stride(1)==1 even for one-page tables.
        if block_table.stride(1) != 1:
            canonical = torch.empty(
                block_table.shape, device=q.device, dtype=torch.int32
            )
            canonical.copy_(block_table)
            block_table = canonical
        heads, dim = k.shape[1:]
        k_pages = k.view(-1, page_size, heads, dim)
        v_pages = v.view(-1, page_size, heads, dim)
        # The supplied wheel currently accepts one KV head per launch. Split
        # GQA groups without copying the large paged cache.
        outputs = []
        group_size = q.shape[1] // heads
        for head in range(heads):
            start = head * group_size
            end = start + group_size
            outputs.append(
                self.kernel(
                    q=q[:, start:end].contiguous(),
                    k_cache=k_pages[:, :, head : head + 1],
                    v_cache=v_pages[:, :, head : head + 1],
                    logical_indices=packed,
                    block_table=block_table,
                    token_to_req=token_to_req,
                    use_prefill_config=use_prefill_config,
                    compress_ratio=compress_ratio,
                    selection_count_hint=topk,
                )
            )
        return outputs[0] if heads == 1 else torch.cat(outputs, dim=1)
