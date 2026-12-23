# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""Adapt the existing QSA cache to the external paged attention kernel."""

import torch
import triton
import triton.language as tl

from .int8_kv import gather_int8_kv, packed_head_dim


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
    RENUMBER: tl.constexpr = False,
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
        tl.where(valid, columns if RENUMBER else positions, -1),
        columns < topk,
    )
    count = tl.sum(valid.to(tl.int32), 0)
    # The wheel expects the valid count in the last column.
    tl.store(packed + row * output_stride + topk, count)


def _stage_int8_pages(
    k,
    v,
    dim,
    block_table,
    token_to_req,
    indices,
    metadata,
    page_size,
    use_prefill_config,
    seq_lens_cpu,
):
    device = k.device
    if use_prefill_config:
        # Queries of a prefill chunk share context. Decode each live page once.
        lengths = (
            metadata.sequence_lengths.tolist() if seq_lens_cpu is None else seq_lens_cpu
        )
        counts = [triton.cdiv(int(n), page_size) for n in lengths]
        pages = torch.cat([block_table[i, :count] for i, count in enumerate(counts)])
        offsets = [0]
        for count in counts[:-1]:
            offsets.append(offsets[-1] + count)
        slots = pages.to(torch.int64)[:, None] * page_size + torch.arange(
            page_size, device=device
        )
        table = torch.tensor(offsets, device=device, dtype=torch.int32)[
            :, None
        ] + torch.arange(max(counts), device=device, dtype=torch.int32)
    else:
        # Only selected K/V is needed for decode and verification. A fixed
        # page-aligned stride per query makes this layout safe for graph replay.
        rows, topk = indices.shape
        pages_per_row = triton.cdiv(topk, page_size)
        positions = torch.nn.functional.pad(
            indices, (0, pages_per_row * page_size - topk), value=-1
        )
        row_to_sequence = metadata.token_to_batch_idx[:rows].long()
        lengths = metadata.sequence_lengths.index_select(0, row_to_sequence)
        valid = (positions >= 0) & (positions < lengths[:, None])
        safe = torch.where(valid, positions, 0)
        pages = block_table[token_to_req.long()[:, None], (safe // page_size).long()]
        slots = torch.where(
            valid, pages.to(torch.int64) * page_size + safe % page_size, -1
        )
        table = torch.arange(
            rows * pages_per_row, device=device, dtype=torch.int32
        ).view(rows, -1)
        token_to_req = torch.arange(rows, device=device, dtype=torch.int32)
    k, v = gather_int8_kv(k, v, slots, dim)
    return k, v, table, token_to_req


class QSAPagedAttention:
    """Adapter for qwen_sparse_attn's BF16, default-scale paged GQA contract."""

    def __init__(self):
        from qwen_sparse_attn import qsa_sparse_paged_attention
        from sglang.srt.runtime_context import get_context, get_spec

        self.kernel = qsa_sparse_paged_attention
        self._graph_pages = None
        # Standalone adapters may have no runtime config. Only speculative
        # request rows reserve enough space for full-page graph mappings.
        if (
            get_context().is_config_namespace_published("spec")
            and get_spec().speculative_algorithm is not None
        ):
            from ..performance.qwen4.decode.qsa_graph_pages import GraphPageLookup

            self._graph_pages = GraphPageLookup()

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
        seq_lens_cpu=None,
    ):
        int8_kv = k.dtype == torch.int8
        if (
            q.dtype != torch.bfloat16
            or v.dtype != k.dtype
            or k.dtype not in (torch.int8, q.dtype)
        ):
            raise ValueError("QSA requires BF16 queries and BF16 or scaled INT8 KV")
        if int8_kv and k.shape[-1] != packed_head_dim(q.shape[-1]):
            raise ValueError("QSA INT8 KV rows must include their group scales")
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
            RENUMBER=int8_kv and not use_prefill_config,
            num_warps=8,
        )
        block_table = None
        if (
            self._graph_pages is not None
            and metadata.is_cuda_graph
            and not (int8_kv or use_prefill_config)
        ):
            block_table = self._graph_pages(metadata, req_to_token, page_size)
        token_to_req = row_to_sequence
        if block_table is None:
            if metadata.is_cuda_graph:
                slots = req_to_token
                token_to_req = (
                    metadata.row_req_pool_indices.index_select(
                        0, row_to_sequence.long()
                    )
                    .to(torch.int32)
                    .contiguous()
                )
            else:
                slots = metadata.token_slot_table
            block_table = (
                torch.div(slots[:, ::page_size], page_size, rounding_mode="floor")
                .to(torch.int32)
                .contiguous()
            )
        if int8_kv:
            k, v, block_table, token_to_req = _stage_int8_pages(
                k,
                v,
                q.shape[-1],
                block_table,
                token_to_req,
                indices,
                metadata,
                page_size,
                use_prefill_config,
                seq_lens_cpu,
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
