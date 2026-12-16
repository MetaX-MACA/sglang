"""Row-mask helpers for MACA unique-slot FP8 KV dequantization."""

from typing import Tuple

import torch
import triton
import triton.language as tl


def mark_selected_kv_rows(
    topk_indices: torch.Tensor,
    page_table_1_flattened: torch.Tensor,
    kv_token_capacity: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Flag logical KV rows referenced by ragged top-k without a host sync."""
    num_rows = page_table_1_flattened.shape[0]
    flat_topk = topk_indices.contiguous().view(-1)
    sanitized_topk = torch.empty_like(flat_topk)
    row_mask = torch.zeros(num_rows, dtype=torch.int8, device=flat_topk.device)
    num_indices = flat_topk.numel()
    if num_indices > 0:
        block = 1024
        _mark_selected_kv_rows_kernel[(triton.cdiv(num_indices, block),)](
            flat_topk,
            sanitized_topk,
            page_table_1_flattened,
            row_mask,
            num_indices,
            num_rows,
            kv_token_capacity,
            BLOCK=block,
        )
    return row_mask, sanitized_topk.view_as(topk_indices)


@triton.jit
def _mark_selected_kv_rows_kernel(
    topk_ptr,
    out_topk_ptr,
    page_table_ptr,
    row_mask_ptr,
    num_indices,
    num_rows,
    kv_token_capacity,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_range = offs < num_indices
    idx = tl.load(topk_ptr + offs, mask=in_range, other=-1)
    ok = in_range & (idx >= 0) & (idx < num_rows)
    phys = tl.load(page_table_ptr + idx, mask=ok, other=-1)
    ok = ok & (phys >= 0) & (phys < kv_token_capacity)
    tl.store(row_mask_ptr + idx, 1, mask=ok)
    tl.store(out_topk_ptr + offs, tl.where(ok, idx, -1), mask=in_range)


def build_request_shared_dequant_tables(
    page_table_1: torch.Tensor,
    queries_per_request: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build row-masked tables for query-expanded decode/verify slots."""
    num_q, topk = page_table_1.shape
    assert queries_per_request >= 1 and num_q % queries_per_request == 0
    num_req = num_q // queries_per_request
    flat = page_table_1.reshape(-1)
    safe_req = torch.empty_like(flat)
    row_mask = torch.empty(flat.numel(), dtype=torch.int8, device=flat.device)
    local = torch.empty_like(flat)
    block = 1024
    _build_request_shared_dequant_tables_kernel[
        (num_q, triton.cdiv(topk, block))
    ](
        flat,
        safe_req,
        row_mask,
        local,
        topk,
        queries_per_request,
        BLOCK=block,
    )
    return safe_req, row_mask, local.view_as(page_table_1)


@triton.jit
def _build_request_shared_dequant_tables_kernel(
    page_table_ptr,
    safe_req_ptr,
    row_mask_ptr,
    local_ptr,
    topk,
    queries_per_request,
    BLOCK: tl.constexpr,
):
    q = tl.program_id(0)
    req = q // queries_per_request
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_range = offs < topk
    slot = tl.load(page_table_ptr + q * topk + offs, mask=in_range, other=-1)
    ok = in_range & (slot >= 0)
    first_q = req * queries_per_request
    first_slot = tl.load(
        page_table_ptr + first_q * topk + offs, mask=in_range, other=-1
    )
    shared = ok & (slot == first_slot)
    local_index = tl.where(shared, first_q * topk + offs, q * topk + offs)
    tl.store(
        local_ptr + q * topk + offs,
        tl.where(ok, local_index, -1),
        mask=in_range,
    )
    compute = ok & ((q == first_q) | ~shared)
    tl.store(safe_req_ptr + q * topk + offs, tl.where(compute, slot, 0), mask=in_range)
    tl.store(row_mask_ptr + q * topk + offs, compute.to(tl.int8), mask=in_range)
