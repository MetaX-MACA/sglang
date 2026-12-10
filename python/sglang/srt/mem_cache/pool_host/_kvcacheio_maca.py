# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""Use device pointer tables for MACA's legacy per-layer host transfers.

The tensor-based wheel entry points dereference raw CPU addresses. Registered
mmap/shm buffers can have distinct device aliases; the same wheel's all-layer
entry points accept those aliases explicitly without changing the copied bytes.
"""

from sgl_kernel import kvcacheio


def _tables(src, dst):
    from sglang.srt.mem_cache.pool_host.common import make_kernel_ptr_table

    device = dst[0].device if dst[0].is_cuda else src[0].device
    return (
        make_kernel_ptr_table(src, device, host_memory_registered=True),
        make_kernel_ptr_table(dst, device, host_memory_registered=True),
    )


def transfer_kv_per_layer_mla(
    src,
    dst,
    src_indices,
    dst_indices,
    item_size,
    block_quota=None,
    num_warps_per_block=32,
):
    if src_indices.numel() == 0:
        return
    src_table, dst_table = _tables([src], [dst])
    if block_quota is None:
        block_quota = kvcacheio._default_mla_block_quota()
    kvcacheio.transfer_kv_all_layer_mla(
        src_table,
        dst_table,
        src_indices,
        dst_indices,
        item_size,
        1,
        block_quota=block_quota,
        num_warps_per_block=num_warps_per_block,
    )


def _page_first_rows(indices, layer_id, item_size, layout_dim):
    if layout_dim % item_size:
        raise ValueError("Page-first layer stride must be a multiple of the item size")
    return indices * (layout_dim // item_size) + layer_id


def transfer_kv_per_layer_mla_pf_lf(
    src,
    dst,
    src_indices,
    dst_indices,
    layer_id,
    item_size,
    src_layout_dim,
    block_quota=None,
    num_warps_per_block=32,
):
    transfer_kv_per_layer_mla(
        src,
        dst,
        _page_first_rows(src_indices, layer_id, item_size, src_layout_dim),
        dst_indices,
        item_size,
        block_quota,
        num_warps_per_block,
    )
