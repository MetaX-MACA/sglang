"""Reuse an unchanged compressed KV workspace across consecutive Prefill consumer layers."""

import torch
from ds41_c600u_prefill.attn import warm_prefill
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.srt.runtime_context import get_parallel


def gather(
    original, backend, batch, pool, cache, layer, ratio, extra, ids, page, front, back
):
    if not hasattr(backend, "sparse_prefill_workspace"):
        # S1 already owns the compressed gather in its per-ratio KV buffer.
        return original(
            backend, batch, pool, cache, layer, ratio, extra, ids, page, front, back
        )
    if (
        ratio != 2
        or not 2 <= layer <= 19
        or front is None
        or cache.num_reqs < 1
        or batch.attn_cp_metadata is None
        or not batch.forward_mode.is_extend_without_speculative()
        or get_parallel().attn_cp_size != 8
        or torch.cuda.is_current_stream_capturing()
        or pool.layer_transfer_counter is not None
        or backend.hisparse_coordinator is not None
        or not extra.is_contiguous()
        or not ids.is_contiguous()
        or not front.is_contiguous()
        or not back.is_contiguous()
    ):
        return original(
            backend, batch, pool, cache, layer, ratio, extra, ids, page, front, back
        )
    layout = pool.get_extra_key_layout(layer)
    if KVLayout.parse(layout) is not KVLayout.V4 or extra.dtype not in (
        torch.uint8,
        warm_prefill.kv.fp8_dtype,
    ):
        return original(
            backend, batch, pool, cache, layer, ratio, extra, ids, page, front, back
        )
    source = pool.source_layer_of(layer)
    generation = backend.sparse_prefill_workspace.generation
    key = (
        source,
        extra.data_ptr(),
        extra.stride(),
        extra.shape,
        page,
        front.data_ptr(),
        front.shape,
        front.stride(),
        torch.cuda.current_stream().cuda_stream,
        layout,
    )
    previous = getattr(cache, "_cp8_shared_kv", None)
    reuse = (
        layer != source
        and previous is not None
        and previous[0] == generation - 1
        and previous[1] == layer - 1
        and previous[2] is ids
        and previous[3] == key
    )
    if not reuse:
        read(extra, ids, page, front, layout, True)
    cache._cp8_shared_kv = generation, layer, ids, key
    read(
        pool.get_swa_key_buffer_radix(layer),
        cache.swa_token_ids,
        cache.swa_page_size,
        back,
        pool.get_swa_key_layout(),
        True,
    )
    return reuse


def read(storage, slots, page, out, layout, narrow):
    from . import vector_read

    if (
        KVLayout.parse(layout) is KVLayout.V4
        and out.dtype == torch.bfloat16
        and out.is_contiguous()
        and slots.is_contiguous()
        and storage.is_contiguous()
        and storage.ndim == 2
        and storage.element_size() == 1
        and storage.dtype in (torch.uint8, warm_prefill.kv.fp8_dtype)
        and page in (128, 256)
        and out.shape == (slots.numel(), 1, 512)
    ):
        if slots.numel():
            vector_read.read(storage, slots, page, out, 16, 4)
        return
    warm_prefill.read_paged(storage, slots, page_size=page, out=out, layout=layout)
