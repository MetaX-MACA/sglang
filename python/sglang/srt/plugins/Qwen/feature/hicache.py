"""Use the native QSA indexer and Mamba slot buffers for Mooncake I/O."""

from copy import copy
from functools import partial

from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.plugins.hook_registry import HookType

_STORE = "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store.MooncakeStore"


def component_keys(original, self, page_keys, transfer):
    pool = getattr(self, "registered_pools", {}).get(transfer.name)
    if (
        transfer.name == PoolName.INDEXER
        and getattr(pool, "pool_name", None) == "qsa_indexer"
    ):
        return [f"{key}_{self.mha_suffix}_qsa_indexer" for key in page_keys], 1

    keys, width = original(self, page_keys, transfer)
    if transfer.name != PoolName.MAMBA or not getattr(pool, "slot_state_buffers", None):
        return keys, width

    # Keep the native temporal/conv keys, including the conv-only case.
    # Slot buffers follow them in the order used by _iter_page_tensors.
    expanded = []
    count = len(pool.slot_state_buffers)
    for i, key in enumerate(page_keys):
        expanded.extend(keys[i * width : (i + 1) * width])
        expanded.extend(f"{key}_{self.mha_suffix}_ple_{j}" for j in range(count))
    return expanded, width + count


def _page_meta(pool, indices):
    pointers, sizes = [], []
    for index in indices.tolist():
        for tensor in pool._iter_page_tensors(index):
            if not tensor.numel():
                continue
            if not tensor.is_contiguous():
                raise ValueError("Mooncake requires contiguous Mamba page components")
            pointers.append(tensor.data_ptr())
            sizes.append(tensor.nbytes)
    return pointers, sizes


def buffer_meta(original, self, host_pool, *args, **kwargs):
    if (
        host_pool is self.registered_pools.get(PoolName.MAMBA)
        and getattr(host_pool, "slot_state_buffers", None)
        and host_pool.layout in ("page_first", "page_first_direct")
        and host_pool.page_size == 1
    ):
        # Restrict multi-object slot metadata to Mooncake. Other stores keep
        # their own layout checks. The view shares all registered allocations.
        view = copy(host_pool)
        view.get_page_buffer_meta = partial(_page_meta, host_pool)
        host_pool = view
    return original(self, host_pool, *args, **kwargs)


def hooks():
    return (
        (f"{_STORE}._get_hybrid_page_component_keys", component_keys, HookType.AROUND),
        (f"{_STORE}._build_pool_buffer_meta", buffer_meta, HookType.AROUND),
    )
