"""Admission and SWA ownership for native DS41 PD Decode prefix caching."""


def uses_swa_tail_prealloc(pool, allocator) -> bool:
    # Lazy imports: SWA components also use this module during cache construction.
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

    return (
        isinstance(pool, (SWAKVPool, DeepSeekV4TokenToKVPool))
        and allocator.page_size > 1
        and callable(getattr(allocator, "alloc_extend_swa_tail", None))
    )


def decode_retransfers_swa_tail(pool, allocator) -> bool:
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
    from sglang.srt.runtime_context import get_disagg

    disagg = get_disagg()
    return (
        type(pool) is DeepSeekV4TokenToKVPool
        and disagg.disaggregation_mode == "decode"
        and disagg.disaggregation_decode_enable_radix_cache
        and uses_swa_tail_prealloc(pool, allocator)
    )


def validate_dsv41_decode_radix(model_config, pool, allocator) -> None:
    """Validate native C1/C2 prefix reuse on the Decode worker.

    Persistent KV and packed indexer/scales share FULL page ids. The existing
    PD protocol sends their suffix and independently transfers target/draft SWA
    plus request-private pending-pair state.
    """
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
    from sglang.srt.runtime_context import get_exec, get_memory, get_parallel

    memory, parallel, features = get_memory(), get_parallel(), get_exec().features
    if (
        getattr(model_config.hf_config, "model_type", None) != "deepseek_v41"
        or type(pool) is not DeepSeekV4TokenToKVPool
        or pool.kv_layout is not KVLayout.V4
        or getattr(pool, "_unified_kv", False)
        or set(pool.compression_ratios) != {0, 1, 2}
        or pool.page_size != 256
        or pool.request_window is not None
        or pool.swa_req_ring_size is not None
        or not uses_swa_tail_prealloc(pool, allocator)
    ):
        raise ValueError(
            "DS41 decode radix cache requires native V4-layout C1/C2 page256 "
            "pools with a fresh SWA tail allocator."
        )
    if (
        memory.enable_hierarchical_cache
        or memory.disable_radix_cache
        or memory.enable_unified_memory
        or memory.enable_unified_cache_external_linker
        or memory.enable_hisparse
        or parallel.pp_size != 1
        or parallel.attn_cp_size != 1
        or parallel.dcp_enabled
        or features.enable_encoder_swa_bounded_replay
        or features.enable_decoder_swa_bounded_replay
    ):
        raise ValueError(
            "DS41 decode radix cache requires CP1/PP1/DCP1, "
            "radix enabled and decode-side replay disabled; unified "
            "memory, Host HiCache, external linkers and HiSparse are unsupported."
        )
