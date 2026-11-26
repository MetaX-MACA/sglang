"""DSV4 layer placement and peer-KV eligibility for decode context parallelism."""

import os

from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_memory,
    get_model,
    get_parallel,
    get_platform,
    get_spec,
    process_model_config,
)

LOCAL_HOT_KV_RATIOS = (0, 128)
_LOCAL_HOT_KV_REQUESTED = os.environ.get("W48_EXPERIMENT_LOCAL_HOT_KV") == "1"


def use_dsv4_local_hot_kv() -> bool:
    """Replicate SWA-only/C128 layers while C4 remains DCP-sharded."""
    if not _LOCAL_HOT_KV_REQUESTED or not get_platform().is_maca:
        return False
    parallel = get_parallel()
    disagg = get_disagg()
    if (
        parallel.attn_dcp_size <= 1
        or parallel.attn_tp_size % parallel.attn_dcp_size != 0
        or parallel.nnodes != 1
        or parallel.pp_size != 1
        or parallel.dcp_comm_backend != "a2a"
        or get_model().kv_cache_dtype != "int8"
        or get_memory().enable_hierarchical_cache
        or get_exec().features.enable_memory_saver
        or get_spec().speculative_algorithm != "DSPARK"
        or disagg.disaggregation_mode != "decode"
        or disagg.disaggregation_transfer_backend != "fake"
        or disagg.disaggregation_decode_host_receive_threshold != 1
    ):
        return False
    return getattr(process_model_config().hf_config, "model_type", None) == "deepseek_v4"


def can_use_dsv4_peer_kv(pool_layout=None) -> bool:
    """Check layout and device compatibility for peer KV and its projection."""
    parallel = get_parallel()
    world = parallel.attn_dcp_size
    if world <= 1 or parallel.attn_tp_size != world or 64 % world:
        return False
    config = process_model_config().hf_config
    # The direct merge uses 64 heads of width 512; the peer projection
    # applies inverse RoPE to the final 64 elements of each head.
    if not (
        getattr(config, "model_type", None) == "deepseek_v4"
        and getattr(config, "num_attention_heads", None) == 64
        and getattr(config, "head_dim", None) == 512
        and getattr(config, "qk_rope_head_dim", None) == 64
    ):
        return False

    from sglang.srt.layers.dcp.peer_kv import group_has_peer_access

    return group_has_peer_access(parallel.dcp_group, pool_layout)


def grouped_verify_width() -> int | None:
    """The peer FlashMLA grouped path is qualified for a six-token verify window."""
    width = get_spec().speculative_num_draft_tokens
    if width == 6 and get_exec().graph.cuda_graph_config.decode.backend != Backend.DISABLED:
        return width
    return None
