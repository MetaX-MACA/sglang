"""CP8 sparse attention and BF16 output layout. W128 scales stay with native linear."""


def token_major_wo(
    original,
    o,
    wo_a,
    is_decode,
    is_target_verify=False,
    fuse_mxfp8_quant=False,
    is_prefill=False,
    fast_path=False,
    fp8_grid=False,
    emit_fp8=False,
):
    import torch

    if (
        not fp8_grid
        and not emit_fp8
        and is_prefill
        and fast_path
        and not is_decode
        and not is_target_verify
        and not fuse_mxfp8_quant
        and 8 <= o.shape[0] <= 2048
        and o.shape[0] % 8 == 0
        and o.shape[1:] == (8, 4096)
        and wo_a.shape == (8, 1024, 4096)
        and o.dtype == wo_a.dtype == torch.bfloat16
        and o.is_contiguous()
        and wo_a.is_contiguous()
        and not torch.is_grad_enabled()
    ):
        out = o.new_empty((len(o), 8, 1024))
        torch.bmm(o.transpose(0, 1), wo_a.transpose(1, 2), out=out.transpose(0, 1))
        return out
    return original(
        o,
        wo_a,
        is_decode,
        is_target_verify,
        fuse_mxfp8_quant,
        is_prefill,
        fast_path,
        fp8_grid,
        emit_fp8,
    )


def sparse_prefill(original, backend, forward_batch, *, num_qo_tokens):
    # S1's CP gate is SM90-only. Preserve all of its enabled routes and
    # leave the zero-row page-index probe on the native path.
    enabled = original(backend, forward_batch, num_qo_tokens=num_qo_tokens)
    if enabled or not 200 <= num_qo_tokens <= 6144:
        return enabled

    import torch
    from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import (
        use_dsv4_q8kv8_sparse_prefill,
    )
    from sglang.srt.layers.cp.interleave import InterleaveContextParallelMetadata
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.runtime_context import get_disagg, get_parallel, get_platform

    if (
        not get_platform().is_maca
        or get_disagg().disaggregation_mode != "prefill"
        or not backend.is_dsv41
        or backend.is_dspark_draft
        or backend.mega_attn
        or backend.trtllm_attn
        or backend.hisparse_coordinator is not None
        or backend.forward_metadata.late_layer_tail is not None
        or not forward_batch.forward_mode.is_extend_without_speculative()
        or torch.is_grad_enabled()
        or torch.cuda.is_current_stream_capturing()
        or use_dsv4_q8kv8_sparse_prefill(backend.dsv4_prefill_backend)
    ):
        return False

    par = get_parallel()
    pool = backend.token_to_kv_pool
    meta = forward_batch.attn_cp_metadata
    return (
        par.tp_size == par.attn_cp_size == 8
        and par.attn_tp_size == 1
        and pool.request_window is None
        and pool.dtype == torch.float8_e4m3fn
        and isinstance(meta, InterleaveContextParallelMetadata)
        and meta.local_index is None
        and is_cp_active(forward_batch)
        and "C600-U" in torch.cuda.get_device_name(backend.device)
    )


def around_hooks():
    yield (
        "sglang.srt.layers.attention.deepseek_v4_backend.DeepseekV4AttnBackend._use_sparse_prefill",
        sparse_prefill,
    )
    yield "sglang.srt.models.deepseek_v4._apply_wo_a_bf16_matmul", token_major_wo
