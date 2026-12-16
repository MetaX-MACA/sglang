"""
MC3-17873 / MC3-18097: paged FA3 KV on MetaX.

FP8 E4M3 KV: use flash_attn_3 for decode and reuse packed query metadata for
paged prefill, top-k=1 target verify, and draft extend.

BF16 KV: tag the phase on the way in, then route the backend's paged
``flash_attn_with_kvcache`` call to the plain ``flash_attn`` kernels.

Both dtypes share one hook per backend entry point, so the registry no longer
stacks two AROUND hooks on the same method.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import TYPE_CHECKING, Optional

import torch
import torch.nn.functional as F
from sgl_kernel import merge_state_v2

from sglang.srt.layers.attention.flashattention_backend import merge_state_v2_wrapper
from sglang.srt.layers.cp.base import CPAttentionBackendKind, get_cp_strategy
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.memory_pool import (
    KVWriteLoc,
    window_write_locs,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.plugins.hook_registry import HookType
from sglang.srt.utils import is_maca

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

_BACKEND = "sglang.srt.layers.attention.flashattention_backend.FlashAttentionBackend"
_PAGED_ATTENTION = (
    "sglang.kernels.ops.attention.flash_attention_v3.flash_attn_with_kvcache"
)

# Carry the phase and the host-side KV bound through the native forward method.
_PAGED_BF16 = ContextVar("metax_paged_fa3_bf16", default=None)
_PAGED_KWARGS = {
    "q",
    "k_cache",
    "v_cache",
    "page_table",
    "cache_seqlens",
    "cu_seqlens_q",
    "cu_seqlens_k_new",
    "max_seqlen_q",
    "softmax_scale",
    "causal",
    "window_size",
    "softcap",
    "sinks",
    "k_descale",
    "v_descale",
    "return_softmax_lse",
    "num_splits",
    "out",
    "ver",
    "scheduler_metadata",
    "max_seqlen_k",
    "q_descale",
    "qv",
    "attention_chunk",
    "pack_gqa",
    "only_qv",
    "sm_margin",
}


def init_backend(original, self, *args, **kwargs):
    original(self, *args, **kwargs)
    self._fa3_kvcache = None
    if self.fa_impl_ver == 3 and self.kv_cache_dtype_str == "fp8_e4m3":
        if self.topk > 1:
            raise ValueError("FA3 with FP8 KV requires speculative top-k <= 1.")
        from flash_attn_3 import flash_attn_with_kvcache

        self._fa3_kvcache = flash_attn_with_kvcache
        # The external FP8 kernel does not consume native scheduler metadata.
        if not self.use_mla and not hasattr(torch.ops.sgl_kernel, "get_scheduler_metadata"):
            self._get_scheduler_metadata = None

    # BF16 paged KV: keep the backend's own path, but let the paged kernel hook
    # below see which phase it is in.
    if (
        is_maca()
        and self.fa_impl_ver == 3
        and self.kv_cache_dtype_str in ("bf16", "bfloat16")
        and self.kv_cache_dtype == torch.bfloat16
        and not self.use_mla
        and self.attn_cp_size == 1
        and not self.has_swa
        and not self.has_local_attention
        and not self.fa_skip_kv_cache
        and not self.is_draft_runner
        and self.topk == 0
    ):
        self._metax_paged_fa3_bf16 = True
        # The legacy decode kernel handles its own scheduling.
        self._get_scheduler_metadata = None


def forward_extend(original, self, *args, **kwargs):
    if (
        getattr(self, "_fa3_kvcache", None) is not None
        and not self.use_mla
        and not self.fa_skip_kv_cache
    ):
        return _forward_extend_fp8(self, *args, **kwargs)
    return _forward_bf16(original, self, *args, prefill=True, **kwargs)


def _forward_extend_fp8(
    self,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    save_kv_cache=True,
    # For multi-head latent attention
    q_rope: Optional[torch.Tensor] = None,
    k_rope: Optional[torch.Tensor] = None,
    sinks: Optional[torch.Tensor] = None,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    score_mod=None,
    aux_tensors=None,
    rel_bias=None,
    rel_bias_event=None,
    return_lse: bool = False,
):
    if score_mod is not None and self.fa_impl_ver != 4:
        raise RuntimeError("score_mod is only supported by the FA4 backend.")

    if forward_batch.batch_size == 0:
        output = q.new_zeros(
            (q.shape[0], layer.tp_q_head_num * layer.v_head_dim)
        )
        if return_lse:
            return output, q.new_zeros(
                (q.shape[0], layer.tp_q_head_num), dtype=torch.float32
            )
        return output

    cp_active = is_cp_active(forward_batch)

    if k is not None:
        assert v is not None

        if save_kv_cache:
            cache_loc = (
                forward_batch.out_cache_loc
                if not layer.is_cross_attention
                else forward_batch.encoder_out_cache_loc
            )
            if cp_active:
                # Dense-MHA CP: k, v are still rank-local; backend
                # all-gathers and writes to the per-rank pool.
                swa_loc = (
                    self.forward_metadata.swa_out_cache_loc
                    if self.use_sliding_window_kv_pool
                    else None
                )
                cp_strategy = get_cp_strategy()
                assert cp_strategy is not None
                cp_strategy.materialize_full_kv(
                    forward_batch, layer, k, v, swa_loc=swa_loc
                )
            else:
                k_scale = k_descale if self.kv_cache_is_mxfp8 else layer.k_scale
                v_scale = v_descale if self.kv_cache_is_mxfp8 else layer.v_scale
                self.token_to_kv_pool.set_kv_buffer(
                    layer,
                    KVWriteLoc.for_layer(
                        forward_batch,
                        layer,
                        window_locs=window_write_locs(
                            self.runner_ids, self.forward_metadata.swa_out_cache_loc
                        ),
                    ),
                    k,
                    v,
                    k_scale,
                    v_scale,
                )

    # Use precomputed metadata across all layers
    metadata = self.forward_metadata

    # Calculate window size (can be moved to metadata if layer properties don't change)
    # we don't do layer.sliding_window_size - 1 since in model.get_attention_sliding_window_size() we already - 1
    # here is two side inclusive
    is_swa_layer = (
        layer.sliding_window_size is not None and layer.sliding_window_size > -1
    )
    causal = not (
        layer.is_cross_attention
        or layer.attn_type
        in (AttentionType.ENCODER_ONLY, AttentionType.DECODER_BIDIRECTIONAL)
    )
    # FlashAttention's sliding-window tuple is (left, right). Bidirectional
    # encoder layers must see the same local context on both sides.
    window_size = (
        (layer.sliding_window_size, 0 if causal else layer.sliding_window_size)
        if is_swa_layer
        else (-1, -1)
    )
    q, q_rope, k_rope, fa_k_descale, fa_v_descale = self.prepare_paged_mha_query(
        q,
        q_rope,
        k_rope,
        layer,
        logical_batch_size=forward_batch.batch_size,
        kv_head_num=layer.tp_k_head_num,
        is_prefill=True,
        ver=self.fa_impl_ver,
    )
    # Check if we should use local attention
    use_local_attn = (
        self.has_local_attention
        and self.attention_chunk_size is not None
        and metadata.local_attn_metadata is not None
        and (hasattr(layer, "use_irope") and layer.use_irope)
    )

    # We do cascade attention for Target Verify with topk > 1
    # We don't use cascade attention for Sliding Window Attention:
    # - Different window sizes should be passed in for each q in the first stage of cascade attention, but FA3 interface doesn't support pass in a list of window sizes.
    # - The overhead of duplicated computation of the common prefix part is small for sliding window layers (seq_len <= window_size), so we can just expand it.

    use_cascade_attn = (
        forward_batch.forward_mode.is_target_verify()
        and self.topk > 1
        and not is_swa_layer
    )

    flash_attn_with_kvcache = self.flash_attn_with_kvcache

    kwargs = {}
    if sinks is not None:
        kwargs["sinks"] = sinks
    if score_mod is not None:
        kwargs["score_mod"] = score_mod
        kwargs["aux_tensors"] = aux_tensors
    kwargs.update(self._mxfp8_sf_kwargs(layer, forward_batch, q_descale))
    if fa_k_descale is not None:
        kwargs["k_descale"] = fa_k_descale
        kwargs["v_descale"] = fa_v_descale
    if rel_bias is not None:
        if self.fa_impl_ver != 4:
            raise RuntimeError(
                "rel_bias (sheared bias) is only supported by the FA4 backend."
            )
        if rel_bias_event is not None:
            # rel_bias (rel_logits) is produced on InklingAttention's alt stream;
            # join it here -- as late as possible, just before the kernel reads
            # it -- so rel_logits_proj overlaps the KV-write above.
            rel_bias_event.wait()
        kwargs["rel_bias"] = rel_bias
        if metadata is self.full_cg_prefill_metadata:
            # Full-CG reuses the cu_seqlens pointer with new values each replay.
            # Disable its pointer-keyed schedule cache so the graph refreshes it.
            kwargs["rel_bias_prep_cache"] = None
        else:
            if metadata.rel_bias_prep_cache is None:
                metadata.rel_bias_prep_cache = {}
            kwargs["rel_bias_prep_cache"] = metadata.rel_bias_prep_cache

    _fa_out = (
        forward_batch._attn_output.view(-1, layer.tp_q_head_num, layer.v_head_dim)
        if getattr(forward_batch, "_attn_output", None) is not None
        else None
    )

    # Get the appropriate page table based on whether we're using local attention
    if use_local_attn:
        local_metadata = metadata.local_attn_metadata
        page_table = local_metadata.local_block_table
        cu_seqlens_q = local_metadata.local_query_start_loc
        cache_seqlens = local_metadata.local_seqused_k
        max_seqlen_q = local_metadata.local_max_query_len
    elif is_swa_layer and metadata.swa_spec_metadata is not None:
        swa_spec_metadata = metadata.swa_spec_metadata
        page_table = swa_spec_metadata.page_table
        cu_seqlens_q = swa_spec_metadata.cu_seqlens_q
        cache_seqlens = swa_spec_metadata.cache_seqlens_int32
        max_seqlen_q = swa_spec_metadata.max_seq_len_q
        cu_seqlens_k = swa_spec_metadata.cu_seqlens_k
    else:
        page_table = metadata.page_table
        if is_swa_layer and self.use_sliding_window_kv_pool:
            if metadata.swa_page_table is not None:
                page_table = metadata.swa_page_table
            else:
                page_table = self.token_to_kv_pool.translate_loc_from_full_to_swa(
                    metadata.page_table
                ).to(torch.int32)
        cu_seqlens_q = metadata.cu_seqlens_q
        cache_seqlens = metadata.cache_seqlens_int32
        max_seqlen_q = metadata.max_seq_len_q
        cu_seqlens_k = metadata.cu_seqlens_k

    # Use Flash Attention for prefill
    # Do multi-head attention
    key_cache, value_cache = self.get_paged_mha_kv_cache(
        layer,
    )
    if layer.is_cross_attention:
        page_table = metadata.encoder_page_table
        cache_seqlens = metadata.encoder_lens_int32
        cu_seqlens_k = metadata.encoder_cu_seqlens_k
        window_size = (-1, -1)

    if cp_active:

        def _fa_cp_attn(q_chunk, cu_seqlens_q_cp, cache_seqlens_cp, max_seqlen_q_cp):
            return flash_attn_with_kvcache(
                q=q_chunk,
                k_cache=key_cache,
                v_cache=value_cache,
                page_table=page_table,
                cache_seqlens=cache_seqlens_cp,
                cu_seqlens_q=cu_seqlens_q_cp,
                cu_seqlens_k_new=cu_seqlens_k if not use_local_attn else None,
                max_seqlen_q=max_seqlen_q_cp,
                softmax_scale=layer.scaling,
                causal=False if use_cascade_attn else causal,
                window_size=window_size,
                softcap=layer.logit_cap,
                return_softmax_lse=use_cascade_attn,
                num_splits=self.num_splits,
                ver=self.fa_impl_ver,
                **kwargs,
            )

        q_cp = q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim)
        cp_strategy = get_cp_strategy()
        assert cp_strategy is not None
        result = cp_strategy.run_attention(
            q_cp,
            forward_batch,
            self.device,
            _fa_cp_attn,
            attention_backend=CPAttentionBackendKind.FLASH_ATTENTION,
        )
    else:
        # MetaX FA3 takes packed Q and a paged FP8 cache.
        result = self._fa3_kvcache(
            q=q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim),
            k_cache=key_cache,
            v_cache=value_cache,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            softmax_scale=layer.scaling,
            causal=causal,
            window_size=window_size,
            softcap=layer.logit_cap,
            s_aux=sinks,
            k_descale=fa_k_descale,
            v_descale=fa_v_descale,
            return_softmax_lse=use_cascade_attn or return_lse,
        )

    if use_cascade_attn:
        o, softmax_lse, *rest = result
        o_expand, softmax_lse_expand, *rest_expand = flash_attn_with_kvcache(
            q=q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim),
            # Here metadata_expand.page_table is not divided with page_size.
            # This is because we loose the fine control of  what token to attend,
            # but has to attend to some block completely.
            k_cache=key_cache.view(-1, 1, layer.tp_k_head_num, layer.head_dim),
            v_cache=value_cache.view(
                -1, 1, layer.tp_v_head_num, layer.head_dim
            ),
            page_table=self.forward_metadata_spec_decode_expand.page_table,
            cache_seqlens=self.forward_metadata_spec_decode_expand.cache_seqlens_int32,
            cu_seqlens_q=self.forward_metadata_spec_decode_expand.cu_seqlens_q,
            cu_seqlens_k_new=self.forward_metadata_spec_decode_expand.cu_seqlens_k,
            max_seqlen_q=self.forward_metadata_spec_decode_expand.max_seq_len_q,
            softmax_scale=layer.scaling,
            causal=False,
            window_size=window_size,
            softcap=layer.logit_cap,
            return_softmax_lse=True,
            num_splits=self.num_splits,
            ver=self.fa_impl_ver,
            **kwargs,
        )
        o, _ = merge_state_v2_wrapper(
            o,
            softmax_lse.T.contiguous(),
            o_expand,
            softmax_lse_expand.T.contiguous(),
        )
    elif return_lse:
        if not isinstance(result, tuple):
            raise RuntimeError("This extend path does not return an LSE.")
        o, softmax_lse, *_ = result
        o = o.view(-1, layer.tp_q_head_num * layer.v_head_dim)
        return o, softmax_lse.T.contiguous()
    else:
        o = result

    if return_lse:
        raise RuntimeError("This extend path does not return an LSE.")
    return o.view(-1, layer.tp_q_head_num * layer.v_head_dim)


def forward_decode(original, self, *args, **kwargs):
    if getattr(self, "_fa3_kvcache", None) is not None and not self.use_mla:
        return _forward_decode_fp8(self, *args, **kwargs)
    return _forward_bf16(original, self, *args, prefill=False, **kwargs)


def _forward_decode_fp8(
    self,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    save_kv_cache=True,
    # For multi-head latent attention
    q_rope: Optional[torch.Tensor] = None,
    k_rope: Optional[torch.Tensor] = None,
    sinks: Optional[torch.Tensor] = None,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    score_mod=None,
    aux_tensors=None,
    rel_bias=None,
    rel_bias_event=None,
    return_lse: bool = False,
) -> torch.Tensor:
    if score_mod is not None and self.fa_impl_ver != 4:
        raise RuntimeError("score_mod is only supported by the FA4 backend.")
    if k is not None:
        assert v is not None
        if save_kv_cache:
            cache_loc = (
                forward_batch.out_cache_loc
                if not layer.is_cross_attention
                else forward_batch.encoder_out_cache_loc
            )
            k_scale = k_descale if self.kv_cache_is_mxfp8 else layer.k_scale
            v_scale = v_descale if self.kv_cache_is_mxfp8 else layer.v_scale
            self.token_to_kv_pool.set_kv_buffer(
                layer,
                KVWriteLoc.for_layer(
                    forward_batch,
                    layer,
                    window_locs=window_write_locs(
                        self.runner_ids, self.forward_metadata.swa_out_cache_loc
                    ),
                ),
                k,
                v,
                k_scale,
                v_scale,
            )

    # Use precomputed metadata across all layers
    metadata = self.forward_metadata
    local_attn_metadata = getattr(metadata, "local_attn_metadata", None)
    use_local_attn = (
        self.has_local_attention
        and self.attention_chunk_size is not None
        and local_attn_metadata is not None
        and (hasattr(layer, "use_irope") and layer.use_irope)
    )

    # When Spec Decode enabled, forward_decode would be called with two mode:
    # 1. DRAFT_DECODE: we enable cascade attention when top_k > 1
    # 2. IDLE: we don’t need cascade attention, spec_info will be none in this case
    use_cascade_attn = forward_batch.spec_info is not None and self.topk > 1

    # Calculate window size (can be moved to metadata if layer properties don't change)
    # we don't do layer.sliding_window_size - 1 since in model.get_attention_sliding_window_size() we already - 1
    # here is two side inclusive
    is_swa_layer = (
        layer.sliding_window_size is not None and layer.sliding_window_size > -1
    )
    window_size = (layer.sliding_window_size, 0) if is_swa_layer else (-1, -1)

    causal = True
    if layer.is_cross_attention or layer.attn_type == AttentionType.ENCODER_ONLY:
        causal = False

    kwargs = {}
    if sinks is not None:
        kwargs["sinks"] = sinks
    if score_mod is not None:
        kwargs["score_mod"] = score_mod
        kwargs["aux_tensors"] = aux_tensors
    kwargs.update(self._mxfp8_sf_kwargs(layer, forward_batch, q_descale))
    if rel_bias is not None:
        if self.fa_impl_ver != 4:
            raise RuntimeError(
                "rel_bias (sheared bias) is only supported by the FA4 backend."
            )
        if rel_bias_event is not None:
            # rel_bias (rel_logits) is produced on InklingAttention's alt stream;
            # join it here -- as late as possible, just before the kernel reads
            # it -- so rel_logits_proj overlaps the KV-write above.
            rel_bias_event.wait()
        kwargs["rel_bias"] = rel_bias
        if metadata is self.full_cg_prefill_metadata:
            # Full-CG reuses the cu_seqlens pointer with new values each replay.
            # Disable its pointer-keyed schedule cache so the graph refreshes it.
            kwargs["rel_bias_prep_cache"] = None
        else:
            if metadata.rel_bias_prep_cache is None:
                metadata.rel_bias_prep_cache = {}
            kwargs["rel_bias_prep_cache"] = metadata.rel_bias_prep_cache

    _fa_out = (
        forward_batch._attn_output.view(-1, layer.tp_q_head_num, layer.v_head_dim)
        if getattr(forward_batch, "_attn_output", None) is not None
        else None
    )

    flash_attn_with_kvcache = self.flash_attn_with_kvcache
    q, q_rope, k_rope, fa_k_descale, fa_v_descale = self.prepare_paged_mha_query(
        q,
        q_rope,
        k_rope,
        layer,
        logical_batch_size=forward_batch.batch_size,
        kv_head_num=layer.tp_k_head_num,
        is_prefill=False,
        ver=self.fa_impl_ver,
    )
    if fa_k_descale is not None:
        kwargs["k_descale"] = fa_k_descale
        kwargs["v_descale"] = fa_v_descale
    # Do multi-head attention

    key_cache, value_cache = self.get_paged_mha_kv_cache(
        layer,
    )

    decode_lse = None
    if layer.is_cross_attention:
        # Always use non-chunked logic for cross-attention
        if self._decode_uses_static_max_seqlen_k:
            kwargs["max_seqlen_k"] = metadata.encoder_max_seq_len_k
        o = flash_attn_with_kvcache(
            q=q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim),
            k_cache=key_cache,
            v_cache=value_cache,
            page_table=metadata.encoder_page_table,
            cache_seqlens=metadata.encoder_lens_int32,
            cu_seqlens_q=metadata.cu_seqlens_q,
            cu_seqlens_k_new=metadata.encoder_cu_seqlens_k,
            max_seqlen_q=1,
            softmax_scale=layer.scaling,
            causal=False,
            window_size=(-1, -1),
            softcap=layer.logit_cap,
            num_splits=self.num_splits,
            ver=self.fa_impl_ver,
            **kwargs,
        )
    elif use_local_attn:
        # Use chunked (local) attention batching for self-attention
        if self._decode_uses_static_max_seqlen_k:
            kwargs["max_seqlen_k"] = local_attn_metadata.local_max_seq_len
        o = flash_attn_with_kvcache(
            q=q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim),
            k_cache=key_cache,
            v_cache=value_cache,
            page_table=local_attn_metadata.local_block_table,
            cache_seqlens=local_attn_metadata.local_seqused_k,
            cu_seqlens_q=local_attn_metadata.local_query_start_loc,
            cu_seqlens_k_new=None,
            max_seqlen_q=local_attn_metadata.local_max_query_len,
            softmax_scale=layer.scaling,
            causal=True,
            window_size=(-1, -1),
            softcap=layer.logit_cap,
            num_splits=self.num_splits,
            ver=self.fa_impl_ver,
            **kwargs,
        )
    else:
        page_table = metadata.page_table
        cache_seqlens = metadata.cache_seqlens_int32
        if is_swa_layer and self.use_sliding_window_kv_pool:
            if metadata.swa_page_table is not None:
                page_table = metadata.swa_page_table
            else:
                page_table = self.token_to_kv_pool.translate_loc_from_full_to_swa(
                    metadata.page_table
                ).to(torch.int32)

        pa_swa_active = False
        if self.is_prefill_aware_swa and metadata.pa_swa_page_table is not None:
            page_table = metadata.pa_swa_page_table
            cache_seqlens = metadata.pa_swa_cache_seqlens
            window_size = (-1, -1)
            pa_swa_active = True

        q_reshaped = q.contiguous().view(
            -1, 1, layer.tp_q_head_num, layer.head_dim
        )

        # Default: single-token self-attention
        if self._decode_uses_static_max_seqlen_k:
            kwargs["max_seqlen_k"] = metadata.max_seq_len_k
        # MetaX FA3 takes the page table and KV descales.
        result = self._fa3_kvcache(
            q=q_reshaped,
            k_cache=key_cache,
            v_cache=value_cache,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            softmax_scale=layer.scaling,
            causal=causal,
            window_size=window_size,
            softcap=layer.logit_cap,
            s_aux=sinks,
            k_descale=fa_k_descale,
            v_descale=fa_v_descale,
            return_softmax_lse=use_cascade_attn or return_lse,
        )
        if use_cascade_attn:
            o, softmax_lse, *rest = result
            if self._decode_uses_static_max_seqlen_k:
                kwargs["max_seqlen_k"] = (
                    self.forward_metadata_spec_decode_expand.max_seq_len_k
                )
            o_expand, softmax_lse_expand, *rest_expand = (
                flash_attn_with_kvcache(
                    q=q_reshaped,
                    k_cache=key_cache,
                    v_cache=value_cache,
                    page_table=self.forward_metadata_spec_decode_expand.page_table,
                    cache_seqlens=self.forward_metadata_spec_decode_expand.cache_seqlens_int32,
                    cu_seqlens_q=self.forward_metadata_spec_decode_expand.cu_seqlens_q,
                    cu_seqlens_k_new=self.forward_metadata_spec_decode_expand.cu_seqlens_k,
                    max_seqlen_q=self.forward_metadata_spec_decode_expand.max_seq_len_q,
                    softmax_scale=layer.scaling,
                    causal=False,
                    window_size=window_size,
                    softcap=layer.logit_cap,
                    return_softmax_lse=True,
                    num_splits=self.num_splits,
                    ver=self.fa_impl_ver,
                    **kwargs,
                )
            )
            o, _ = merge_state_v2(
                o,
                softmax_lse.T.contiguous(),
                o_expand,
                softmax_lse_expand.T.contiguous(),
            )
        elif return_lse:
            o, softmax_lse, *_ = result
            # A fixed-length single-token query returns [batch, heads, 1].
            decode_lse = softmax_lse.squeeze(-1).contiguous()
        else:
            o = result

    o = o.view(-1, layer.tp_q_head_num * layer.v_head_dim)
    if return_lse:
        if decode_lse is None:
            raise RuntimeError("This decode path does not return an LSE.")
        return o, decode_lse
    return o


def _forward_bf16(original, self, q, k, v, layer, forward_batch, *args, prefill, **kwargs):
    """Tag the phase, then run the backend's own paged-attention path."""
    call_args = (self, q, k, v, layer, forward_batch, *args)
    mode = forward_batch.forward_mode
    if (
        not getattr(self, "_metax_paged_fa3_bf16", False)
        or layer.is_cross_attention
        or forward_batch.spec_info is not None
        or (
            mode not in (ForwardMode.EXTEND, ForwardMode.MIXED)
            if prefill
            else not mode.is_decode_or_idle()
        )
    ):
        return original(*call_args, **kwargs)

    max_seqlen_k = self.forward_metadata.max_seq_len_k if prefill else None
    token = _PAGED_BF16.set((prefill, max_seqlen_k))
    try:
        return original(*call_args, **kwargs)
    finally:
        _PAGED_BF16.reset(token)


def paged_attention(original, *args, **kwargs):
    """Route paged bf16 KV to the plain flash_attn kernels."""
    route = _PAGED_BF16.get()
    if (
        route is None
        or args
        or kwargs.get("ver", 3) != 3
        or kwargs.get("page_table") is None
        or kwargs.get("return_softmax_lse")
        or kwargs.get("window_size") != (-1, -1)
        or kwargs.keys() - _PAGED_KWARGS
    ):
        return original(*args, **kwargs)

    q, k_cache, v_cache = (kwargs[name] for name in ("q", "k_cache", "v_cache"))
    if not (q.dtype == k_cache.dtype == v_cache.dtype == torch.bfloat16):
        return original(*args, **kwargs)

    prefill, max_seqlen_k = route
    kernel_kwargs = dict(
        block_table=kwargs["page_table"],
        softmax_scale=kwargs["softmax_scale"],
        causal=kwargs["causal"],
        window_size=kwargs["window_size"],
        softcap=kwargs["softcap"],
        s_aux=kwargs.get("sinks"),
    )
    if prefill:
        from flash_attn import flash_attn_varlen_func

        cu_seqlens_q = kwargs["cu_seqlens_q"]
        cu_seqlens_k = kwargs["cu_seqlens_k_new"]
        max_seqlen_q = kwargs["max_seqlen_q"]
        if cu_seqlens_q is None or cu_seqlens_k is None or max_seqlen_k <= 0:
            return original(*args, **kwargs)

        # For single-token extend the graph may pad Q beyond the logical batch.
        real_rows = cu_seqlens_q.numel() - 1 if max_seqlen_q == 1 else q.shape[0]
        result = flash_attn_varlen_func(
            q=q[:real_rows],
            k=k_cache,
            v=v_cache,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            **kernel_kwargs,
        )
        if real_rows < q.shape[0]:
            result = F.pad(result, (0, 0, 0, 0, 0, q.shape[0] - real_rows))
    else:
        from flash_attn import flash_attn_with_kvcache

        if kwargs["max_seqlen_q"] != 1 or q.shape[0] != kwargs["cache_seqlens"].numel():
            return original(*args, **kwargs)
        result = flash_attn_with_kvcache(
            q=q.unsqueeze(1),
            k_cache=k_cache,
            v_cache=v_cache,
            cache_seqlens=kwargs["cache_seqlens"],
            num_splits=kwargs["num_splits"],
            **kernel_kwargs,
        ).squeeze(1)

    out = kwargs.get("out")
    if out is not None:
        out.copy_(result)
        return out
    return result


def hooks():
    backend_hooks = (
        (f"{_BACKEND}.__init__", init_backend, HookType.AROUND),
        (f"{_BACKEND}.forward_extend", forward_extend, HookType.AROUND),
        (f"{_BACKEND}.forward_decode", forward_decode, HookType.AROUND),
    )
    if not is_maca():
        return backend_hooks
    return backend_hooks + ((_PAGED_ATTENTION, paged_attention, HookType.AROUND),)
