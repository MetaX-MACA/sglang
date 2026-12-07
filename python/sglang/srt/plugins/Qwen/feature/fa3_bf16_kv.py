"""Use the MetaX FlashAttention kernels for ordinary paged FA3 BF16 attention."""

from contextvars import ContextVar

import torch
import torch.nn.functional as F

from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.plugins.hook_registry import HookType
from sglang.srt.utils import is_maca

_BACKEND = "sglang.srt.layers.attention.flashattention_backend.FlashAttentionBackend"
_PAGED_ATTENTION = "sglang.kernels.ops.attention.flash_attention.flash_attn_with_kvcache"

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
}


def init_backend(original, self, *args, **kwargs):
    original(self, *args, **kwargs)
    if (
        self.fa_impl_ver == 3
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


def _forward(original, self, q, k, v, layer, forward_batch, *args, prefill, **kwargs):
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


def forward_extend(original, *args, **kwargs):
    return _forward(original, *args, prefill=True, **kwargs)


def forward_decode(original, *args, **kwargs):
    return _forward(original, *args, prefill=False, **kwargs)


def paged_attention(original, *args, **kwargs):
    route = _PAGED_BF16.get()
    if (
        route is None
        or args
        or kwargs.get("ver") != 3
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
    if not is_maca():
        return ()
    return (
        (f"{_BACKEND}.__init__", init_backend, HookType.AROUND),
        (f"{_BACKEND}.forward_extend", forward_extend, HookType.AROUND),
        (f"{_BACKEND}.forward_decode", forward_decode, HookType.AROUND),
        (_PAGED_ATTENTION, paged_attention, HookType.AROUND),
    )
