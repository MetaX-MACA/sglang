"""
MC3-17873: MACA FP8 casts and fused KV division.

Use Triton to cast BF16 queries and MHA KV writes to E4M3 on MACA
xcore1600. Preserve existing KV scales, store order, and signed NaNs.
Keep Tensor.to for unsupported devices, dtypes, and layouts.

Verified all BF16 bit patterns and 36 attention cases, covering the
Qwen 8B and 27B shapes, packed prefill, decode, three scale settings,
and both eager execution and CUDA Graph replay.

应该是torch的native算子没有正确调用硬件原生cast指令，理论上在torch端优化更合理，届时这里的代码可以删去，避免在sglang外挂kernel。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.mem_cache.memory_pool import (
    masked_set_kv_buffer_kernel,
    unwrap_write_loc,
)
from sglang.srt.plugins.hook_registry import HookType
from sglang.srt.utils import is_maca
from sglang.srt.utils.async_probe import maybe_detect_oob

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention



def prepare_paged_mha_query(original, self, *args, **kwargs):
    if getattr(self, "_fa3_kvcache", None) is not None and is_maca():
        return _prepare_paged_mha_query_e4m3(self, *args, **kwargs)
    return original(self, *args, **kwargs)


def _prepare_paged_mha_query_e4m3(
    self,
    q: torch.Tensor,
    q_rope: Optional[torch.Tensor],
    k_rope: Optional[torch.Tensor],
    layer: RadixAttention,
    *,
    logical_batch_size: int,
    kv_head_num: int,
    is_prefill: bool,
    ver: Optional[int] = None,
) -> tuple[
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    if ver is None:
        ver = self.fa_impl_ver
    k_descale = v_descale = None
    if self.kv_cache_dtype_str == "auto" or self.kv_cache_is_mxfp8:
        return q, q_rope, k_rope, k_descale, v_descale
    fa4_casts_kv = ver == 4 and self.fa4_casts_fp8_kv
    quantize_q = (
        not fa4_casts_kv and layer.head_dim <= 256 and (not is_prefill or ver != 4)
    )
    if (fa4_casts_kv or quantize_q) and layer.k_scale is not None:
        descale_shape = (logical_batch_size, kv_head_num)
        k_descale = layer.k_scale.expand(descale_shape)
        v_descale = layer.v_scale.expand(descale_shape)
    if quantize_q:
        from .maca_e4m3_cast import maca_bf16_to_e4m3

        q = maca_bf16_to_e4m3(q)
        q_rope = q_rope.to(self.kv_cache_dtype) if q_rope is not None else None
        k_rope = k_rope.to(self.kv_cache_dtype) if k_rope is not None else None
    return q, q_rope, k_rope, k_descale, v_descale


def set_kv_buffer(original, self, *args, **kwargs):
    if (
        self.dtype == torch.float8_e4m3fn
        and not self.is_quantized_kv_cache
        and is_maca()
    ):
        return _set_kv_buffer_e4m3(self, *args, **kwargs)
    return original(self, *args, **kwargs)


def _set_kv_buffer_e4m3(
    self,
    layer: RadixAttention,
    loc_info,
    cache_k: torch.Tensor,
    cache_v: torch.Tensor,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
    layer_id_override: Optional[int] = None,
    dcp_kv_mask: Optional[torch.Tensor] = None,
):
    loc, _, _ = unwrap_write_loc(loc_info)
    # Catch stale slot ids here instead of as illegal-addr / silent KV
    # corruption in the store_kvcache write (gated on SGLANG_ENABLE_ASYNC_ASSERT).
    maybe_detect_oob(loc, 0, self.size + self.page_size, "set_kv_buffer (MHA)")
    self._check_physical_write_loc(loc_info, "set_kv_buffer (MHA)")
    layer_id = (
        layer_id_override if layer_id_override is not None else layer.layer_id
    )
    if cache_k.dtype != self.dtype:
        from .maca_e4m3_cast import maca_kv_to_e4m3

        cache_k, cache_v = maca_kv_to_e4m3(cache_k, cache_v, k_scale, v_scale)

    if self.store_dtype != self.dtype:
        cache_k = cache_k.view(self.store_dtype)
        cache_v = cache_v.view(self.store_dtype)

    if dcp_kv_mask is not None:
        N, H, D = cache_k.shape
        masked_set_kv_buffer_kernel[(N,)](
            cache_k,
            cache_v,
            self.k_buffer[layer_id - self.start_layer],
            self.v_buffer[layer_id - self.start_layer],
            loc,
            dcp_kv_mask,
            N,
            H,
            D,
            128,
            cache_k.stride(0),
            cache_k.stride(1),
            cache_v.stride(0),
            cache_v.stride(1),
        )
        return

    if self.use_hnd:
        # A slot is [page, :, off, :] (not a contiguous row), so scatter by (page, off).
        k_buf = self.k_buffer[layer_id - self.start_layer]
        v_buf = self.v_buffer[layer_id - self.start_layer]
        pages = loc // self.page_size
        offs = loc % self.page_size
        k_buf[pages, :, offs, :] = cache_k
        v_buf[pages, :, offs, :] = cache_v
        return

    self._store_kv_layer(layer_id - self.start_layer, loc, cache_k, cache_v)


def hooks():
    return (
        (
            "sglang.srt.layers.attention.flashattention_backend."
            "FlashAttentionBackend.prepare_paged_mha_query",
            prepare_paged_mha_query,
            HookType.AROUND,
        ),
        (
            "sglang.srt.mem_cache.memory_pool.MHATokenToKVPool.set_kv_buffer",
            set_kv_buffer,
            HookType.AROUND,
        ),
    )
