"""Qwen sparse attention and contiguous MTP draft selections."""

import logging
import os

import torch
from sglang.srt.plugins.hook_registry import HookType
from sglang.srt.utils import is_maca

logger = logging.getLogger(__name__)
_MODULE = "sglang.srt.layers.attention.qwen_sparse_attn_backend"
_BACKEND = f"{_MODULE}.QwenSparseAttnBackend"


def init_backend(result, self, *args, **kwargs):
    self._external_qsa = None
    self._external_qsa_logged_modes = set()
    # Sharded pools address a rank-local scratch table. Keep native routing
    # for those and for FP8 caches supported by the 1.0 backend.
    dtype = getattr(self.token_to_kv_pool, "dtype", None)
    int8_kv = dtype == torch.int8 and is_maca()
    if int8_kv and self._kv_shard_pool is not None:
        raise ValueError("QSA INT8 KV requires an unsharded NHD pool")
    if not int8_kv and (
        self._kv_shard_pool is not None or dtype not in (None, torch.bfloat16)
    ):
        return
    if (
        os.environ.get("SGLANG_QSA_USE_EXTERNAL_KERNEL", "1" if is_maca() else "0")
        == "1"
    ):
        if not is_maca():
            raise ValueError(
                "SGLANG_QSA_USE_EXTERNAL_KERNEL is unsupported on this platform"
            )
        from .qwen_sparse_attn_adapter import (
            QSAPagedAttention,
        )

        try:
            self._external_qsa = QSAPagedAttention()
        except ModuleNotFoundError as e:
            if e.name != "qwen_sparse_attn":
                raise
            if not int8_kv:
                logger.warning("qwen_sparse_attn is not installed; using built-in QSA")
        else:
            logger.info("External qwen_sparse_attn paged QSA kernel enabled")
    if int8_kv and self._external_qsa is None:
        raise ValueError("QSA INT8 KV requires the qwen_sparse_attn paged backend")


def select_int8_pool(*args, **kwargs):
    if kwargs["dtype"] != torch.int8:
        return
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    from .qsa_int8_pool import QSAInt8KVPool

    if (
        kwargs.get("full_kv_pool_class") not in (None, MHATokenToKVPool)
        or kwargs.get("quant_method") is not None
    ):
        raise ValueError("QSA INT8 KV requires the standard unsharded MHA pool")

    kwargs["full_kv_pool_class"] = QSAInt8KVPool
    return args, kwargs


def add_int8_scale_bytes(result, self, kvc, num_layers, dcp_size=None):
    """The base cell size already includes the payload and the QSA index cache."""
    if kvc.kv_cache_dtype != torch.int8:
        return result
    model_config = kvc.model_config
    if not self._compute_qsa_cell_size(
        hf_config=model_config.hf_config,
        num_layers=num_layers,
        kv_shard_size=kvc.kv_shard_size,
    ):
        return result

    from sglang.srt.layers.cp.utils import get_glm_dsa_layer_split_effective_num_layers
    from sglang.srt.runtime_context import get_parallel

    from .int8_kv import packed_head_dim

    parallel = get_parallel()
    if dcp_size is None:
        dcp_size = parallel.attn_dcp_size
    heads = model_config.get_num_kv_heads(parallel.attn_tp_size, dcp_size)
    layers = (
        num_layers
        if kvc.server_args.enable_hisparse
        else get_glm_dsa_layer_split_effective_num_layers(kvc, num_layers)
    )
    scale_bytes = packed_head_dim(model_config.head_dim) - model_config.head_dim
    return result + 2 * heads * layers * scale_bytes


def lookup(
    self,
    req_pool_indices: torch.Tensor,
    current_positions: torch.Tensor,
    layer_id: int,
) -> torch.Tensor:
    """Frozen selection plus a tail of positions drafted since the capture;
    tail slots past current_position hold -1, which downstream drops."""
    slot = self.layer_slots[int(layer_id)]
    rows = req_pool_indices.to(torch.long)
    out = self.indices[slot, rows]
    base = self.captured_len[slot, rows].to(torch.int64)
    tail = base.unsqueeze(1) + self._tail_offsets.unsqueeze(0)
    valid = tail <= current_positions.to(torch.int64).unsqueeze(1)
    # The KV packer reads a contiguous prefix of valid indices. Append
    # draft positions before the padding left by short captured rows.
    # Captured selections must already be packed before their -1 padding.
    prefix_counts = (out[:, : -self.tail_width] >= 0).sum(dim=1, keepdim=True)
    out[:, -self.tail_width :] = -1
    out.scatter_(
        1,
        prefix_counts + self._tail_offsets,
        torch.where(valid, tail, -1).to(out.dtype),
    )
    return out


def forward_paged(original, self, q, layer, forward_batch, topk_indices):
    if self._external_qsa is None:
        return original(self, q, layer, forward_batch, topk_indices)
    metadata = self._resolve_metadata(forward_batch)
    mode = forward_batch.forward_mode.name
    # Log dispatch once per mode to keep request logs small.
    if mode not in self._external_qsa_logged_modes:
        logger.info(
            "External qwen_sparse_attn dispatch: mode=%s, q=%s", mode, tuple(q.shape)
        )
        self._external_qsa_logged_modes.add(mode)
    cache = self.token_to_kv_pool.layer_router.read(layer.layer_id)
    output = self._external_qsa(
        q,
        cache.key(),
        cache.value(),
        self._expand_block_indices(topk_indices, metadata),
        metadata,
        self.req_to_token,
        page_size=self.token_to_kv_pool.page_size,
        scaling=layer.scaling,
        compress_ratio=self.compress_ratio,
        seq_lens_cpu=forward_batch.seq_lens_cpu,
        # Verify and draft extend use decode-style paged attention.
        use_prefill_config=(
            forward_batch.forward_mode.is_extend()
            and not self._is_speculative_paged_mode(forward_batch.forward_mode)
        ),
    )
    return output.reshape(q.shape[0], -1)


def forward_extend(
    original,
    self,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    layer,
    forward_batch,
    save_kv_cache: bool = True,
    topk_indices: torch.Tensor | None = None,
    **kwargs,
) -> torch.Tensor:
    from sglang.srt.layers.cp.utils import is_cp_active

    cp = getattr(forward_batch, "attn_cp_metadata", None) is not None and is_cp_active(
        forward_batch
    )
    if (
        cp
        and self._external_qsa is not None
        and self.token_to_kv_pool.dtype == torch.int8
    ):
        raise ValueError("QSA INT8 KV does not support CP prefill")
    if self._external_qsa is None or cp:
        return original(
            self, q, k, v, layer, forward_batch, save_kv_cache, topk_indices, **kwargs
        )
    if topk_indices is None:
        raise ValueError("QSA sparse attention requires topk_indices")
    if save_kv_cache:
        self.kv_layers.layer(layer.layer_id).store(
            layer, forward_batch.out_cache_loc, k, v
        )
    q = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
    num_output_rows = q.shape[0]
    num_valid_rows = topk_indices.shape[0]
    if num_valid_rows > num_output_rows:
        raise ValueError(
            "QSA top-k rows exceed query rows: "
            f"topk={num_valid_rows}, query={num_output_rows}"
        )
    # DP attention may pad q beyond the indexer's query rows.
    # The kernels see only valid rows; the output is zero-padded to q's row count.
    q = q[:num_valid_rows]
    output = self._forward_paged_attention(q, layer, forward_batch, topk_indices)
    return self._pad_extend_output(output, num_output_rows)


def hooks():
    targets = (
        (f"{_MODULE}.QSAMTPSharedSparseIndices.lookup", lookup, HookType.REPLACE),
        (f"{_BACKEND}.__init__", init_backend, HookType.AFTER),
        (f"{_BACKEND}.forward_extend", forward_extend, HookType.AROUND),
        (f"{_BACKEND}._forward_paged_attention", forward_paged, HookType.AROUND),
    )
    if is_maca():
        targets += (
            (
                "sglang.srt.mem_cache.qsa_kv_pool.QSATokenToKVPool.__init__",
                select_int8_pool,
                HookType.BEFORE,
            ),
            (
                "sglang.srt.model_executor.pool_configurator.DefaultPoolConfigurator._compute_cell_size",
                add_int8_scale_bytes,
                HookType.AFTER,
            ),
        )
    return targets
