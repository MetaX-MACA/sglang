"""Optional adapter for the P-side eager sparse call in prefill-batch.patch.

Requires this directory and the embedded release on PYTHONPATH. Keep the
original backend method intact. Importing this file changes no settings.
"""

import torch
from functools import lru_cache
from .pd_fast31 import selected
from .pd_amort31 import Compact
from .pd_qentry31 import Packed as Previous
from .pd_vversion31 import matches_runtime
from functools import partial


@lru_cache(None)
def fixed(device):
    return partial(Compact, core=selected(device)["winner"], choice="panel")


class Packed(Previous):
    """Consume the views already returned by the pool in _forward_attention.
    The backend has waited for the layer transfer. No second accessor or copy.
    """

    def update(self, k, sw, ex):
        self.current = k
        self.window = self.flat(sw, 256)
        self.extra = (
            self.flat(ex, self.get_extra_key_page_size(k)) if ex is not None else None
        )

    @staticmethod
    def flat(t, ps):
        if (
            ps not in (128, 256)
            or t.ndim != 4
            or t.shape[1:] != (ps, 1, 584)
            or t.stride(3) != 1
            or t.stride(1) != 584
            or t.stride(0) < ps * 584
        ):
            raise ValueError("unexpected page geometry")
        return Previous.raw(t.view(t.shape[0], ps * 584))

    def get_extra_key_buffer(self, k):
        if k != self.current or self.extra is None:
            raise ValueError("wrong compressed layer")
        return self.extra

    def get_swa_key_buffer_radix(self, k):
        if k != self.current:
            raise ValueError("wrong window layer")
        return self.window


def matches(backend, pool):
    cfg = backend.model_runner.model_config.hf_text_config
    return (
        getattr(cfg, "model_type", None) == "deepseek_v41"
        and cfg.num_hidden_layers == 40
        and list(cfg.compress_ratios[:40]) == [0] * 2 + [2] * 18 + [1] * 20
        and list(cfg.kv_source_layer_ids) == [2, 8, 14, 20]
        and list(cfg.index_source_layer_ids) == [2, 8, 14, 20, 24, 28, 32, 36]
        and cfg.index_topk == 512
        and cfg.num_attention_heads == 64
        and pool.dtype == torch.float8_e4m3fn
        and backend.enable_decoder_swa_bounded_replay
        and pool.get_swa_key_page_size() == 256
        and pool.get_swa_key_bytes_per_token() == 584
        and not getattr(pool, "uniform_fp8", False)
    )


def dispatch(b, mode, q, layer, ratio, fb, pool, meta, sink, sw, ex):
    """One serial eager P call. Layer 20 retires the plan before bounded SWA."""
    args = q, layer, ratio, fb, pool, meta, sink
    if layer == 0:
        b._hey_prefill_group = None
    state = getattr(b, "_hey_prefill_group", None)
    current = b.forward_metadata.sparse_prefill_cache
    if (
        mode not in ("dynamic", "group")
        or not 0 <= layer <= 20
        or ratio != (0 if layer < 2 else (2 if layer < 20 else 1))
        or not q.is_cuda
        or q.dtype != torch.bfloat16
        or q.shape[1:] != (1, 64, 512)
        or not q.is_contiguous()
        or q.data_ptr() % 16
        or q.ndim != 4
        or torch.cuda.is_current_stream_capturing()
        or "C600-U" not in torch.cuda.get_device_name(q.device)
        or pool.request_window is not None
        or b.forward_metadata.late_layer_tail is not None
        or getattr(b, "is_dspark_draft", False)
    ):
        b._hey_prefill_group = None
        return b._forward_prefill_sparse(*args)
    if layer == 0:
        if not matches_runtime() or not matches(b, pool):
            return b._forward_prefill_sparse(*args)
        if current is None:
            current = b._build_sparse_prefill_chunk_cache(
                fb, meta, num_qo_tokens=len(q)
            )
            b.forward_metadata.sparse_prefill_cache = current
        state = fixed(q.device.index)(b, reuse_groups=mode == "group")
        state.packed = Packed(pool)
        b._hey_prefill_group = state
    elif (
        state is None
        or state.cache is not current
        or state.reuse_groups != (mode == "group")
        or state.packed.pool is not pool
        or state.expected != layer
    ):
        b._hey_prefill_group = None
        return b._forward_prefill_sparse(*args)
    try:
        state.packed.update(layer, sw, ex)
        y = state(q, layer, ratio, fb, state.packed, meta, sink)
        state.expected = layer + 1
    except BaseException:
        b._hey_prefill_group = None
        raise
    if layer == 20:
        b._hey_prefill_group = None
    return y
