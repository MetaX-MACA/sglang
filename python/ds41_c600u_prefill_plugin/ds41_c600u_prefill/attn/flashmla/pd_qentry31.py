"""Optional adapter for the P-side eager sparse call in prefill-quick.patch.

Requires this directory and the embedded release on PYTHONPATH. Keep the
original backend method intact. Importing this file changes no settings.
"""

import torch
from functools import lru_cache
from .pd_fast31 import selected
from .pd_qplan31 import Quick
from .pd_qversion31 import matches_runtime
from functools import partial


@lru_cache(None)
def fixed(device):
    return partial(Quick, core=selected(device)["winner"])


class Packed:
    """Retain allocation identity, strides and the layer transfer waits.
    get_key_buffer() may expose the packed bytes as an E4M3 tensor.
    """

    def __init__(self, pool):
        self.pool = pool
        self.get_swa_key_layout = pool.get_swa_key_layout
        self.get_extra_key_layout = pool.get_extra_key_layout
        self.get_extra_key_page_size = pool.get_extra_key_page_size
        self.source_layer_of = pool.source_layer_of

    @staticmethod
    def raw(t):
        if t.dtype == torch.uint8:
            return t
        if t.dtype != torch.float8_e4m3fn:
            raise ValueError("invalid packed cache representation")
        return t.view(torch.uint8)

    def get_extra_key_buffer(self, k):
        return self.raw(self.pool.get_extra_key_buffer(k))

    def get_swa_key_buffer_radix(self, k):
        return self.raw(self.pool.get_swa_key_buffer_radix(k))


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


def dispatch(b, mode, q, layer, ratio, fb, pool, meta, sink):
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
        y = state(q, layer, ratio, fb, state.packed, meta, sink)
        state.expected = layer + 1
    except BaseException:
        b._hey_prefill_group = None
        raise
    if layer == 20:
        b._hey_prefill_group = None
    return y
