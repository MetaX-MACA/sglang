"""Full-attention KV storage for the QSA plugin."""

from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, unwrap_write_loc
from sglang.srt.utils.async_probe import maybe_detect_oob

from .int8_kv import packed_head_dim, scatter_int8_kv


class QSAInt8KVPool(MHATokenToKVPool):
    """Keep each head's scales inside its slot for PD, offloading and slot moves."""

    def __init__(self, *, head_dim, **kwargs):
        super().__init__(head_dim=packed_head_dim(head_dim), **kwargs)
        if self.kv_cache_layout != "nhd":
            raise ValueError("QSA INT8 KV requires NHD cache layout")

    def set_kv_buffer(
        self,
        layer,
        loc_info,
        cache_k,
        cache_v,
        k_scale=None,
        v_scale=None,
        layer_id_override=None,
        dcp_kv_mask=None,
    ):
        if dcp_kv_mask is not None:
            raise ValueError("QSA INT8 cache does not support masked DCP writes")
        loc, _, _ = unwrap_write_loc(loc_info)
        self._check_physical_write_loc(loc_info, "set_kv_buffer (QSA INT8)")
        maybe_detect_oob(loc, 0, self.size + self.page_size, "set_kv_buffer (QSA INT8)")
        layer_id = layer.layer_id if layer_id_override is None else layer_id_override
        index = layer_id - self.start_layer
        scatter_int8_kv(
            cache_k, cache_v, self.k_buffer[index], self.v_buffer[index], loc
        )
