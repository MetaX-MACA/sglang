"""Small CP8 input maps. Keep the native reader for short queries.
Share the map only for consecutive consumers of one immutable index group.
"""

import torch
from sglang.srt.runtime_context import get_parallel


def inputs(b, fb, p, c, k, r, meta, page, ex):
    def raw():
        return c.layer_inputs(r, meta, page)

    if (
        not 2 <= k < 20
        or r != 2
        or page != 128
        or ex is None
        or p.layer_transfer_counter is not None
        or b.hisparse_coordinator is not None
        or not b.is_dsv41
        or b.is_dspark_draft
        or b.trtllm_attn
        or p.request_window is not None
        or b.forward_metadata.late_layer_tail is not None
        or fb.attn_cp_metadata is None
        or not fb.forward_mode.is_extend_without_speculative()
        or torch.cuda.is_current_stream_capturing()
        or torch.is_grad_enabled()
    ):
        return raw()
    par = get_parallel()
    if par.tp_size != 8 or par.attn_cp_size != 8 or par.attn_tp_size != 1:
        return raw()
    source = p.source_layer_of(k)
    if source != 2 + (k - 2) // 6 * 6:
        return raw()
    have = getattr(c, "_cp8_tied", None)
    if have is None:
        cfg = b.model_runner.model_config.hf_text_config
        have = c._cp8_tied = tuple(getattr(cfg, "kv_source_layer_ids", ()) or ()) == (
            2,
            8,
            14,
            20,
        ) and tuple(getattr(cfg, "index_source_layer_ids", ()) or ()) == (
            2,
            8,
            14,
            20,
            24,
            28,
            32,
            36,
        )
    if not have:
        return raw()
    buf = meta.sparse_raw_indices(r)
    if buf is None:
        return raw()
    st = torch.cuda.current_stream().cuda_stream
    prior = getattr(c, "_cp8_shared_kv", None)
    key = (
        source,
        id(fb),
        id(b.forward_metadata),
        id(meta),
        id(p),
        id(buf),
        buf.data_ptr(),
        buf.shape,
        buf.stride(),
        meta.page_table.data_ptr(),
        ex.data_ptr(),
        ex.shape,
        ex.stride(),
        page,
        st,
    )
    hold = getattr(c, "_cp8_small", None)
    if (
        k != source
        and hold is not None
        and hold[0] == k - 1
        and hold[1] == key
        and hold[2] is buf
        and prior is not None
        and prior[0] == k - 1
        and prior[1] is hold[3][0]
        and prior[2] is not None
        and prior[2][0] == source
        and c.compressed[r].dequantized_source == prior[2]
    ):
        maps = hold[3]
    else:
        maps = raw()
    c._cp8_small = (k, key, buf, maps) if (k - source) < 5 else None
    return maps
