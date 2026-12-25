"""Adapt the fused CP8 prefill computation to the v1 FFN row contract."""

import os
from functools import partial

import torch
from sglang.srt.layers.layer_boundary.layout import TokenAxis
from sglang.srt.layers.layer_boundary.row_transport import ComputeTransport
from sglang.srt.layers.moe import get_moe_a2a_backend
from sglang.srt.runtime_context import get_parallel

from . import local_replay, service
from .packing import native_once


_KEEP_SHORT = os.getenv("DS41_CP8_KEEP_PACKED_SHORT", "0") == "1"


def _can_keep_short(layer, x, call):
    # A fragment smaller than one row per CP rank cannot use interleaving.
    # Reuse the same serial eager scratch used for a short CP fallback.
    if (
        call.tbo
        or not isinstance(x, torch.Tensor)
        or x.ndim != 2
        or not 0 < x.size(0) < 8
        or x.size(1) != 5120
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or torch.is_grad_enabled()
        or not get_moe_a2a_backend().is_none()
    ):
        return False
    par = get_parallel()
    if not (
        par.tp_size == par.attn_cp_size == 8
        and par.attn_cp_group is par.tp_group
        and par.moe_ep_size == par.attn_dp_size == 1
    ):
        return False
    plan = layer.mlp._prefill_w128
    sw = getattr(plan, "workspace", None)
    if (
        sw is None
        or not hasattr(plan, "local_tail")
        or layer.mlp.experts.w13_weight.data_ptr() != plan.w13_ptr
    ):
        return False
    # native_once creates the workspace on first use. A different owner
    # cannot safely share it without a synchronization.
    buf = getattr(sw, "plain_w13", None)
    return buf is None or buf[2] == torch.cuda.current_stream(x.device).cuda_stream


class FusedTransport(ComputeTransport):
    sum_in_return = True

    def __init__(self, rows, hidden_states, input_ids_global):
        self.rows = rows
        self.input = hidden_states
        self.input_ids_global = input_ids_global

    def compute(self, layer, hidden_states, batch):
        result = service.run(
            layer, hidden_states, self.input_ids_global, get_parallel().tp_group, batch
        )
        if result.shape != hidden_states.shape:
            raise ValueError("Fused CP8 MoE must return the local row shard")
        return result


def select(layer, hidden_states, batch, call, rows):
    cp = (
        not call.tbo
        and TokenAxis.ATTN_CP in rows.source.sharded
        and rows.group is not None
        and get_moe_a2a_backend().is_none()
    )
    if cp and service.eligible(layer, hidden_states, call.input_ids_global, batch):
        return FusedTransport(rows, hidden_states, call.input_ids_global), None
    if hasattr(getattr(layer.mlp, "_prefill_w128", None), "parts"):
        if (
            (cp or (_KEEP_SHORT and _can_keep_short(layer, hidden_states, call)))
            and isinstance(hidden_states, torch.Tensor)
            and 0 < len(hidden_states) < service.MAX_ROWS
            and batch.forward_mode.is_extend_without_speculative()
            and not torch.cuda.is_current_stream_capturing()
        ):
            return None, partial(native_once, layer.mlp)
        service.restore_native(layer, get_parallel().tp_group)
    return None, None


def invoke(layer, transport, x, batch):
    """Leave v1 pre-quantization, shared experts, reduction and mHC owned by S1."""
    mlp = getattr(transport, "native_mlp", None) or layer.mlp
    quant = getattr(transport, "pre_quant_input", None)
    topk = getattr(transport, "pre_topk_output", None)
    logits = transport.precomputed_router_logits
    if (
        local_replay.enabled
        and logits is None
        and getattr(transport, "_use_cp", False)
        and getattr(transport, "mlp_reduce_scatter", False)
        and not transport.return_moe_output
        and not transport.do_shared_local
        and quant is None
        and topk is None
        and isinstance(x, torch.Tensor)
        and x.ndim == 2
        and not getattr(layer.mlp.experts.quant_method, "use_mxfp4_w4a8", False)
    ):
        return local_replay.run(
            layer,
            partial(mlp, leave_output_sum=True),
            x,
            batch,
            transport.input_ids,
            transport.input_ids_global,
            False,
        )
    return mlp(
        x,
        batch,
        input_ids=transport.input_ids,
        input_ids_global=transport.input_ids_global,
        skip_shared_experts=transport.do_shared_local,
        pre_quant_input=quant,
        precomputed_router_logits=logits,
        pre_topk_output=topk,
        return_moe_output=transport.return_moe_output,
        leave_output_sum=True,
    )
