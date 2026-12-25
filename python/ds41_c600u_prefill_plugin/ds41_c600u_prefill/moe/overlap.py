"""W128 CP8 Prefill state and global-gate branch."""

import torch
import triton
from ds41_c600u_prefill.moe import service
from sglang.srt.layers.cp.interleave import (
    attn_cp_interleave_gather as dsa_cp_gather_hidden_states,
)
from . import exchange
from .quant512 import activate_quant


def _state(layer, x, tp):
    plan = service.prepare_layer(layer.mlp, tp)
    sw = service.workspace(tp, x, plan.s2)
    service.prepare_collectives(sw, tp, x)
    if not hasattr(plan, "padded"):
        assert plan.down.shape == (5120, 384) and plan.sd.shape == (40, 3)
        w = plan.down.new_zeros((5120, 512))
        s = plan.sd.new_ones((40, 4))
        w[:, :384].copy_(plan.down)
        s[:, :3].copy_(plan.sd)
        plan.padded = (w, s)
    return sw, plan


def _serial(layer, x, ids, tp, sw, plan):
    # Preserve global-M routing and the original order if calibration fails.
    import deep_gemm

    g = dsa_cp_gather_hidden_states(x)
    n = plan.s2.numel()
    if len(x) >= 512:
        service.effective_scales[(triton.cdiv(n, 4096),)](
            plan.s2, sw.scale_work, n, 4096
        )
        _w2sc = sw.scale_work
    else:
        _w2sc = plan.s2
    _, (scores, experts, _) = service.batched_route.begin(layer, x, g, ids, tp)
    q, scale = activate_quant(service.w128.project(g, plan.up, plan.su))
    sh = torch.empty_like(g)
    deep_gemm.fp8_gemm_nt((q, scale), plan.padded, sh, recipe=(1, 128, 128))
    count = experts.numel()
    output = x.new_empty((count, 5120))
    ex = layer.mlp.experts
    rank = tp.rank_in_group
    from .exchange import project_experts

    layout = sw.deliver
    if len(x) < 512:
        from .short_layout import pack

        pack(layout, experts, rank, plan.parts[0])
        down_grid = layout.short_all
        down_key = layout.down_key
    else:
        layout.build(experts, rank, plan.parts[0])
        down_grid = layout.native
        down_key = "64X128X384_LOOPN"
    act = project_experts(sw, plan, tp, g, scores, experts, output)
    service.launch(
        sw.gemm, act, ex.w2_weight, output, _w2sc, scores, down_grid, 1, down_key, True
    )
    routes = output.view(len(g), 6, 5120)
    if sw.orders[len(x)] is None:
        service.combine[(triton.cdiv(g.numel(), 1024),)](
            routes, sh, g, 1024, num_warps=4, enable_fp_fusion=False
        )
        return tp.all_reduce(g).narrow(0, tp.rank_in_group * len(x), len(x))
    codes, block, _ = sw.orders[len(x)]
    return sw.mailbox.push(routes, sh, codes, block, torch.empty_like(x), 2)


def run_eligible(layer, x, ids, tp, batch):
    sw, plan = _state(layer, x, tp)
    if len(x) <= 320 or 4672 <= len(x) * 8 <= 4736:
        return "global", _serial(layer, x, ids, tp, sw, plan)
    if sw.orders[len(x)] is None:
        return "uncalibrated", _serial(layer, x, ids, tp, sw, plan)
    return "exchange", exchange.run(layer, x, ids, tp, batch, "exchange")
