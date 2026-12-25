"""CP8 prefill: native W128 math, BF16 router and FP4 routed weights."""

from sglang.srt import flashmla_diag as _diag
from types import SimpleNamespace
import json
import os
import torch
import triton
from . import batched_route
from . import w128
from .align64 import StableLayout
from .projection import launch
from .combine import combine
from .scale_copy import effective_scales


def layer_backend(experts, requested):
    # Fp8MoEMethod.create_moe_runner resolves AUTO locally, not on the flags.
    method = getattr(experts, "quant_method", None)
    runner = getattr(method, "runner", None)
    return getattr(runner, "runner_backend", requested)


def triton_experts(experts, requested):
    if not (requested.is_auto() or requested.is_triton()):
        return False
    return layer_backend(experts, requested).is_triton()


# Local CP8 rows, independent of the server's configured chunk size.
MAX_ROWS = 6144
assert MAX_ROWS * 8 * 6 * 5120 < (1 << 31)


def supports_rows(layer_id, rows):
    return (
        0 <= layer_id < 40
        and (320 if layer_id < 21 else 512) <= rows <= MAX_ROWS
        and rows % 8 == 0
    )


def eligible(layer, x, ids, batch):
    from sglang.srt.models.deepseek_v4 import (
        get_is_capture_mode,
        get_exec,
        get_parallel,
        envs,
    )
    from sglang.srt.layers.moe.utils import get_moe_runner_backend
    from sglang.srt.layers.quantization.fp8 import _fp8_128_enabled

    par = get_parallel()
    m = layer.mlp
    if not (
        isinstance(x, torch.Tensor)
        and x.ndim == 2
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and x.is_contiguous()
        and x.shape[1] == 5120
        and supports_rows(m.layer_id, len(x))
        and ids is not None
        and ids.shape == (len(x) * 8,)
        and ids.device == x.device
        and ids.is_contiguous()
        and par.tp_size == par.attn_cp_size == 8
        and par.attn_cp_group is par.tp_group
        and par.moe_ep_size == par.attn_dp_size == 1
        and torch.distributed.get_world_size() == 8
        and batch.forward_mode.is_extend_without_speculative()
        and not get_is_capture_mode()
        and not torch.cuda.is_current_stream_capturing()
        and layer.config.model_type == "deepseek_v41"
        and 0 <= m.layer_id < 40
        and not m.is_hash
        and not m.num_fused_shared_experts
        and not m._shared_expert_tp1
        and not getattr(m, "_fuse_shared_experts_inside_sbo", False)
        and triton_experts(m.experts, get_moe_runner_backend())
        and not get_exec().moe.enable_eplb
        and not get_exec().deterministic.enable_deterministic_inference
    ):
        return False
    cfg = m.topk.topk_config
    shared = getattr(m, "shared_experts", None)
    return (
        shared is not None
        and m.shared_experts_is_fp8
        and shared.swiglu_limit == 10.0
        and not getattr(shared, "fused_quant", False)
        and cfg.top_k == 6
        and cfg.renormalize
        and cfg.routed_scaling_factor == 1.5
        and not cfg.apply_routed_scaling_factor_on_output
        and m.gate.weight.shape == (384, 5120)
        and getattr(m.gate, "e_score_correction_bias_vl", None) is not None
        and getattr(getattr(m.experts, "w13_weight", None), "shape", ())
        == (384, 576, 2560)
        and getattr(getattr(m.experts, "w2_weight", None), "shape", ())
        == (384, 5120, 144)
        and all(
            hasattr(mod.quant_method, "_convert_to_block_128")
            and not getattr(mod, "keep_plain_weight_layout", False)
            and not mod.quant_method.use_mxfp8
            and mod.quant_method.block_quant
            and (
                getattr(mod, "_fp8_block_128", False)
                or (
                    list(mod.quant_method.weight_block_size) == [32, 32]
                    and _fp8_128_enabled(mod.prefix)
                )
            )
            and mod.weight.dtype == torch.float8_e4m3fn
            for mod in (shared.gate_up_proj, shared.down_proj)
        )
    )


def scale_for(tensor, shape):
    value = tensor.view(torch.uint8)
    if value.shape == (shape[0], shape[2], shape[1]):
        value = value.transpose(1, 2)
    assert tuple(value.shape) == shape, (value.shape, shape)
    return value.contiguous()


def prepare_layer(m, tp):
    up, su, down, sd = w128.convert(
        m.shared_experts.gate_up_proj, m.shared_experts.down_proj
    )
    ex = m.experts
    key = (
        id(tp),
        *(
            id(z)
            for z in (up, su, down, sd, ex.w13_weight_scale_inv, ex.w2_weight_scale_inv)
        ),
    )
    plan = getattr(m, "_prefill_w128", None)
    if plan is None or plan.key != key:
        plan = SimpleNamespace(
            key=key,
            up=up,
            su=su,
            down=down,
            sd=sd,
            s13=scale_for(ex.w13_weight_scale_inv, (384, 160, 576)),
            s2=scale_for(ex.w2_weight_scale_inv, (384, 9, 5120)),
        )
        m._prefill_w128 = plan
    return plan


def workspace(tp, x, s2):
    if not hasattr(tp, "_prefill_w128"):
        from mctlassEx import FusedMoeGEMM

        cap = MAX_ROWS
        tp._prefill_w128 = SimpleNamespace(
            scale_work=torch.empty_like(s2),
            gemm=FusedMoeGEMM(),
            stable=StableLayout(
                torch.empty((cap * 8, 6), device=x.device, dtype=torch.int32), 4
            ),
        )
    return tp._prefill_w128


def prepare_collectives(sw, tp, x):
    from .order_plan import calibrate
    from .visibility_api import Mailbox

    if not hasattr(sw, "mailbox"):
        sw.mailbox = Mailbox(tp, MAX_ROWS)
        sw.orders = {}
        sw.comm = torch.cuda.Stream(device=x.device)
    rows = len(x)
    if rows in sw.orders:
        return

    # Never overwrite the framework CP buffer or IPC arena during calibration.
    order = calibrate(tp, x.new_empty((rows * 8, 5120)), tp.rank_in_group)
    # read.cu consumes eight BF16 values per load. Zero selects the fixed tree.
    valid = order is not None and order[1] % 8 == 0
    ok = x.new_tensor(int(valid), dtype=torch.int32)
    torch.distributed.all_reduce(
        ok, op=torch.distributed.ReduceOp.MIN, group=tp.device_group
    )
    sw.orders[rows] = order if int(ok) else None
    if sw.orders[rows] is not None and hasattr(sw.mailbox, "mx"):
        # Prepare the device plan together with calibration, outside Graph replay.
        sw.mailbox.mx.prepare(rows)
    if tp.rank_in_group == 0 and _diag.PREFILL:
        print("IPC_ORDER", rows, order[1:] if sw.orders[rows] else None, flush=True)


def restore_native(layer, tp):
    plan = getattr(layer.mlp, "_prefill_w128", None)
    if plan is not None and hasattr(plan, "parts"):
        from .packing import restore

        restore(layer, tp)
        if _diag.PREFILL and tp.rank_in_group == 0:
            print("PREFILL_W13_RESTORED", layer.mlp.layer_id, flush=True)


def run(layer, x, ids, tp, batch):
    if not 0 <= layer.mlp.layer_id < 21:
        return _original(layer, x, ids, tp, batch)
    from .packing import install
    from .overlap import run_eligible

    plan = prepare_layer(layer.mlp, tp)
    if not hasattr(plan, "parts"):
        install(layer, tp)
        if _diag.PREFILL and tp.rank_in_group == 0:
            print("PREFILL_W13_EXCHANGE", layer.mlp.layer_id, len(x), flush=True)
    return run_eligible(layer, x, ids, tp, batch)[1]


def _original(layer, x, ids, tp, batch):
    from sglang.kernels.ops.activation.silu_and_mul_clamp import silu_and_mul_clamp

    rows, rank = len(x), tp.rank_in_group
    plan = prepare_layer(layer.mlp, tp)
    sw = workspace(tp, x, plan.s2)
    from sglang.srt.layers.cp.interleave import (
        attn_cp_interleave_gather as dsa_cp_gather_hidden_states,
    )

    prepare_collectives(sw, tp, x)
    g = dsa_cp_gather_hidden_states(x)
    # Preserve the r016 W2 64X128X384_LOOPN scale-tail convention in scratch only.
    effective_scales[(triton.cdiv(plan.s2.numel(), 4096),)](
        plan.s2, sw.scale_work, plan.s2.numel(), 4096
    )
    from .activation import shared

    sh, (sc, ei, _) = batched_route.begin(
        layer, x, g, ids, tp, overlap=(sw.comm, lambda: shared(g, plan))
    )
    if sh is None:  # global gate route has no packed AllGather
        sh = shared(g, plan)
    sw.stable.build(ei, rank)
    width = rows * 48
    output = x.new_empty((width, 5120))
    wide = output.flatten()[: width * 576].view(width, 576)
    act = x.new_empty((width, 288))
    ex = layer.mlp.experts
    for m in (128, 16):
        launch(
            sw.gemm,
            g,
            ex.w13_weight,
            wide,
            plan.s13,
            sc,
            sw.stable.full[m],
            6,
            f"{m}X256X256",
            False,
        )
    silu_and_mul_clamp(wide, act, 10.0)
    launch(
        sw.gemm,
        act,
        ex.w2_weight,
        output,
        sw.scale_work,
        sc,
        sw.stable.native,
        1,
        "64X128X384_LOOPN",
        True,
    )
    routes = output.view(len(g), 6, 5120)
    if sw.orders[rows] is not None:
        codes, block, _ = sw.orders[rows]
        return sw.mailbox.push(routes, sh, codes, block, torch.empty_like(x), 2)
    n = rows * 5120
    combine[(triton.cdiv(n * 8, 1024),)](
        routes, sh, g, 1024, num_warps=4, enable_fp_fusion=False
    )
    return tp.all_reduce(g).narrow(0, rank * rows, rows)


# Diagnostic mode only. One record per layer and path in each scheduler process.
# Inspect CPU metadata only. Never read a device scalar or synchronize ranks.
if _diag.PREFILL:
    _decide = eligible
    _seen = set()

    def eligible(layer, x, ids, batch):
        from sglang.srt.layers.moe.utils import get_moe_runner_backend
        from sglang.srt.models.deepseek_v4 import get_parallel, envs

        selected = _decide(layer, x, ids, batch)
        m = layer.mlp
        rows = len(x) if isinstance(x, torch.Tensor) and x.ndim else 0
        key = (m.layer_id, selected, supports_rows(m.layer_id, rows))
        if key not in _seen:
            _seen.add(key)
            requested = get_moe_runner_backend()
            par = get_parallel()
            shared = getattr(m, "shared_experts", None)
            cfg = getattr(m.topk, "topk_config", None)
            info = dict(
                rank=par.tp_group.rank_in_group,
                layer=m.layer_id,
                rows=rows,
                batch=batch.batch_size,
                selected=selected,
                mode=str(batch.forward_mode),
                ids=list(ids.shape) if ids is not None else None,
                requested=str(requested),
                actual=str(layer_backend(m.experts, requested)),
                cp_is_tp=par.attn_cp_group is par.tp_group,
                model=layer.config.model_type,
                fp8=m.shared_experts_is_fp8,
                tp1=m._shared_expert_tp1,
                hash=m.is_hash,
                fused_quant=getattr(shared, "fused_quant", None),
                scale=getattr(cfg, "routed_scaling_factor", None),
                scale_out=getattr(cfg, "apply_routed_scaling_factor_on_output", None),
                w13=list(getattr(getattr(m.experts, "w13_weight", None), "shape", ())),
            )
            print("DS41_PREFILL_AUDIT " + json.dumps(info, default=str), flush=True)
        return selected
