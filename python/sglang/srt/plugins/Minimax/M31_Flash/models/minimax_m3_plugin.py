import torch
from torch import nn

import sglang.srt.models.minimax_m3 as _mm

from sglang.srt.layers.moe.utils import is_shared_experts_fusion_disabled

from ..quantization import minimax_m3_expert_dtype, minimax_m3_routed_quant_config


def _validate_expert_coverage(model):
    """Assert every routed expert/shard was loaded (FP4 checkpoints only)."""
    from ..quantization import MiniMaxM3Mxfp4MoEMethod

    for module in model.modules():
        method = getattr(module, "quant_method", None)
        if isinstance(method, MiniMaxM3Mxfp4MoEMethod):
            method.validate_checkpoint_coverage(module)


class MiniMaxM3MoE(_mm.MiniMaxM3MoE):
    """Per-layer MoE.  For ``expert_dtype == fp4`` the routed experts are built
    with the MiniMax MXFP4 method (BF16 inputs), shared/dense stay FP8, and the
    shared expert is never fused into the quantized routed path."""

    def __init__(
        self,
        config,
        layer_id,
        quant_config=None,
        alt_stream=None,
        prefix="",
    ):
        # Non-FP4 checkpoints behave exactly like the base: delegate fully.
        if minimax_m3_expert_dtype(config) != "fp4":
            return super().__init__(
                config,
                layer_id,
                quant_config=quant_config,
                alt_stream=alt_stream,
                prefix=prefix,
            )

        # ---- FP4 routed-expert path (mirrors base __init__) ----
        nn.Module.__init__(self)  # init the module base, bypass the FP8 builder
        self.tp_size = _mm.get_parallel().tp_size
        self.config = config
        self.alt_stream = alt_stream
        self.n_shared_experts = getattr(config, "n_shared_experts", None)
        self.num_fused_shared_experts = (
            0
            if (
                minimax_m3_expert_dtype(config) == "fp4"
                or is_shared_experts_fusion_disabled()
            )
            else config.n_shared_experts
        )

        routed_quant_config = minimax_m3_routed_quant_config(config, quant_config)
        if (
            minimax_m3_expert_dtype(config) == "fp4"
            and _mm.get_exec().moe.ep_num_redundant_experts
        ):
            raise ValueError("MiniMax-M3 RTN does not yet support redundant experts")

        if self.tp_size > config.num_local_experts:
            raise ValueError(
                f"Tensor parallel size {self.tp_size} is greater than "
                f"the number of experts {config.num_local_experts}."
            )
        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.0)
        self.use_routing_bias = getattr(config, "use_routing_bias", False)
        if self.use_routing_bias:
            self.e_score_correction_bias = nn.Parameter(
                torch.empty(config.num_local_experts, dtype=torch.float32)
            )
            self.e_score_correction_bias.weight_loader = (
                _mm.MiniMaxM3MoE.ebias_weight_loader
            )
        else:
            self.e_score_correction_bias = None

        self.experts = _mm.get_moe_impl_class(routed_quant_config)(
            num_experts=config.num_local_experts
            + self.num_fused_shared_experts
            + _mm.get_exec().moe.ep_num_redundant_experts,
            num_fused_shared_experts=self.num_fused_shared_experts,
            top_k=config.num_experts_per_tok + self.num_fused_shared_experts,
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            layer_id=layer_id,
            quant_config=routed_quant_config,
            activation="silu",
            is_gated=True,
            gemm1_alpha=config.swiglu_alpha,
            gemm1_beta=1.0,
            gemm1_clamp_limit=config.swiglu_limit,
            prefix=_mm.add_prefix("experts", prefix),
            gate_up_interleaved=False,
        )
        self.experts._minimax_activation = (
            "swigluoai" if config.hidden_act == "swigluoai" else "swiglu"
        )
        self.topk = _mm.TopK(
            top_k=config.num_experts_per_tok,
            renormalize=True,
            layer_id=layer_id,
            scoring_func=config.scoring_func,
            correction_bias=self.e_score_correction_bias,
            routed_scaling_factor=self.routed_scaling_factor,
            apply_routed_scaling_factor_on_output=True,
        )
        self.topk.bind_runner_backend(self.experts.runner_backend)

        # Shared expert: keep the original FP8 config (not routed_quant_config).
        if self.n_shared_experts is not None and self.num_fused_shared_experts == 0:
            intermediate_size = config.intermediate_size * self.n_shared_experts
            shared_experts_tp1 = (
                _mm.get_moe_a2a_backend().is_deepep()
                or _mm.get_moe_a2a_backend().is_ascend_ops()
                or _mm.get_moe_a2a_backend().is_megamoe()
            )
            self.shared_experts = _mm.MiniMaxM3MLP(
                config=config,
                quant_config=quant_config,
                prefix=_mm.add_prefix("shared_experts", prefix),
                reduce_results=False,
                intermediate_size=intermediate_size,
                parallel_group="replicated" if shared_experts_tp1 else "tp",
            )
        else:
            self.shared_experts = None

        self.bf16_router_gemm = _mm.envs.SGLANG_OPT_USE_BF16_ROUTER_GEMM.get()
        self.gate = _mm.ReplicatedLinear(
            config.hidden_size,
            config.num_local_experts,
            bias=False,
            params_dtype=torch.bfloat16 if self.bf16_router_gemm else torch.float32,
            quant_config=None,
            prefix=_mm.add_prefix("gate", prefix),
        )
        self.tiny_router_gemm_max_tokens = _mm.tiny_router_gemm_max_tokens(
            num_experts=config.num_local_experts,
            hidden_size=config.hidden_size,
            weight_dtype=self.gate.weight.dtype,
        )

        self.layer_id = layer_id
        self.trtllm_decode_with_mega_moe = (
            _mm.get_moe_a2a_backend().is_megamoe()
            and _mm.get_moe_runner_backend().is_flashinfer_trtllm_routed()
        )
        if self.trtllm_decode_with_mega_moe and (
            _mm.get_parallel().attn_tp_group.ranks
            != _mm.get_parallel().moe_ep_group.ranks
        ):
            raise ValueError(
                "M3.1 hybrid MoE requires matching attention TP and MoE EP groups"
            )

        if _mm.get_moe_a2a_backend().is_deepep():
            self.top_k = config.num_experts_per_tok

        self.supports_deferred_finalize = (
            self.tp_size > 1
            and self.shared_experts is not None
            and _mm.get_moe_a2a_backend().is_none()
            and _mm.get_moe_runner_backend().is_flashinfer_trtllm_routed()
            and self.experts.supports_deferred_finalize
        )


# Class to HookRegistry.REPLACE in place of the in-tree per-layer MoE.
MOE_CLASS = MiniMaxM3MoE

# Pull the architecture-entry submodule in last: it imports
# ``_validate_expert_coverage`` from ``minimax_m3_plugin``, so it must be defined first.
from . import minimax_m3_vl_plugin  # noqa: E402, F401