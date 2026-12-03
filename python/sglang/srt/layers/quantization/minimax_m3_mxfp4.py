# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-only RTN experts: packed E2M1 + byte-exact E8M0, BF16 inputs.

The parent MXFP4 method owns allocation, scale layout and MetaX kernels.  This
adapter only selects that method and validates the per-expert checkpoint ABI.
Dense and shared-expert linears must retain the original FP8 config.
"""

import os

import torch

from sglang.srt.layers.moe.utils import get_moe_a2a_backend, get_moe_runner_backend
from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config, Mxfp4MoEMethod
from sglang.srt.runtime_context import get_exec
from sglang.srt.utils import is_maca


def minimax_m3_expert_dtype(config):
    dtype = getattr(config, "expert_dtype", "fp8")
    if dtype not in ("fp4", "fp8"):
        raise ValueError(f"MiniMax-M3 expert_dtype must be fp4 or fp8, got {dtype!r}")
    return dtype


def minimax_m3_routed_quant_config(config, quant_config):
    if minimax_m3_expert_dtype(config) != "fp4":
        return quant_config
    if quant_config is None or quant_config.get_name() != "fp8":
        raise ValueError("MiniMax-M3 RTN requires the original FP8 linear config")
    if getattr(config, "hidden_act", None) != "swigluoai":
        raise ValueError("MiniMax-M3 RTN requires SwiGLU-OAI")
    return MiniMaxM3Mxfp4Config()


class MiniMaxM3Mxfp4Config(Mxfp4Config):
    def __init__(self):
        super().__init__(is_checkpoint_mxfp4_serialized=True)

    def get_quant_method(self, layer, prefix):
        # This config is passed only to MiniMaxM3MoE.experts, never linears.
        return MiniMaxM3Mxfp4MoEMethod(prefix)


class MiniMaxM3Mxfp4MoEMethod(Mxfp4MoEMethod):
    def __init__(self, prefix):
        if not is_maca() or not get_moe_runner_backend().is_triton():
            raise ValueError(
                "MiniMax-M3 RTN W4A16 requires MetaX --moe-runner-backend triton"
            )
        if not get_moe_a2a_backend().is_none():
            raise ValueError("MiniMax-M3 RTN currently requires --moe-a2a-backend none")
        if os.environ.get("ENABLE_MCTLASS_FUSED_MOE_PYTHON_API", "1") != "1":
            raise ValueError(
                "MiniMax-M3 RTN requires ENABLE_MCTLASS_FUSED_MOE_PYTHON_API=1"
            )
        super().__init__(prefix)
        self._loaded_slots = {}

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        with_bias=False,
        **extra_weight_attrs,
    ):
        if params_dtype != torch.bfloat16:
            raise ValueError("MiniMax-M3 RTN W4A16 requires --dtype bfloat16")
        if hidden_size % 32 or intermediate_size_per_partition % 32:
            raise ValueError("MiniMax-M3 RTN TP shards must align to group32")
        if with_bias or layer.moe_ep_size != 1 or layer.num_fused_shared_experts:
            raise ValueError(
                "MiniMax-M3 RTN does not support bias, EP or fused shared experts"
            )
        if (
            layer.use_presharded_weights
            or layer._num_local_routed != layer._num_global_routed
        ):
            raise ValueError(
                "MiniMax-M3 RTN does not support presharded weights or EPLB replicas"
            )
        # The default loader also installs identity placement metadata without
        # EPLB. Accept that, but not dynamic/reordered/replicated physical slots.
        from sglang.srt.eplb.expert_location import get_global_expert_location_metadata

        metadata = get_global_expert_location_metadata()
        if get_exec().moe.enable_eplb or (
            metadata is not None
            and metadata.physical_to_logical_map_cpu[layer.layer_id].tolist()
            != list(range(num_experts))
        ):
            raise ValueError("MiniMax-M3 RTN does not yet support EPLB placement")
        super().create_weights(
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            with_bias=with_bias,
            **extra_weight_attrs,
        )
        if (
            self.hidden_size != hidden_size
            or self.intermediate_size_per_partition != intermediate_size_per_partition
        ):
            raise ValueError("MiniMax-M3 RTN refuses padded expert allocation")
        for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
            param = getattr(layer, name)
            self._loaded_slots[name] = set()
            param.weight_loader = self._strict_loader(layer, name, param.weight_loader)

    def _strict_loader(self, layer, name, original):
        def load(param, loaded_weight, weight_name, shard_id, expert_id):
            allowed = ("w1", "w3") if name.startswith("w13_") else ("w2",)
            if shard_id not in allowed or expert_id is None:
                raise ValueError(
                    f"{weight_name}: expected individual expert/shard {allowed}"
                )
            local_id = layer._map_global_expert_id_to_local_expert_id(expert_id)
            if not 0 <= local_id < param.shape[0]:
                raise ValueError(f"{weight_name}: invalid expert {expert_id}")
            if loaded_weight.ndim != 2:
                raise ValueError(f"{weight_name}: expected per-expert 2D tensor")
            if name.endswith("_scale"):
                if loaded_weight.dtype not in (torch.float8_e8m0fnu, torch.uint8):
                    raise ValueError(f"{weight_name}: expected E8M0 scale bytes")
                # Numerical conversion would turn scale 1.0 (byte 127) into 1.
                loaded_weight = loaded_weight.view(torch.uint8)
            elif loaded_weight.dtype != torch.uint8:
                raise ValueError(f"{weight_name}: expected packed uint8 E2M1")
            expected = list(param.shape[1:])
            shard_dim = 0 if shard_id in ("w1", "w3") else 1
            if name.startswith("w13_"):
                expected[0] //= 2
            expected[shard_dim] *= layer.moe_tp_size
            if tuple(loaded_weight.shape) != tuple(expected):
                raise ValueError(
                    f"{weight_name}: expected checkpoint shape {tuple(expected)}, "
                    f"got {tuple(loaded_weight.shape)}; refusing partial/padded copy"
                )
            original(
                param,
                loaded_weight,
                weight_name,
                shard_id=shard_id,
                expert_id=expert_id,
            )
            self._loaded_slots[name].add((local_id, shard_id))

        return load

    def validate_checkpoint_coverage(self, layer):
        for name, seen in self._loaded_slots.items():
            shards = ("w1", "w3") if name.startswith("w13_") else ("w2",)
            expected = {(e, s) for e in range(layer.num_local_experts) for s in shards}
            missing = expected - seen
            if missing:
                raise ValueError(
                    f"MiniMax-M3 RTN incomplete {name}: {len(missing)} missing slots, "
                    f"examples={sorted(missing)[:8]}"
                )

    def create_moe_runner(self, layer, moe_runner_config):
        if (
            moe_runner_config.gate_up_interleaved
            or moe_runner_config.activation != "silu"
            or not moe_runner_config.is_gated
            or moe_runner_config.gemm1_alpha is None
            or moe_runner_config.gemm1_beta != 1.0
            or moe_runner_config.gemm1_clamp_limit is None
        ):
            raise ValueError(
                "MiniMax-M3 RTN requires non-interleaved SwiGLU-OAI, beta=1"
            )
        # FusedMoE reads the global env before this hook; override only this
        # FP4 layer so it cannot interpret BF16 input/output as packed FP8.
        layer.use_fused_quant = False
        super().create_moe_runner(layer, moe_runner_config)

    def process_weights_after_loading(self, layer):
        self.validate_checkpoint_coverage(layer)
        super().process_weights_after_loading(layer)

    def apply(self, layer, dispatch_output):
        if (
            not isinstance(dispatch_output.hidden_states, torch.Tensor)
            or dispatch_output.hidden_states.dtype != torch.bfloat16
        ):
            raise ValueError("MiniMax-M3 RTN W4A16 requires BF16 expert activations")
        return super().apply(layer, dispatch_output)
