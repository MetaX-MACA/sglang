# SPDX-License-Identifier: Apache-2.0
"""Serialized Comfy ConvRot H256 weights with the MACA INT8 GEMM."""

import functools

import torch
from torch.nn import Parameter

from sglang.multimodal_gen.runtime.layers.linear import LinearMethodBase
from sglang.multimodal_gen.runtime.utils.weight_attrs import set_weight_attrs


@functools.cache
def _h256_matrix(device: torch.device) -> torch.Tensor:
    matrix = torch.eye(256, dtype=torch.float32, device="cpu")
    for stride in (1, 4, 16, 64):
        a, b, c, d = matrix.reshape(-1, 4, stride).unbind(1)
        matrix = torch.stack(
            (a + b + c - d, a + b - c + d, a - b + c + d, -a + b + c + d), 1
        ).reshape(256, 256)
    return (matrix / 16).to(device=device, dtype=torch.bfloat16)


def convrot_h256(x: torch.Tensor) -> torch.Tensor:
    """Rotate each group with the normalized regular Hadamard matrix."""
    if x.dtype != torch.bfloat16 or x.shape[-1] % 256:
        raise ValueError(
            "H3 ConvRot requires BF16 activations with width divisible by 256"
        )
    return torch.matmul(x.reshape(-1, 256), _h256_matrix(x.device)).reshape_as(x)


class ConvRotLinearMethod(LinearMethodBase):
    """Load the original [N, K] weights and [N, 1] FP32 row scales."""

    is_checkpoint_serialized = True

    def __init__(self, quant_config, group_size: int):
        self.quant_config = quant_config
        self.group_size = group_size

    def create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        **attrs,
    ):
        n = sum(output_partition_sizes)
        if input_size_per_partition % self.group_size:
            raise ValueError(
                "TP partition splits a ConvRot H256 group; use TP=1 and Ulysses"
            )
        weight = Parameter(
            torch.empty(n, input_size_per_partition, dtype=torch.int8),
            requires_grad=False,
        )
        set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0, **attrs})
        layer.register_parameter("weight", weight)
        scale = Parameter(torch.empty(n, 1, dtype=torch.float32), requires_grad=False)
        set_weight_attrs(scale, {"output_dim": 0, **attrs})
        layer.register_parameter("weight_scale", scale)

    def process_weights_after_loading(self, layer):
        self.quant_config.note_loaded()

    def apply(self, layer, x, bias=None):
        from sgl_kernel import scaled_int8_quant
        from sgl_kernel.cutlass_mm import cutlass_scaled_mm

        shape = x.shape
        rotated = convrot_h256(x.reshape(-1, shape[-1]).contiguous())
        q, scale, _ = scaled_int8_quant(rotated, symmetric=True)
        # Bound MACA GEMM input/output byte spans to INT32, including its
        # 256-row tiles. Rotation and quantization retain their full inputs.
        # Preserve the checkpoint layout for offloading and weight reloads.
        weight = layer.weight.t()
        n = weight.shape[1]
        rows = max(1, ((2**31 - 1) // max(q.shape[1], 2 * n) // 256) * 256)
        if q.shape[0] <= rows:
            out = cutlass_scaled_mm(
                q, weight, scale, layer.weight_scale, torch.bfloat16, bias
            )
        else:
            out = torch.empty((q.shape[0], n), device=q.device, dtype=torch.bfloat16)
            for start in range(0, q.shape[0], rows):
                stop = min(start + rows, q.shape[0])
                row_scale = scale if scale.numel() == 1 else scale[start:stop]
                cutlass_scaled_mm(
                    q[start:stop],
                    weight,
                    row_scale,
                    layer.weight_scale,
                    torch.bfloat16,
                    bias,
                    out=out[start:stop],
                )
        return out.reshape(*shape[:-1], out.shape[-1])
