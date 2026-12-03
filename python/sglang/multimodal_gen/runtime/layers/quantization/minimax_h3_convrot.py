# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""MACA executor for serialized Comfy INT8 ConvRot linear layers.

The upstream kitchen_int8 executor (KitchenInt8LinearMethod) runs the fused
comfy_kitchen CUDA kernel, which is unavailable on MetaX MACA hosts. This
module executes the same serialized layout -- int8 weight [N, K] with a
per-output-channel FP32 scale [N, 1] -- with the H256 randomized-Hadamard
rotation and the MACA sgl_kernel INT8 GEMM, tiling large batches to keep
GEMM byte spans inside INT32.
"""

import torch
from torch.nn import Parameter

from sglang.multimodal_gen.runtime.layers.linear import LinearMethodBase
from sglang.multimodal_gen.runtime.utils.weight_attrs import set_weight_attrs

_MATRICES = {}


def convrot_h256(x):
    """Cache the normalized H256 rotation and multiply in BF16, as in latest."""
    if x.dtype != torch.bfloat16 or x.shape[-1] % 256:
        raise ValueError('H3 ConvRot requires BF16 activations with width divisible by 256')
    key = (x.device, x.dtype)
    matrix = _MATRICES.get(key)
    if matrix is None:
        matrix = torch.eye(256, dtype=torch.float32)
        for stride in (1, 4, 16, 64):
            a, b, c, d = matrix.reshape(-1, 4, stride).unbind(1)
            matrix = torch.stack((a+b+c-d, a+b-c+d, a-b+c+d, -a+b+c+d), 1).reshape(256, 256)
        matrix = (matrix * 0.0625).to(device=x.device, dtype=x.dtype)
        _MATRICES[key] = matrix
    return torch.matmul(x.reshape(-1, 256), matrix).reshape_as(x)


class ConvRotLinearMethod(LinearMethodBase):
    """Method layer that KitchenInt8Config dispatches to on MetaX MACA hosts."""

    def __init__(self, group_size=256):
        # Only the H256 rotation is implemented, matching the pruned H3
        # ConvRot checkpoints.
        if group_size != 256:
            raise ValueError(
                'The MACA ConvRot executor implements the H256 rotation only, '
                f'got group size {group_size}'
            )
        self.group_size = group_size

    def create_weights(self, layer, input_size_per_partition, output_partition_sizes,
                       input_size, output_size, params_dtype, **attrs):
        n = sum(output_partition_sizes)
        if input_size_per_partition % self.group_size:
            raise ValueError('TP partition splits a ConvRot H256 group; use TP=1 and Ulysses')
        weight = Parameter(torch.empty(n, input_size_per_partition, dtype=torch.int8), requires_grad=False)
        set_weight_attrs(weight, {'input_dim': 1, 'output_dim': 0, **attrs})
        layer.register_parameter('weight', weight)
        scale = Parameter(torch.empty(n, 1, dtype=torch.float32), requires_grad=False)
        set_weight_attrs(scale, {'output_dim': 0, **attrs})
        layer.register_parameter('weight_scale', scale)

    def process_weights_after_loading(self, layer):
        layer.weight.data = layer.weight.data.t()

    def apply(self, layer, x, bias=None):
        from sgl_kernel import scaled_int8_quant
        from sgl_kernel.cutlass_mm import cutlass_scaled_mm

        shape = x.shape
        rotated = convrot_h256(x.reshape(-1, shape[-1]).contiguous())
        q, scale, _ = scaled_int8_quant(rotated, symmetric=True)
        # Bound MACA GEMM input/output byte spans to INT32, including its
        # 256-row tiles. Rotation and quantization retain their full inputs.
        n = layer.weight.shape[1]
        rows = max(1, ((2**31 - 1) // max(q.shape[1], 2 * n) // 256) * 256)
        if q.shape[0] <= rows:
            out = cutlass_scaled_mm(q, layer.weight, scale, layer.weight_scale, torch.bfloat16, bias)
        else:
            out = torch.empty((q.shape[0], n), device=q.device, dtype=torch.bfloat16)
            for start in range(0, q.shape[0], rows):
                stop = min(start + rows, q.shape[0])
                row_scale = scale if scale.numel() == 1 else scale[start:stop]
                cutlass_scaled_mm(q[start:stop], layer.weight, row_scale, layer.weight_scale,
                                  torch.bfloat16, bias, out=out[start:stop])
        return out.reshape(*shape[:-1], out.shape[-1])
