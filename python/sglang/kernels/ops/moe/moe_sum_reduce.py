# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
from __future__ import annotations

import torch

from sglang.srt.environ import envs
from sglang.srt.utils.device import is_maca

_is_maca = is_maca()


def moe_sum_reduce(
    input: torch.Tensor,
    output: torch.Tensor,
    scaling_factor: float,
) -> torch.Tensor | None:
    """Reduce routed expert outputs with the selected MACA kernel backend."""
    if _is_maca and envs.MX_ENABLE_DEEP_GEMM_OPS.get():
        from deep_gemm import moe_sum_reduce as deep_gemm_moe_sum_reduce

        return deep_gemm_moe_sum_reduce(
            input,
            output=output,
            scaling_factor=float(scaling_factor),
            backend="maca_c",
        )

    from sgl_kernel import moe_sum_reduce as sgl_kernel_moe_sum_reduce

    return sgl_kernel_moe_sum_reduce(input, output, scaling_factor)
