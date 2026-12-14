# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Kimi-K3 entry points for the shared dense/sparse INT8 MLA codec."""

import torch

from sglang.kernels.ops.kvcache.mla_int8 import (
    dequantize_paged,
    quantize_k_cache_int8_separate,
)


def dequantize_k_cache_paged_int8(
    quant_k_cache: torch.Tensor,
    page_table_1_flattened: torch.Tensor,
    group_size: int = 128,
    num_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    assert quant_k_cache.shape[-1] == 656
    assert group_size == 128
    return dequantize_paged(quant_k_cache, page_table_1_flattened, num_tokens=num_tokens)


def dequantize_k_cache_paged_int8_to_workspace(
    quant_k_cache: torch.Tensor,
    page_table_1_flattened: torch.Tensor,
    output: torch.Tensor,
    num_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    assert quant_k_cache.shape[-1] == 656
    output = output.view(-1, 576)
    return dequantize_paged(
        quant_k_cache, page_table_1_flattened,
        out=output, num_tokens=num_tokens, scatter=True,
    )
