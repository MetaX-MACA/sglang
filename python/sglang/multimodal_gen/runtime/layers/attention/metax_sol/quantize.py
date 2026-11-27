# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
import torch
from .pilot import BLOCK

def _quantize_and_pool(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                       multiplier: float, *, mean_k: torch.Tensor | None = None,
                       balance: torch.Tensor | None = None,
                       block_q_mean: torch.Tensor | None = None,
                       center_q: bool = False):
    from .quantization import sol_attn_fp8 as native

    length, heads, dim = q.shape
    blocks = length // BLOCK
    outputs = [torch.empty((heads, length, dim), device=q.device,
                           dtype=torch.float8_e4m3fn) for _ in range(3)]
    scales = [torch.empty((heads, blocks), device=q.device,
                          dtype=torch.float32) for _ in range(3)]
    pools = [block_q_mean if block_q_mean is not None else
             torch.empty((heads, blocks, dim), device=q.device,
                         dtype=torch.float32),
             torch.empty((heads, blocks, dim), device=q.device,
                         dtype=torch.float32)]
    args = (
        q.data_ptr(), k.data_ptr(), v.data_ptr(),
        *(x.data_ptr() for x in (*outputs, *scales, *pools)),
        length, heads, q.stride(1), q.stride(0), k.stride(1), k.stride(0),
        v.stride(1), v.stride(0), multiplier)
    if (mean_k is None) != (balance is None):
        raise ValueError("mean_k and balance must be supplied together")
    if (block_q_mean is None) != (balance is None):
        raise ValueError("block_q_mean is required with balance")
    if center_q and balance is None:
        raise ValueError("Q centering requires mean and balance")
    if mean_k is None:
        native.run_quant_qkv_pool(*args)
    elif center_q:
        native.run_quant_qkv_pool_centered(
            *args, mean_k.data_ptr(), balance.data_ptr(), block_q_mean.data_ptr())
    else:
        native.run_quant_qkv_pool_balanced(*args, mean_k.data_ptr(), balance.data_ptr())
    return (outputs[0], scales[0], pools[0], outputs[1], scales[1], pools[1],
            outputs[2], scales[2])


