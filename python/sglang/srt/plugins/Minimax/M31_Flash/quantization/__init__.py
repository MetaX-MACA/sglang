# SPDX-License-Identifier: Apache-2.0
"""Quantization support shipped by the MiniMax-M3.1-Flash plugin."""

from .minimax_m3_mxfp4 import (
    MiniMaxM3Mxfp4Config,
    MiniMaxM3Mxfp4MoEMethod,
    minimax_m3_expert_dtype,
    minimax_m3_routed_quant_config,
)

__all__ = [
    "MiniMaxM3Mxfp4Config",
    "MiniMaxM3Mxfp4MoEMethod",
    "minimax_m3_expert_dtype",
    "minimax_m3_routed_quant_config",
]
