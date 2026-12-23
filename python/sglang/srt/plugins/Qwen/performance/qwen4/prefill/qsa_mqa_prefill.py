"""Limit QSA prefill pipeline depth to the MACA device's shared memory."""

import torch

from sglang.srt.plugins.hook_registry import HookType


def limit_prefill_stages(stages, block_q, heads, block_n, head_dim, dtype):
    # One Q tile stays resident and each pipeline stage adds one K tile.
    # On C500, a BF16 128x128 Q tile leaves 32 KiB for two 64x128 K tiles.
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    row_bytes = head_dim * dtype.itemsize
    q_bytes = block_q * heads * row_bytes
    stage_bytes = block_n * row_bytes
    max_stages = (device.shared_memory_per_block - q_bytes) // stage_bytes
    return max(1, min(stages, max_stages))


def hooks():
    target = "sglang.srt.layers.attention.qsa.mqa._prefill_num_stages"
    return ((target, limit_prefill_stages, HookType.AFTER),)
