from __future__ import annotations

from enum import Enum

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.dsv4_index_cache import get_dsv4_index_cache_type
from sglang.srt.utils import is_maca


class DSV4IndexCacheKind(Enum):
    FP4 = "fp4"
    FP8 = "fp8"
    INT8 = "int8"
    BF16 = "bf16"

    def slot_bytes(self, index_head_dim: int) -> int:
        """Bytes of one index-K slot, payload plus its per-row scale."""
        if self is DSV4IndexCacheKind.BF16:
            return 2 * index_head_dim
        if self is DSV4IndexCacheKind.FP4:
            # index_head_dim // 2 payload bytes + 4B ue8m0 scale per 32 values
            return index_head_dim // 2 + index_head_dim // 32
        # One byte per value (fp8 or int8) + a 4B float32 scale per 128 values
        return index_head_dim + index_head_dim // 128 * 4

    @property
    def buffer_dtype(self) -> torch.dtype:
        """The dtype the index-K pool exposes the slot bytes as."""
        if self is DSV4IndexCacheKind.BF16:
            return torch.bfloat16
        return torch.int8 if self.is_int8 else torch.uint8

    @property
    def is_fp4(self) -> bool:
        return self is DSV4IndexCacheKind.FP4

    @property
    def is_fp8(self) -> bool:
        return self is DSV4IndexCacheKind.FP8

    @property
    def is_int8(self) -> bool:
        return self is DSV4IndexCacheKind.INT8


def dsv4_index_cache_kind() -> DSV4IndexCacheKind:
    """Resolve the model's configured index format after server defaults are applied."""
    if is_maca():
        return DSV4IndexCacheKind(get_dsv4_index_cache_type())
    if envs.SGLANG_DSV4_INDEX_CACHE_TYPE.get() == "fp8":
        return DSV4IndexCacheKind.FP8
    return DSV4IndexCacheKind.FP4
