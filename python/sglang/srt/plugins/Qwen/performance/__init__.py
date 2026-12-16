"""Optional Qwen performance optimizations."""

from . import masked_int8

PATCH_MODULES = (masked_int8,)
