"""Qwen runtime features."""

from . import multimem_all_gather

PATCH_MODULES = (multimem_all_gather,)
