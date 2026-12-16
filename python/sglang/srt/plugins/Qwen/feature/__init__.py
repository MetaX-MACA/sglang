"""Qwen runtime features."""

from . import hicache, multimem_all_gather, qsa

PATCH_MODULES = (multimem_all_gather, qsa, hicache)
