"""Qwen runtime features."""

from . import gdn_flashinfer, hicache, multimem_all_gather, qsa

PATCH_MODULES = (multimem_all_gather, qsa, hicache, gdn_flashinfer)
