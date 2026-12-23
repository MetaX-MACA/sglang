"""Qwen4 target prefill optimizations."""

from . import qsa_mqa_prefill

PATCH_MODULES = (qsa_mqa_prefill,)
