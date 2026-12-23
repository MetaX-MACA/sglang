"""Qwen4 decode and speculative verification patches."""

from . import qsa_verify

PATCH_MODULES = (qsa_verify,)
