"""MetaX performance optimizations registered by the runtime patch package."""

from .qwen4 import decode
from . import (
    fa3_fp8_cast,
    flashinfer_workspace,
    masked_int8,
    pp_extend_sync,
    qsa_mqa_decode,
)
from .qwen4 import prefill

PATCH_MODULES = (
    fa3_fp8_cast,
    qsa_mqa_decode,
    *decode.PATCH_MODULES,
    masked_int8,
    flashinfer_workspace,
    pp_extend_sync,
    *prefill.PATCH_MODULES,
)
