"""MetaX performance optimizations registered by the runtime patch package."""

from . import fa3_fp8_cast, masked_int8, qsa_mqa_decode

PATCH_MODULES = (fa3_fp8_cast, qsa_mqa_decode, masked_int8)