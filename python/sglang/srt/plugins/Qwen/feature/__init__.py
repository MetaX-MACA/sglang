"""MetaX features registered by the runtime patch package."""

from . import fa3_bf16_kv, fa3_fp8_kv, flashinfer_allreduce_fusion

PATCH_MODULES = (fa3_fp8_kv, fa3_bf16_kv, flashinfer_allreduce_fusion)
