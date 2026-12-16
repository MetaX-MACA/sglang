"""MetaX features registered by the runtime patch package."""

from . import (
    bf16_mamba_ssm_dtype,
    fa3_kv,
    flashinfer_allreduce_fusion,
    gdn_flashinfer,
    hicache,
    multimem_all_gather,
    pd_retraction,
    qsa,
)

PATCH_MODULES = (
    multimem_all_gather,
    qsa,
    hicache,
    gdn_flashinfer,
    pd_retraction,
    fa3_kv,
    flashinfer_allreduce_fusion,
    bf16_mamba_ssm_dtype,
)