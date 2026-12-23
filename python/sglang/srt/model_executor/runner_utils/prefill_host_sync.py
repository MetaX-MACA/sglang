"""Optional host fence for Kimi-K3.1 INT4 prefill on MACA."""

from typing import TYPE_CHECKING

import torch

from sglang.srt.configs.model_config import is_kimi_k31
from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_loader.checkpoint_quantization import resolve_checkpoint_quant_spec
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_maca

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig


def supports_prefill_host_sync(model_config: "ModelConfig") -> bool:
    """Limit the workaround to the validated Kimi-K3.1 INT4 checkpoint family."""
    if (
        not is_kimi_k31(model_config.hf_config)
        or model_config.quantization not in ("compressed-tensors", "compressed_tensors")
    ):
        return False
    # Use the loader's metadata lookup, including text sub-configs and the
    # compression_config field used by compressed-tensors checkpoints.
    quant_spec = resolve_checkpoint_quant_spec(model_config.hf_config)
    if quant_spec is None:
        return False
    # W4A8 checkpoints can mix INT4 experts with INT8 dense layers. FP4 weights
    # also have four bits, so the integer type must be checked explicitly.
    return any(
        weights is not None
        and weights.get("type") == "int"
        and weights.get("num_bits") == 4
        for group in quant_spec.config.get("config_groups", {}).values()
        for weights in (group.get("weights"),)
    )


def maybe_sync_prefill_forward(
    forward_mode: ForwardMode, *, supported_model: bool
) -> None:
    if (
        supported_model
        and envs.SGLANG_ENABLE_PREFILL_HOST_SYNC.get()
        and is_maca()
        and get_parallel().pp_size > 1
        and forward_mode.is_extend_without_speculative()
        and not torch.cuda.is_current_stream_capturing()
    ):
        # Finish eager prefill or all BCG segments before the CPU submits later
        # work and stream dependencies. A device-wide wait could also include
        # PP communication that needs later CPU submissions to make progress.
        torch.cuda.current_stream().synchronize()
