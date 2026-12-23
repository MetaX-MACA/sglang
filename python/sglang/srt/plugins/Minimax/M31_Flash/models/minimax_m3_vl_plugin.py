from typing import Iterable, Tuple

import torch

import sglang.srt.models.minimax_m3 as _mm
import sglang.srt.models.minimax_m3_vl as _vl

from ..quantization import minimax_m3_expert_dtype
from .minimax_m3_plugin import _validate_expert_coverage


_FP4_NO_FUSE_REASON = "RTN routed experts are FP4 but shared experts must remain FP8."

class MiniMaxM3SparseForCausalLM(_mm.MiniMaxM3SparseForCausalLM):
    @classmethod
    def shared_experts_fusion_disable_reason(cls, hf_config, quant_config):
        if minimax_m3_expert_dtype(hf_config) == "fp4":
            return _FP4_NO_FUSE_REASON
        return super().shared_experts_fusion_disable_reason(hf_config, quant_config)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        super().load_weights(weights)
        if minimax_m3_expert_dtype(self.config) == "fp4":
            _validate_expert_coverage(self)


class MiniMaxM3SparseForConditionalGeneration(
    _vl.MiniMaxM3SparseForConditionalGeneration
):
    @classmethod
    def shared_experts_fusion_disable_reason(cls, hf_config, quant_config):
        text_config = getattr(hf_config, "text_config", hf_config)
        if minimax_m3_expert_dtype(text_config) == "fp4":
            return _FP4_NO_FUSE_REASON
        return super().shared_experts_fusion_disable_reason(hf_config, quant_config)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        super().load_weights(weights)
        if minimax_m3_expert_dtype(self.config.text_config) == "fp4":
            _validate_expert_coverage(self)


EntryClass = [MiniMaxM3SparseForCausalLM, MiniMaxM3SparseForConditionalGeneration]