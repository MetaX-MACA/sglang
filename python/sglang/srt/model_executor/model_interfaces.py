# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Explicit model capabilities used by context-parallel runners.

Backport of the model-side half of sgl-project/sglang PR #40333 (issue #39700):
a model that needs its global language-model inputs prepared *before* the CP
runner shards them (multimodal image embeddings, token-id remaps, ...) opts in
by inheriting :class:`LanguageModelInputPreparation`.

Text-only models keep the identity behaviour, so the CP path is unchanged for
them.  ``DeepseekV4ForCausalLM`` is the first user in this fork: it must turn the
scheduler's ``MM_PAD_SHIFT_VALUE + hash`` image sentinels into real image
embeddings and ``image_token_id`` ids before ``cp_shard_model_inputs`` runs,
otherwise the image span reaches the LM as zero rows (CCPM-10974).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

if TYPE_CHECKING:
    import torch

    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class LanguageModelInputPreparation:
    """Opt in to preparing global model inputs before CP sharding.

    The default is the identity preparation used by text-only models.
    """

    def prepare_language_model_inputs(
        self,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return input_ids, input_embeds


def prepare_language_model_inputs(
    model,
    input_ids: torch.Tensor,
    forward_batch: ForwardBatch,
    input_embeds: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Dispatch only to models that explicitly declare input preparation."""
    if isinstance(model, LanguageModelInputPreparation):
        return model.prepare_language_model_inputs(
            input_ids, forward_batch, input_embeds
        )
    return input_ids, input_embeds
