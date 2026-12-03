# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""CP runners must prepare global model inputs before sharding (CCPM-10974).

With ``--enable-prefill-cp`` the eager runner shards ids/positions/embeddings at
the model boundary.  A multimodal model has to turn the scheduler's
``MM_PAD_SHIFT_VALUE + hash`` image sentinels into real image embeddings before
that split; otherwise ``VocabParallelEmbedding`` masks the out-of-vocab ids to
zero rows and the LM never sees the image (HTTP 200 and ``image_tokens`` stay
normal).  These tests pin the dispatch contract used by
``EagerRunner._execute_extend_cp``.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

import unittest

import torch

from sglang.srt.model_executor.model_interfaces import (
    LanguageModelInputPreparation,
    prepare_language_model_inputs,
)

MM_PAD_SHIFT_VALUE = 1_000_000
IMAGE_TOKEN_ID = 129264


class _TextOnlyModel(torch.nn.Module):
    """No opt-in: the identity preparation used by text-only models."""


class _MultimodalModel(torch.nn.Module, LanguageModelInputPreparation):
    def __init__(self):
        super().__init__()
        self.embeds = torch.arange(12, dtype=torch.float32).view(4, 3)

    def prepare_language_model_inputs(
        self, input_ids, forward_batch, input_embeds=None
    ):
        remapped = input_ids.masked_fill(
            input_ids >= MM_PAD_SHIFT_VALUE, IMAGE_TOKEN_ID
        )
        return remapped, self.embeds


class TestPrepareLanguageModelInputs(unittest.TestCase):
    def test_text_only_model_keeps_identity(self):
        input_ids = torch.tensor([1, 2, 3])
        out_ids, out_embeds = prepare_language_model_inputs(
            _TextOnlyModel(), input_ids, object(), None
        )
        self.assertIs(out_ids, input_ids)
        self.assertIsNone(out_embeds)

    def test_multimodal_model_prepares_before_cp_sharding(self):
        input_ids = torch.tensor([1, MM_PAD_SHIFT_VALUE + 7, 2])
        model = _MultimodalModel()
        out_ids, out_embeds = prepare_language_model_inputs(
            model, input_ids, object(), None
        )
        # image sentinels become vocabulary ids the LM can route on
        self.assertEqual(out_ids.tolist(), [1, IMAGE_TOKEN_ID, 2])
        # the full-sequence embeddings replace the embed_tokens() fallback
        self.assertIs(out_embeds, model.embeds)
        # the caller's tensor is untouched: scheduler hash keys stay intact
        self.assertEqual(input_ids.tolist(), [1, MM_PAD_SHIFT_VALUE + 7, 2])


if __name__ == "__main__":
    unittest.main()
