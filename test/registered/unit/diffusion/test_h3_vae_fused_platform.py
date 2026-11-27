# SPDX-License-Identifier: Apache-2.0
"""H3 VAE fused-path admission; no weights, server or accelerator required."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae import (
    attention,
    vae_vit,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestH3VaeFusedPlatform(CustomTestCase):
    def test_decoder_platform_admission(self):
        # Admission only inspects tensor metadata, not device memory.
        hidden = SimpleNamespace(
            is_cuda=True, dim=lambda: 3, dtype=torch.float16, shape=(1, 4, 64)
        )
        block = SimpleNamespace(
            _forward_pre_hooks={},
            _forward_hooks={},
            use_scale=True,
            norm1=nn.RMSNorm(64),
            norm2=nn.RMSNorm(64),
            scale1=torch.ones(64),
            scale2=torch.ones(64),
        )
        for cuda, maca, enabled, expected in (
            (True, True, "1", False),
            (True, False, "1", True),
            (False, False, "1", False),
            (True, False, "0", False),
        ):
            with (
                self.subTest(cuda=cuda, maca=maca, enabled=enabled),
                torch.inference_mode(),
                patch.dict(os.environ, {"MINIMAX_H3_VAE_DECODER_FUSED_NORM": enabled}),
                patch.object(vae_vit.current_platform, "is_cuda", return_value=cuda),
                patch.object(vae_vit.current_platform, "is_maca", return_value=maca),
            ):
                self.assertEqual(
                    vae_vit._fused_blocks_available([block], hidden), expected
                )

    def test_qk_rope_platform_admission(self):
        from sglang.kernels.ops import diffusion

        norm = nn.RMSNorm(64, elementwise_affine=False)
        query = torch.randn(1, 4, 2, 64)
        key = torch.randn_like(query)
        cos = torch.ones(1, 4, 1, 48)
        sin = torch.zeros_like(cos)
        for cuda, maca, enabled, expected in (
            (True, True, "1", False),
            (True, False, "1", True),
            (False, False, "1", False),
            (True, False, "0", False),
        ):
            with (
                self.subTest(cuda=cuda, maca=maca, enabled=enabled),
                torch.inference_mode(),
                patch.dict(os.environ, {"MINIMAX_H3_VAE_DECODER_FUSED_NORM": enabled}),
                patch.object(attention.current_platform, "is_cuda", return_value=cuda),
                patch.object(attention.current_platform, "is_maca", return_value=maca),
                patch.object(
                    diffusion, "h3_vae_qk_rmsnorm_rope", return_value=(query, key)
                ) as kernel,
            ):
                result = attention._try_fused_qk_rmsnorm_rope(
                    norm, norm, query, key, (cos, sin)
                )
                if expected:
                    self.assertIs(result[0], query)
                    self.assertIs(result[1], key)
                    kernel.assert_called_once()
                else:
                    self.assertIsNone(result)
                    kernel.assert_not_called()


if __name__ == "__main__":
    unittest.main()
