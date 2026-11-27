# SPDX-License-Identifier: Apache-2.0
"""MACA must preserve the eager scaled-residual rounding contract."""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.diffusion.modulate import scale_shift_triton as kernel
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.base_module import (
    _scaled_residual_add,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestScaledResidualMaca(CustomTestCase):
    def test_maca_is_rejected_before_cuda_admission(self):
        residual = torch.randn(1, 4, 64)
        x = torch.randn_like(residual, dtype=torch.bfloat16)
        scale = torch.randn(64)
        with (
            patch.object(kernel, "is_maca", return_value=True),
            patch.object(
                kernel,
                "is_cuda",
                side_effect=AssertionError("MACA must return before CUDA admission"),
            ),
            torch.inference_mode(),
        ):
            self.assertIsNone(
                kernel.try_fused_scaled_residual_add_exact(residual, x, scale)
            )

    def test_eager_fallback_values_and_nonmutation(self):
        generator = torch.Generator().manual_seed(42)
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                residual = torch.randn(1, 4, 64, generator=generator)
                x = torch.randn(residual.shape, dtype=dtype, generator=generator)
                scale = torch.randn(64, generator=generator)
                original = residual.clone()
                # Multiplication and addition must round separately in FP32.
                expected_product = (x.double() * scale.double()).float()
                expected = (residual.double() + expected_product.double()).float()
                with (
                    patch.object(kernel, "is_maca", return_value=True),
                    torch.inference_mode(),
                ):
                    actual = _scaled_residual_add(residual, x, scale)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(residual, original, rtol=0, atol=0)
                self.assertTrue(torch.isfinite(actual).all())
                self.assertEqual(actual.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
