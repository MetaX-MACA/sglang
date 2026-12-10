# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""Real group-FP8 output ownership and scale-layout regressions on MACA."""

import unittest

import torch

from sglang.kernels.ops.quantization.fp8_kernel import (
    create_per_token_group_quant_fp8_output_scale,
    fp8_dtype,
    sglang_per_token_group_quant_fp8,
)
from sglang.srt.utils import is_maca
from sglang.test.test_utils import CustomTestCase


@unittest.skipUnless(torch.cuda.is_available() and is_maca(), "MACA required")
class TestMacaFP8QuantOptions(CustomTestCase):
    def test_preallocated_int8_output_keeps_its_quantization_range(self):
        x = (
            torch.linspace(-1, 1, 7 * 512, device="cuda")
            .reshape(7, 512)
            .to(torch.bfloat16)
        )
        q = torch.empty_like(x, dtype=torch.int8)
        s = torch.empty(7, 4, device="cuda", dtype=torch.float32)
        actual_q, actual_s = sglang_per_token_group_quant_fp8(
            x, 128, output_q=q, output_s=s
        )
        self.assertIs(actual_q, q)
        self.assertIs(actual_s, s)
        groups = x.float().reshape(7, 4, 128)
        torch.testing.assert_close(s, groups.abs().amax(-1) / 127)
        torch.testing.assert_close(
            q.float().reshape_as(groups) * s.unsqueeze(-1), groups, rtol=0.02, atol=0.01
        )

    def test_allocated_column_major_scales(self):
        x = torch.randn(7, 512, device="cuda", dtype=torch.bfloat16)
        for aligned, column_stride in ((False, 7), (True, 8)):
            _, s = sglang_per_token_group_quant_fp8(
                x, 128, column_major_scales=True, scale_tma_aligned=aligned
            )
            self.assertEqual(s.stride(), (1, column_stride))
            expected = (
                x.float().view(7, 4, 128).abs().amax(-1) / torch.finfo(fp8_dtype).max
            )
            torch.testing.assert_close(s, expected)

    def test_nondefault_eps_is_not_ignored(self):
        with self.assertRaisesRegex(AssertionError, "absmax floor"):
            sglang_per_token_group_quant_fp8(
                torch.ones(7, 512, device="cuda", dtype=torch.bfloat16), 128, eps=0.125
            )

    def test_outputs_and_scale_layout(self):
        for shape in ((7, 512), (2, 7, 512)):
            for column_major, aligned in ((False, False), (True, False), (True, True)):
                # The generic column-major helper only admits a batched TMA layout.
                if len(shape) == 3 and column_major and not aligned:
                    continue
                with self.subTest(
                    shape=shape, column_major=column_major, aligned=aligned
                ):
                    x = (
                        torch.linspace(
                            -1, 1, torch.tensor(shape).prod().item(), device="cuda"
                        )
                        .reshape(shape)
                        .to(torch.bfloat16)
                    )
                    q = torch.empty_like(x, dtype=fp8_dtype)
                    s = create_per_token_group_quant_fp8_output_scale(
                        shape, x.device, 128, column_major, aligned, False
                    )
                    actual_q, actual_s = sglang_per_token_group_quant_fp8(
                        x,
                        128,
                        column_major_scales=column_major,
                        scale_tma_aligned=aligned,
                        output_q=q,
                        output_s=s,
                    )
                    self.assertIs(actual_q, q)
                    self.assertIs(actual_s, s)
                    torch.cuda.synchronize()
                    groups = x.float().reshape(*shape[:-1], -1, 128)
                    scales = (
                        groups.abs().amax(-1).clamp_min(1e-10)
                        / torch.finfo(fp8_dtype).max
                    )
                    torch.testing.assert_close(s, scales)
                    reconstructed = q.float().reshape_as(groups) * s.unsqueeze(-1)
                    torch.testing.assert_close(
                        reconstructed, groups, rtol=0.065, atol=0.005
                    )


if __name__ == "__main__":
    unittest.main()
