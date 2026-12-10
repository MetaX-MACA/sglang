# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""Real Python adapter checks; vendor arithmetic is replaced at its boundary."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from sgl_kernel import elementwise

from sglang.srt.layers import layernorm
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.utils import is_maca
from sglang.test.test_utils import CustomTestCase


class TestFusedQuantContracts(CustomTestCase):
    def test_norm_rejects_options_missing_from_vendor_abi(self):
        for options in (
            {"var_hidden_size": 2},
            {"cast_x_before_out_mul": True},
            {"fp32_residual": True},
            {"override_orig_dtype": torch.float32},
            {"x_pad_to_multiple": 8},
            {"force_native": True},
        ):
            with self.subTest(options=options), self.assertRaises(NotImplementedError):
                layernorm.RMSNorm(4, fused_quant=True, **options)

    def test_norm_checks_runtime_policies_before_calling_vendor(self):
        x = torch.ones(2, 4)
        op = layernorm.RMSNorm(4, fused_quant=True)
        with patch.object(
            layernorm, "rms_norm_dynamic_per_token_quant_custom", create=True
        ) as vendor:
            with patch.object(
                layernorm, "is_batch_invariant_mode_enabled", return_value=True
            ):
                with self.assertRaises(NotImplementedError):
                    op.forward_cuda(x)
            linear = NS()
            with self.assertRaises(NotImplementedError):
                op.forward_cuda(x, quant_linear=linear)
            op.fuse_input_quant(linear)
            with self.assertRaises(NotImplementedError):
                op.forward_cuda(x)
            vendor.assert_not_called()

    def test_native_and_compile_cannot_drop_quantized_output_abi(self):
        for op in (
            layernorm.RMSNorm(4, fused_quant=True),
            SiluAndMul(fused_quant=True),
        ):
            with self.subTest(op=type(op).__name__):
                with self.assertRaises(NotImplementedError):
                    op.enter_torch_compile(2)
                with self.assertRaises(NotImplementedError):
                    op.forward_native(torch.ones(2, 4))

    def test_silu_rejects_shape_before_allocating_wrong_output(self):
        with self.assertRaises(ValueError):
            SiluAndMul(fused_quant=True).forward_cuda(torch.ones(2, 3, 8))

    def test_quant_dtype_is_not_silently_ignored(self):
        with self.assertRaises(ValueError):
            elementwise.rms_norm_dynamic_per_token_quant_custom(
                torch.ones(2, 4),
                torch.ones(4),
                1e-6,
                torch.float32,
            )


@unittest.skipUnless(torch.cuda.is_available() and is_maca(), "MACA GPU required")
class TestFusedQuantVendorDefaults(CustomTestCase):
    def test_norm_default_and_packed_outputs(self):
        torch.manual_seed(71)
        x = torch.randn(4, 1024, device="cuda", dtype=torch.bfloat16)
        for packed in (False, True):
            for use_residual in (False, True):
                with self.subTest(packed=packed, residual=use_residual):
                    residual = torch.randn_like(x) if use_residual else None
                    summed = x.float() + residual.float() if use_residual else x.float()
                    expected = summed * torch.rsqrt(
                        summed.square().mean(-1, keepdim=True) + 1e-6
                    )
                    op = layernorm.RMSNorm(
                        1024,
                        weight_dtype=torch.bfloat16,
                        fused_quant=True,
                        packed_quant=packed,
                    ).cuda()
                    result = op(x, residual)
                    if use_residual:
                        result, updated_residual = result
                        torch.testing.assert_close(
                            updated_residual.float(), summed, rtol=0.01, atol=0.02
                        )
                    if packed:
                        carrier, output, (q, s) = result
                        self.assertEqual(carrier.dtype, torch.bfloat16)
                    else:
                        q, s, output = result
                    torch.testing.assert_close(
                        output.float(), expected, rtol=0.01, atol=0.02
                    )
                    torch.testing.assert_close(
                        q.float() * s, expected, rtol=0.04, atol=0.04
                    )

    def test_silu_default_output(self):
        x = torch.randn(4, 2048, device="cuda", dtype=torch.bfloat16)
        q, s = SiluAndMul(fused_quant=True)(x)
        gate, up = x.float().chunk(2, -1)
        expected = torch.nn.functional.silu(gate) * up
        self.assertEqual(q.shape, expected.shape)
        torch.testing.assert_close(q.float() * s, expected, rtol=0.05, atol=0.05)


if __name__ == "__main__":
    unittest.main()
