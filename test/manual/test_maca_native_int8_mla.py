# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""CPU values through the real post-load and MLA projection methods."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from sglang.srt.models.deepseek_common import deepseek_weight_loader as loader
from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mla
from sglang.test.test_utils import CustomTestCase


class TestNativeInt8MLA(CustomTestCase):
    def test_native_projection_keeps_dequantized_weights(self):
        weight = torch.arange(-24, 24, dtype=torch.int8).reshape(12, 4)
        scales = torch.full((12, 1), 0.125)
        for maca, dequant in (
            (False, False),
            (False, True),
            (True, False),
            (True, True),
        ):
            with self.subTest(maca=maca, dequant=dequant):
                attn = NS(
                    kv_b_proj=NS(weight=weight, weight_scale=scales, quant_method=None),
                    qk_nope_head_dim=2,
                    v_head_dim=4,
                    num_local_heads=2,
                    w_kc=None,
                    w_vc=None,
                    w_kc_scale=None,
                    w_vc_scale=None,
                    w_scale=None,
                    use_deep_gemm_bmm=False,
                )
                model = NS(
                    quant_config=None,
                    enable_dequant_bf16=dequant,
                    model=NS(start_layer=0, end_layer=1, layers=[NS(self_attn=attn)]),
                )
                with patch.object(loader, "is_maca", return_value=maca, create=True):
                    loader.DeepseekV2WeightLoaderMixin.post_load_weights(model)
                expected_dtype = torch.int8 if maca and not dequant else torch.bfloat16
                self.assertEqual(attn.w_vc.dtype, expected_dtype)
                if not maca:
                    x = torch.arange(24, dtype=torch.bfloat16).reshape(3, 2, 4) * 0.125
                    with patch.object(forward_mla, "_is_maca", False):
                        actual = forward_mla.DeepseekMLAForwardMixin.project_mla_values(
                            attn, x, None
                        )
                    values = (
                        (weight.to(torch.bfloat16) * scales.to(torch.bfloat16))
                        .reshape(2, 6, 4)[:, 2:, :]
                        .transpose(1, 2)
                    )
                    expected = (
                        torch.bmm(x.transpose(0, 1), values)
                        .transpose(0, 1)
                        .flatten(1, 2)
                    )
                    torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
