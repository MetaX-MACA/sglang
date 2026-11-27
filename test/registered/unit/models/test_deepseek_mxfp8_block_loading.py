"""MLA post-load must honor converted blocks and ordinary FP32 scales.

The checkpoint config remains MXFP8 [1,32] after a layer converts its weights
to [128,128]. Re-reading it misinterprets the smaller FP32 scale grid; reading
format_ue8m0 directly also fails on the replacement scale parameter.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.models.deepseek_common.deepseek_weight_loader import (
    DeepseekV2WeightLoaderMixin,
)
from sglang.test.test_utils import CustomTestCase


class _PostLoadModel(DeepseekV2WeightLoaderMixin):
    def __init__(self, attention):
        self.config = SimpleNamespace(
            num_hidden_layers=1, architectures=["HYV4ForCausalLM"]
        )
        self.quant_config = Fp8Config(use_mxfp8=True, is_checkpoint_fp8_serialized=True)
        self.enable_dequant_bf16 = False
        decoder = SimpleNamespace(self_attn=attention)
        self.model = SimpleNamespace(
            start_layer=0, end_layer=1, layers=[decoder], decoder=decoder
        )


class TestMxfp8BlockMlaPostLoad(CustomTestCase):
    @patch(
        "sglang.srt.models.deepseek_common.deepseek_weight_loader._is_maca",
        True,
    )
    def test_maca_dequantizes_mxfp8_projection_for_bf16_bmm(self):
        weight = torch.ones(256, 128).to(torch.float8_e4m3fn)
        exponents = torch.tensor([126, 127, 128, 129], dtype=torch.uint8)
        scales = torch.nn.Parameter(exponents.repeat(256, 1), requires_grad=False)
        scales.data[128:] += 1
        scales.format_ue8m0 = True
        attention = SimpleNamespace(
            kv_b_proj=SimpleNamespace(weight=weight, weight_scale_inv=scales),
            qk_nope_head_dim=128,
            v_head_dim=128,
            w_kc=None,
            w_vc=None,
            w_kc_scale=None,
            w_vc_scale=None,
            w_scale=None,
        )

        _PostLoadModel(attention).post_load_weights()

        expected_keys = (
            torch.tensor([0.5, 1.0, 2.0, 4.0], dtype=torch.bfloat16)
            .repeat_interleave(32)
            .expand(1, 128, 128)
        )
        torch.testing.assert_close(attention.w_kc, expected_keys)
        torch.testing.assert_close(
            attention.w_vc, (expected_keys * 2).transpose(1, 2)
        )

    def test_converted_projection_uses_fp32_block_scales(self):
        for is_nextn in (False, True):
            with self.subTest(is_nextn=is_nextn):
                weight = torch.ones(512, 128).to(torch.float8_e4m3fn)
                scales = torch.nn.Parameter(
                    torch.tensor([0.5, 1.0, 2.0, 4.0]).reshape(4, 1),
                    requires_grad=False,
                )
                projection = SimpleNamespace(
                    weight=weight,
                    weight_scale_inv=scales,
                    quant_method=SimpleNamespace(weight_block_size=[128, 128]),
                )
                attention = SimpleNamespace(
                    kv_b_proj=projection,
                    qk_nope_head_dim=128,
                    v_head_dim=128,
                    w_kc=None,
                    w_vc=None,
                    w_kc_scale=None,
                    w_vc_scale=None,
                    w_scale=None,
                )
                model = _PostLoadModel(attention)

                model.post_load_weights(is_nextn=is_nextn)

                reference = weight.float() * scales.repeat_interleave(128, dim=0)
                reference = reference.reshape(2, 256, 128)
                expected_k = reference[:, :128]
                expected_v = reference[:, 128:].transpose(1, 2)
                actual_k = attention.w_kc.float()
                actual_v = attention.w_vc.float()
                if attention.w_kc.dtype == torch.float8_e4m3fn:
                    actual_k = actual_k * attention.w_scale
                    actual_v = actual_v * attention.w_scale

                self.assertEqual(model.quant_config.weight_block_size, [1, 32])
                torch.testing.assert_close(actual_k, expected_k, rtol=0.02, atol=0.01)
                torch.testing.assert_close(actual_v, expected_v, rtol=0.02, atol=0.01)


if __name__ == "__main__":
    unittest.main()
