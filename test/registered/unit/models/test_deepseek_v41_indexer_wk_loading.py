# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""Regression coverage for quantized V4.1 indexer key projections."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Indexer
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _ChannelInt8Method:
    def create_weights(self, layer, input_size, widths, *args, weight_loader, **kwargs):
        layer.weight = torch.nn.Parameter(
            torch.empty((sum(widths), input_size), dtype=torch.int8), requires_grad=False
        )
        layer.weight_scale = torch.nn.Parameter(
            torch.empty((sum(widths), 1)), requires_grad=False
        )
        layer.weight.weight_loader = weight_loader
        layer.weight_scale.weight_loader = weight_loader

    def apply(self, layer, x, bias=None):
        return x @ (layer.weight.float() * layer.weight_scale).T


class _QuantConfig:
    def get_name(self):
        return "compressed_tensors"

    def get_quant_method(self, layer, prefix):
        if prefix.endswith(".wk"):
            return _ChannelInt8Method()
        return UnquantizedLinearMethod()


def _indexer(quant_config):
    config = SimpleNamespace(
        index_n_heads=2,
        index_head_dim=4,
        qk_rope_head_dim=2,
        index_topk=2,
        kv_source_layer_ids=[2],
        candidate_source_layer_id=-1,
        candidate_topk_blocks=1,
        candidate_block_size=1,
        q_lora_rank=4,
        hidden_size=4,
        rms_norm_eps=1e-6,
    )
    return DeepseekV41Indexer(
        config, 2, 4, quant_config, "model.layers.2.self_attn.indexer"
    )


class TestIndexerWkLoading(CustomTestCase):
    def test_checkpoint_config_registers_int8_wk_and_channel_scale(self):
        quant_args = {"num_bits": 8, "type": "int", "symmetric": True}
        config = CompressedTensorsConfig.from_config(
            {
                "format": "int-quantized",
                "config_groups": {
                    "group_0": {
                        "targets": ["Linear"],
                        "weights": {**quant_args, "strategy": "channel", "dynamic": False},
                        "input_activations": {
                            **quant_args,
                            "strategy": "token",
                            "dynamic": True,
                        },
                    }
                },
            }
        )
        with patch.object(CompressedTensorsConfig, "_check_scheme_supported"):
            indexer = _indexer(config)
        params = dict(indexer.wk.named_parameters())
        self.assertEqual(params["weight"].dtype, torch.int8)
        self.assertEqual(params["weight_scale"].shape, (4, 1))
        scale = torch.tensor([[0.5], [0.25], [2.0], [0.125]])
        params["weight_scale"].weight_loader(params["weight_scale"], scale)
        torch.testing.assert_close(params["weight_scale"], scale)

    def test_quantized_weight_and_scale_drive_small_and_large_batches(self):
        indexer = _indexer(_QuantConfig())
        weight = torch.tensor(
            [[1, -2, 3, 4], [2, 1, -1, 0], [1, 1, 1, 1], [0, 2, 0, -2]],
            dtype=torch.int8,
        )
        scale = torch.tensor([[0.5], [0.25], [2.0], [0.125]])
        for param, value in (
            (indexer.wk.weight_scale, scale),
            (indexer.wk.weight, weight),
        ):
            param.weight_loader(param, value)
        indexer.wk_small_max_m = 2
        for batch in (1, 3):
            x = torch.arange(batch * 4, dtype=torch.float32).reshape(batch, 4)
            with patch(
                "sglang.srt.layers.attention.dsv4.dsv41_sparse.tiny_gemm_bf16",
                side_effect=AssertionError("quantized wk used BF16 kernel"),
            ):
                torch.testing.assert_close(
                    indexer.forward_wk(x), x @ (weight.float() * scale).T
                )

    def test_native_fp8_keeps_wk_bf16(self):
        fp8 = SimpleNamespace(
            get_name=lambda: "fp8",
            get_quant_method=lambda layer, prefix: UnquantizedLinearMethod(),
        )
        indexer = _indexer(fp8)
        self.assertEqual(indexer.wk.weight.dtype, torch.bfloat16)
        self.assertIsInstance(indexer.wk.quant_method, UnquantizedLinearMethod)
        self.assertNotIn("weight_scale", dict(indexer.wk.named_parameters()))
        indexer.wk.weight.data.copy_(torch.eye(4, dtype=torch.bfloat16))
        indexer.wk_small_max_m = 1
        x = torch.ones((1, 4), dtype=torch.bfloat16)
        with patch(
            "sglang.srt.layers.attention.dsv4.dsv41_sparse.tiny_gemm_bf16",
            return_value=x,
        ) as tiny_gemm:
            torch.testing.assert_close(indexer.forward_wk(x), x)
            tiny_gemm.assert_called_once()
        large_x = x.expand(2, -1).contiguous()
        torch.testing.assert_close(indexer.forward_wk(large_x), large_x)


if __name__ == "__main__":
    unittest.main()
