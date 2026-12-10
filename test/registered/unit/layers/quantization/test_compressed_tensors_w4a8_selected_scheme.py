# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
import unittest
from itertools import product

import torch

from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a8_int8_moe import (
    CompressedTensorsW4A8Int8MoEMethod,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestW4A8SelectedScheme(CustomTestCase):
    def test_expert_scheme_without_linear_target(self):
        for target, quant_format in product(
            ("FusedMoE", "re:.*mlp.experts.*", "Linear"),
            ("int-quantized", "pack-quantized"),
        ):
            with self.subTest(target=target, quant_format=quant_format):
                config = CompressedTensorsConfig.from_config(
                    {
                        "quant_method": "compressed-tensors",
                        "format": quant_format,
                        "config_groups": {
                            "experts": {
                                "targets": [target],
                                "weights": {
                                    "num_bits": 4,
                                    "type": "int",
                                    "strategy": "channel",
                                    "symmetric": True,
                                },
                                "input_activations": {
                                    "num_bits": 8,
                                    "type": "int",
                                    "strategy": "token",
                                    "dynamic": True,
                                    "symmetric": True,
                                },
                            }
                        },
                    }
                )
                selected = config.target_scheme_map[target]
                layer = FusedMoE.__new__(FusedMoE)
                torch.nn.Module.__init__(layer)
                method = config.get_moe_scheme(
                    layer, layer_name="model.layers.0.mlp.experts"
                )
                self.assertIsInstance(method, CompressedTensorsW4A8Int8MoEMethod)
                self.assertIs(method.weight_quant, selected["weights"])
                self.assertIs(method.input_quant, selected["input_activations"])


if __name__ == "__main__":
    unittest.main()
