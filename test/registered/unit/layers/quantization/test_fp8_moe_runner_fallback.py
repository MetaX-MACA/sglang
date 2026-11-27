"""FP8 MoE runner selection and metadata after MXFP8 block conversion."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.layers.quantization.fp8 as fp8
from sglang.srt.layers.moe import MoeRunnerBackend, MoeRunnerConfig
from sglang.srt.runtime_context import get_context, get_flags
from sglang.test.test_utils import CustomTestCase


class TestFp8MoeRunnerFallback(CustomTestCase):
    def test_converted_mxfp8_passes_block_layout_to_deep_gemm(self):
        # Loading retains the checkpoint config for other layers, while this
        # layer has already been converted to [128,128] blocks. Passing [1,32]
        # here makes DeepGEMM quantize activations with the wrong scale width.
        config = fp8.Fp8Config(use_mxfp8=True, is_checkpoint_fp8_serialized=True)
        method = fp8.Fp8MoEMethod.__new__(fp8.Fp8MoEMethod)
        method.quant_config = config
        method.block_quant = True
        method.use_mxfp8 = False
        method.is_fp4_expert = False
        method.weight_block_size = [128, 128]
        method.moe_runner_config = MoeRunnerConfig()
        method.runner = SimpleNamespace(
            runner_backend=MoeRunnerBackend.DEEP_GEMM,
            run=lambda dispatch_output, quant_info: quant_info,
        )
        layer = torch.nn.Module()
        layer.w13_weight = torch.nn.Parameter(
            torch.empty(1, 256, 128, dtype=torch.float8_e4m3fn), requires_grad=False
        )
        layer.w2_weight = torch.nn.Parameter(
            torch.empty(1, 128, 128, dtype=torch.float8_e4m3fn), requires_grad=False
        )
        layer.w13_weight_scale_inv = torch.nn.Parameter(
            torch.ones(1, 2, 1), requires_grad=False
        )
        layer.w2_weight_scale_inv = torch.nn.Parameter(
            torch.ones(1, 1, 1), requires_grad=False
        )
        dispatch_output = SimpleNamespace(hidden_states=torch.empty(1, 128))
        with (
            get_context().override_server_args(model_path="dummy"),
            get_flags().moe.override(runner_backend=MoeRunnerBackend.DEEP_GEMM),
        ):
            quant_info = method.apply(layer, dispatch_output)

        self.assertEqual(config.weight_block_size, [1, 32])
        self.assertEqual(quant_info.block_shape, [128, 128])
        self.assertFalse(quant_info.use_mxfp8)
        self.assertEqual(
            quant_info.w13_scale.shape,
            (
                quant_info.w13_weight.shape[0],
                quant_info.w13_weight.shape[1] // quant_info.block_shape[0],
                quant_info.w13_weight.shape[2] // quant_info.block_shape[1],
            ),
        )

    def _runner_backend_for(self, global_backend):
        method = fp8.Fp8MoEMethod.__new__(fp8.Fp8MoEMethod)
        with patch.object(fp8, "get_moe_runner_backend", return_value=global_backend):
            method.create_moe_runner(layer=None, moe_runner_config=MoeRunnerConfig())
        return method.runner.runner_backend

    def test_flashinfer_cutlass_falls_back_to_triton(self):
        self.assertTrue(
            self._runner_backend_for(MoeRunnerBackend.FLASHINFER_CUTLASS).is_triton()
        )

    def test_flashinfer_cutedsl_falls_back_to_triton(self):
        self.assertTrue(
            self._runner_backend_for(MoeRunnerBackend.FLASHINFER_CUTEDSL).is_triton()
        )

    def test_triton_is_kept(self):
        self.assertTrue(self._runner_backend_for(MoeRunnerBackend.TRITON).is_triton())


if __name__ == "__main__":
    unittest.main()
