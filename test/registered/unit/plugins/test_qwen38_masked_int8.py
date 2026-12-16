from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.plugins.Qwen.performance import masked_int8
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestMaskedInt8(TestCase):
    def test_runner_captures_opt_in(self):
        runner = SimpleNamespace(use_fused_quant=False)
        fused = SimpleNamespace(use_fused_quant=True)
        flag = envs.SGLANG_QWEN38_ENABLE_MASKED_INT8_PACK
        with flag.override(False):
            masked_int8.init_runner(None, runner)
        self.assertFalse(hasattr(runner, "_quantize_masked_int8"))
        with patch(
            "sglang.srt.plugins.Qwen.performance.int8_kernel.per_token_quant_int8_masked_pack"
        ) as pack:
            with flag.override(True):
                masked_int8.init_runner(None, runner)
                masked_int8.init_runner(None, fused)
            runner._quantize_masked_int8("x", "m")
            pack.assert_called_once_with("x", "m")
            self.assertFalse(hasattr(fused, "_quantize_masked_int8"))
