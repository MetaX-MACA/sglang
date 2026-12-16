from unittest import TestCase

from sglang.srt.environ import envs
from sglang.srt.plugins.Qwen.feature.multimem_all_gather import disable_multimem
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestMultimem(TestCase):
    def test_constructor_options(self):
        with envs.SGLANG_DISABLE_MULTIMEM_ALL_GATHER.override(False):
            self.assertIsNone(disable_multimem(128))
        with envs.SGLANG_DISABLE_MULTIMEM_ALL_GATHER.override(True):
            self.assertIsNone(disable_multimem(128, enabled=False))
            self.assertEqual(
                disable_multimem(128, enabled=True, skip_entry_sync=True),
                ((128,), {"enabled": False, "skip_entry_sync": True}),
            )
            self.assertEqual(
                disable_multimem(max_tokens=8), ((), dict(max_tokens=8, enabled=False))
            )
