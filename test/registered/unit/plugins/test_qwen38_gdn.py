from functools import partial
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch
from sglang.srt.plugins.Qwen.feature import gdn_flashinfer as gdn
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestCheckpoints(TestCase):
    def test_selected_slots_and_state_carry(self):
        def prefill(*, v, initial_state, **kwargs):
            out = v.cumsum(0) + initial_state
            return out, out[-1:]

        wrapper = partial(gdn._prefill, prefill)
        kernel = SimpleNamespace(_prefill_fn=wrapper)
        v = torch.ones(9, 1)
        slots = torch.full((4, 1), -1.0)

        def extend(kernel, **kwargs):
            return kernel._prefill_fn(
                q=v,
                k=v,
                v=v,
                g=v,
                beta=v,
                scale=None,
                initial_state=torch.tensor([[1.0], [4.0]]),
                output_final_state=True,
                cu_seqlens=torch.tensor([0, 5, 9]),
                use_qk_l2norm_in_kernel=False,
                output=None,
                output_state=torch.empty(2, 1),
                state_checkpoints=slots,
                checkpoint_cu_starts=torch.tensor([0, 2, 4]),
                checkpoint_every_n_tokens=2,
            )

        with patch.object(gdn, "is_maca", return_value=True):
            out, final = gdn.extend(
                extend,
                kernel,
                num_state_checkpoints=4,
                state_checkpoint_indices=torch.tensor([0, 3]),
            )
        self.assertIs(kernel._prefill_fn, wrapper)
        self.assertEqual(out.flatten().tolist(), [2, 3, 4, 5, 6, 5, 6, 7, 8])
        self.assertEqual(slots.flatten().tolist(), [3, -1, -1, 8])
        self.assertEqual(final.flatten().tolist(), [6, 8])

    def test_model_guard(self):
        view = SimpleNamespace(linear_attn_backend="flashinfer")
        config = SimpleNamespace(architectures=["Qwen4ExpForConditionalGeneration"])
        with patch.object(gdn, "is_maca", return_value=True):
            self.assertTrue(gdn.supports_extra_buffer(False, view, config))
            config.architectures = ["OtherModel"]
            self.assertFalse(gdn.supports_extra_buffer(False, view, config))
            self.assertTrue(gdn.supports_extra_buffer(True, view, config))

    def test_native_prewarm_and_cp_guard(self):
        source = torch.ones(2, 3)

        def prefill(*, v):
            return v

        self.assertIs(
            gdn._prefill(
                prefill,
                v=source,
                use_cp=False,
                state_checkpoints=None,
                checkpoint_cu_starts=None,
                checkpoint_every_n_tokens=0,
            ),
            source,
        )
        with self.assertRaises(ValueError):
            gdn._prefill(prefill, v=source, use_cp=True)

    def test_other_devices_keep_native_kernels(self):
        with patch.object(gdn, "is_maca", return_value=False):
            self.assertEqual(gdn.hooks(), ())
