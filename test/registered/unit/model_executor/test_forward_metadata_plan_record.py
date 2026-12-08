"""Unit tests for the ForwardBatch attention plan marker / plan record.

Covers the contract behind ``skip_attn_backend_init`` deprecation:
  * fresh batches need planning; marked batches don't
  * the plan record (planned bs / num tokens) snapshots mark-time shapes
  * reshape after marking triggers a re-plan only for sites that opted
    into ``replan_equivalent``; re-marking re-records the new shapes
  * the deprecated kwarg shim maps explicit values onto the marker
    (mapped, not ignored) and warns once per process

Plan-record and eager runner bookkeeping — CPU only.
"""

import unittest
import warnings

import torch

import sglang.srt.model_executor.forward_batch_info as fbi
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


def _make_batch(bs: int = 2, num_tokens: int = 2) -> ForwardBatch:
    return ForwardBatch(
        forward_mode=ForwardMode.DECODE,
        batch_size=bs,
        input_ids=torch.zeros(num_tokens, dtype=torch.long),
        req_pool_indices=torch.zeros(bs, dtype=torch.long),
        seq_lens=torch.ones(bs, dtype=torch.long),
        out_cache_loc=torch.zeros(bs, dtype=torch.long),
        seq_lens_sum=bs,
    )


class TestForwardMetadataPlanRecord(CustomTestCase):
    def test_fresh_batch_needs_planning(self):
        fb = _make_batch()
        self.assertTrue(fb.needs_forward_metadata_init())
        self.assertFalse(fb.forward_metadata_ready)

    def test_mark_records_shapes_and_skips_planning(self):
        fb = _make_batch(bs=3, num_tokens=7)
        fb.mark_forward_metadata_ready()
        self.assertFalse(fb.needs_forward_metadata_init())
        self.assertEqual(fb.forward_metadata_planned_bs, 3)
        self.assertEqual(fb.forward_metadata_planned_num_tokens, 7)

    def test_reshape_without_opt_in_keeps_skipping(self):
        # Wrapper regimes must never auto-re-plan (would clobber per-step metadata).
        fb = _make_batch(bs=2)
        fb.mark_forward_metadata_ready()
        fb.batch_size = 4  # DP padding reshapes the batch
        self.assertFalse(fb.needs_forward_metadata_init())

    def test_reshape_with_opt_in_replans(self):
        fb = _make_batch(bs=2, num_tokens=2)
        fb.mark_forward_metadata_ready(replan_equivalent=True)
        self.assertFalse(fb.needs_forward_metadata_init())

        fb.batch_size = 4  # bs drift (prepare_mlp_sync_batch decode pad)
        self.assertTrue(fb.needs_forward_metadata_init())

        fb.batch_size = 2
        fb.input_ids = torch.zeros(6, dtype=torch.long)  # token drift
        self.assertTrue(fb.needs_forward_metadata_init())

    def test_remark_re_records_padded_shapes(self):
        # Per-step loops re-mark each plan; the re-mark must snapshot padded shapes.
        fb = _make_batch(bs=2)
        fb.mark_forward_metadata_ready(replan_equivalent=True)
        fb.batch_size = 4
        self.assertTrue(fb.needs_forward_metadata_init())
        fb.mark_forward_metadata_ready(replan_equivalent=True)
        self.assertFalse(fb.needs_forward_metadata_init())
        self.assertEqual(fb.forward_metadata_planned_bs, 4)


class TestDeprecatedSkipKwargShim(CustomTestCase):
    def setUp(self):
        self._saved_warned = fbi._skip_attn_backend_init_warned
        fbi._skip_attn_backend_init_warned = False

    def tearDown(self):
        fbi._skip_attn_backend_init_warned = self._saved_warned

    def test_none_is_a_silent_no_op(self):
        fb = _make_batch()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fb.apply_deprecated_skip_attn_backend_init(None)
        self.assertTrue(fb.needs_forward_metadata_init())

    def test_true_maps_onto_marker_and_warns(self):
        # Mapped, not ignored: a no-op would silently re-plan multi-step metadata.
        fb = _make_batch()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fb.apply_deprecated_skip_attn_backend_init(True)
        self.assertFalse(fb.needs_forward_metadata_init())
        self.assertEqual(len(caught), 1)
        self.assertTrue(issubclass(caught[0].category, DeprecationWarning))

    def test_false_warns_but_does_not_mark(self):
        fb = _make_batch()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fb.apply_deprecated_skip_attn_backend_init(False)
        self.assertTrue(fb.needs_forward_metadata_init())
        self.assertEqual(len(caught), 1)

    def test_warns_once_per_process(self):
        # Hot-loop guard: per-forward callers must not pay warnings.warn repeatedly.
        fb = _make_batch()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fb.apply_deprecated_skip_attn_backend_init(True)
            fb.apply_deprecated_skip_attn_backend_init(True)
            _make_batch().apply_deprecated_skip_attn_backend_init(False)
        self.assertEqual(len(caught), 1)


class TestEagerStepMetadata(CustomTestCase):
    """DP padding must rebuild the active draft step, leaving sibling plans intact."""

    def test_padded_step_replan_and_idle_clear_are_scoped(self):
        from types import SimpleNamespace

        from sglang.srt.environ import envs
        from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
        from sglang.srt.layers.attention.dsa_backend import (
            DeepseekSparseAttnMultiStepBackend,
        )
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
            get_attn_backend,
        )
        from sglang.srt.model_executor.runner.eager_runner import EagerRunner
        from sglang.srt.runtime_context import get_context

        class Backend:
            def __init__(self):
                self.forward_metadata = 2

            def init_forward_metadata(self, batch):
                self.forward_metadata = batch.batch_size

            def resolve_prefill_shared_read_ends(self, batch):
                return SharedReadEnds.UNKNOWN

        wrapper, sibling, step = Backend(), Backend(), Backend()

        def model_forward(ids, positions, batch, **kwargs):
            metadata = get_attn_backend().forward_metadata
            if batch.batch_size:
                # A stale two-row plan cannot serve a four-row padded batch.
                self.assertEqual(metadata, batch.batch_size)
            else:
                self.assertIsNone(metadata)
            return metadata

        mr = SimpleNamespace(
            attn_backend=wrapper,
            model=SimpleNamespace(forward=model_forward),
            device_timer=None,
            device="cpu",
            prefill_attention_backend_str="torch_native",
            kv_cache_dtype=torch.bfloat16,
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(architectures=["Glm5NextForConditionalGeneration"])
            ),
            _pp_kwargs=lambda proxy: {},
            _extend_forward_kwargs=lambda batch, proxy: {},
        )
        runner = EagerRunner.__new__(EagerRunner)
        runner.model_runner = mr
        with (
            get_context().override_server_args(),
            envs.SGLANG_EAGER_INPUT_NO_COPY.override(True),
            forward_context(ForwardContext(attn_backend=step)),
        ):
            for mode in (ForwardMode.DECODE, ForwardMode.EXTEND, ForwardMode.IDLE):
                with self.subTest(mode=mode):
                    fb = _make_batch()
                    fb.forward_mode = mode
                    fb.mark_forward_metadata_ready(
                        replan_equivalent=DeepseekSparseAttnMultiStepBackend.eager_replan_per_step
                    )
                    fb.batch_size = 4
                    fb.input_ids = torch.zeros(4, dtype=torch.long)
                    step.forward_metadata = 2
                    execute = {
                        ForwardMode.DECODE: runner._execute_decode,
                        ForwardMode.EXTEND: runner._execute_extend,
                        ForwardMode.IDLE: runner._execute_idle,
                    }[mode]
                    self.assertEqual(execute(fb), 4)
                    self.assertEqual(wrapper.forward_metadata, 2)
                    self.assertEqual(sibling.forward_metadata, 2)
            fb = _make_batch(bs=0, num_tokens=0)
            fb.forward_mode = ForwardMode.IDLE
            self.assertIsNone(runner._execute_idle(fb))
            self.assertEqual(wrapper.forward_metadata, 2)
            self.assertEqual(sibling.forward_metadata, 2)


if __name__ == "__main__":
    unittest.main()
