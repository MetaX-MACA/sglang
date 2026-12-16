from collections import deque, namedtuple
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.plugins.Qwen.feature import PATCH_MODULES
from sglang.srt.plugins.Qwen.feature import pd_retraction as pd
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _pool(offset):
    return SimpleNamespace(
        qsa_compress_ratio=2,
        qsa_compressed_capacity=8,
        qsa_num_request_slots=4,
        qsa_compressed_k_buffer_pool=[torch.arange(8) + offset],
        qsa_key_state_buffer_pool=[torch.arange(8) + offset + 10],
        qsa_rope_position_buffer=torch.arange(24).reshape(8, 3) + offset,
        get_cpu_copy=Mock(return_value="draft KV"),
        load_cpu_copy=Mock(),
    )


class TestPDDecodeRetraction(TestCase):
    def setUp(self):
        self.target = _pool(0)
        self.draft = _pool(100)
        self.req = SimpleNamespace(
            rid="resumed",
            kv=SimpleNamespace(req_pool_idx=2, kv_committed_len=3),
            finished=lambda: False,
            is_retracted=False,
            output_ids=[42],
            seqlen=4,
        )
        self.relay = SimpleNamespace(
            req_pool_size=4,
            flush_deferred_relay=Mock(),
            new_seq_lens_buf=torch.tensor([0, 0, 3, 0]),
            output_tokens_buf=torch.tensor([0, 0, 42, 0]),
            need_topk=True,
            need_hidden_states=True,
            topk_p_buf=torch.arange(4.0)[:, None],
            topk_index_buf=torch.arange(4)[:, None],
            hidden_states_buf=torch.arange(8).reshape(4, 2),
            draft_probs_buf=torch.tensor([[0.25, 0.75]]).repeat(4, 1),
        )
        self.pool = SimpleNamespace(
            req_to_token=torch.tensor([[0, 0, 0], [6, 7, 8], [10, 11, 2], [0, 0, 0]])
        )
        self.allocator = SimpleNamespace(get_kvcache=lambda: self.target)
        self.scheduler = Mock(
            disaggregation_mode=DisaggregationMode.DECODE,
            enable_overlap=True,
            future_map=self.relay,
            result_queue=deque(),
            req_to_token_pool=self.pool,
            token_to_kv_pool_allocator=self.allocator,
            forward_ct=3,
        )
        self.scheduler.spec_algorithm.is_eagle.return_value = True
        self.scheduler.model_config.hf_config.architectures = [
            "Qwen4ExpForConditionalGeneration"
        ]
        self.scheduler.draft_worker.primary_draft_kv_pool = self.draft
        self.scheduler.new_token_ratio_tracker.current = 0.5
        self.batch = SimpleNamespace(
            reqs=[self.req],
            req_pool_indices=torch.tensor([2]),
            spec_info=SimpleNamespace(
                future_indices=torch.tensor([2]),
                future_dsa_topk_indices_available=False,
            ),
            req_to_token_pool=self.pool,
            token_to_kv_pool_allocator=self.allocator,
            filter_batch=Mock(),
            is_empty=Mock(return_value=False),
            check_decode_mem=Mock(return_value=False),
        )

    def _init(self, backend="cpu_tensor"):
        with (
            patch("sglang.srt.runtime_context.get_parallel") as parallel,
            patch("sglang.srt.runtime_context.get_disagg") as disagg,
        ):
            parallel.return_value.pp_size = 1
            disagg.return_value.disaggregation_decode_retraction_backup = backend
            pd.init_retraction(None, self.scheduler)

    def test_registration_and_isolation(self):
        self.assertIn(pd, PATCH_MODULES)
        with patch.object(pd, "is_maca", return_value=False):
            self.assertEqual(pd.hooks(), ())
        with patch.object(pd, "is_maca", return_value=True):
            self.assertIn(pd.retract_decode, [hook for _, hook, _ in pd.hooks()])
        self._init("host_pool")
        self.scheduler.enable_overlap = False
        self._init()
        self.scheduler.enable_overlap = True
        self.scheduler.disaggregation_mode = DisaggregationMode.PREFILL
        self._init()
        self.scheduler.disaggregation_mode = DisaggregationMode.DECODE
        self.scheduler.model_config.hf_config.architectures = ["OtherModel"]
        self._init()
        native = Mock()
        self.assertIs(pd.retract_decode(native, self.batch, None), native.return_value)
        self.relay.flush_deferred_relay.assert_not_called()

    def test_pending_completion_frees_enough_space(self):
        self._init()
        events = []
        self.scheduler.schedule_stream.wait_stream.side_effect = (
            lambda stream: events.append("wait")
        )
        self.relay.flush_deferred_relay.side_effect = lambda: events.append("flush")
        self.scheduler.result_queue.extend([("first", 1), ("next", 2)])
        self.scheduler.process_batch_result.side_effect = (
            lambda batch, result: events.append(batch)
        )
        self.batch.filter_batch.side_effect = lambda: events.append("filter")
        self.batch.check_decode_mem.return_value = True
        native = Mock()
        with envs.SGLANG_TEST_RETRACT.override(False):
            self.assertEqual(pd.retract_decode(native, self.batch, None), ([], 0.5, []))
        self.assertEqual(events, ["wait", "flush", "first", "next", "filter"])
        self.assertFalse(self.scheduler.result_queue)
        self.assertIsNone(self.scheduler.last_batch)
        self.assertFalse(self.batch.batch_is_full)
        self.scheduler.new_token_ratio_tracker.decay_step.assert_called_once()
        native.assert_not_called()

    def test_pending_completion_empties_batch(self):
        self._init()
        self.scheduler.result_queue.append(("done", 1))
        self.batch.is_empty.return_value = True
        native = Mock()
        self.assertEqual(pd.retract_decode(native, self.batch, None), ([], 0.5, []))
        self.batch.check_decode_mem.assert_not_called()
        self.scheduler.new_token_ratio_tracker.decay_step.assert_not_called()
        native.assert_not_called()

    def test_forced_retraction_and_abort_skip_backup(self):
        self._init()
        self.scheduler.result_queue.append(("done", 1))
        self.batch.check_decode_mem.return_value = True
        release = Mock(return_value=False)

        def abort(batch, retirer):
            return pd.release_req(release, batch, 0, 0, retirer, offload_kv=False)

        with (
            envs.SGLANG_TEST_RETRACT.override(True),
            envs.SGLANG_TEST_RETRACT_INTERVAL.override(3),
        ):
            self.assertFalse(pd.retract_decode(abort, self.batch, None))
        release.assert_called_once()
        self.scheduler.decode_offload_manager.drain_before_retraction.assert_called_once()
        self.draft.get_cpu_copy.assert_not_called()
        self.assertFalse(hasattr(self.batch, "_qwen_retraction"))

    def test_stale_relay_fails_before_release(self):
        self._init()
        release = Mock()
        for buf in (
            self.batch.spec_info.future_indices,
            self.relay.new_seq_lens_buf,
            self.relay.output_tokens_buf,
        ):
            previous = buf.clone()
            buf.zero_()
            with self.assertRaises(RuntimeError):
                pd.retract_decode(
                    lambda b, r: pd.release_req(release, b, 0, 1, r), self.batch, None
                )
            buf.copy_(previous)
            self.assertFalse(hasattr(self.batch, "_qwen_retraction"))
        release.assert_not_called()

    def test_resume_remaps_both_pools_and_mixed_proposals(self):
        self._init()
        backup = namedtuple("Backup", "cpu_tensors mamba_cpu")

        def release(batch, idx, remaining, retirer, offload_kv):
            self.req.kv.retraction_backup = backup("target KV", "mamba")
            self.req.kv.req_pool_idx = None
            return True

        pd.retract_decode(
            lambda b, r: pd.release_req(release, b, 0, 1, r), self.batch, None
        )
        self.assertEqual(
            self.draft.get_cpu_copy.call_args.args[0].tolist(), [10, 11, 2]
        )
        # Reuse the old rows before resuming on a different request slot and pages.
        for pool in (self.target, self.draft):
            pool.qsa_compressed_k_buffer_pool[0].zero_()
            pool.qsa_key_state_buffer_pool[0].zero_()
            pool.qsa_rope_position_buffer.zero_()
        for tensor in (
            self.relay.topk_p_buf,
            self.relay.topk_index_buf,
            self.relay.hidden_states_buf,
            self.relay.draft_probs_buf,
        ):
            tensor.zero_()
        self.req.kv.req_pool_idx = 1

        def restore(req, pool, allocator):
            self.assertEqual(req.kv.retraction_backup, backup("target KV", "mamba"))
            req.kv.retraction_backup = None

        pd.load_kv_cache(restore, self.req, self.pool, self.allocator)
        self.assertIsNone(self.req.kv.retraction_backup)
        args, kwargs = self.draft.load_cpu_copy.call_args
        self.assertEqual(
            (args[0], args[1].tolist(), kwargs["req_pool_index"]),
            ("draft KV", [6, 7, 8], 1),
        )
        for pool, offset in ((self.target, 0), (self.draft, 100)):
            keys = pool.qsa_compressed_k_buffer_pool[0]
            self.assertEqual(keys[3:5].tolist(), [offset + 5, offset + 1])
            self.assertEqual(keys[1].item(), 0)
            self.assertEqual(
                pool.qsa_key_state_buffer_pool[0][2:4].tolist(),
                [offset + 14, offset + 15],
            )
            torch.testing.assert_close(
                pool.qsa_rope_position_buffer[2:4],
                torch.arange(12, 18).reshape(2, 3) + offset,
            )
        self.assertEqual(self.req.output_topk_p.tolist(), [2.0])
        self.assertEqual(self.req.output_topk_index.tolist(), [2])
        self.assertEqual(self.req.hidden_states_tensor.tolist(), [4, 5])
        result = SimpleNamespace(draft_probs=torch.eye(2))
        mixed = SimpleNamespace(reqs=[self.req, SimpleNamespace()])
        pd.restore_proposals(result, mixed, None, self.relay)
        self.assertEqual(result.draft_probs.tolist(), [[0.25, 0.75], [0.0, 1.0]])
        self.assertEqual(self.relay.draft_probs_buf[0].tolist(), [0.0, 0.0])
        self.assertEqual(self.relay.draft_probs_buf[1].tolist(), [0.25, 0.75])
        self.assertFalse(hasattr(self.req, "_qwen_draft_probs"))

    def test_qsa_rejects_padding_and_misaligned_groups(self):
        for indices, slot in (([0, 1], 2), ([3, 4], 2), ([16, 17], 2), ([2, 3], 0)):
            with self.assertRaises(RuntimeError):
                pd._save_qsa(self.target, torch.tensor(indices), slot)
