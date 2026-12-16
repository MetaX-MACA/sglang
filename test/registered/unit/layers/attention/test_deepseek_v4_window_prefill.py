import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.attention import deepseek_v4_backend as backend
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestWindowPrefill(unittest.TestCase):
    def _check_dispatch(
        self, mode, rows, expected_sizes, *, compressed=False, save=True, mixed=False
    ):
        pool = Mock(spec=backend.DeepSeekV4TokenToKVPool)
        pool.request_window = Mock()
        pool.dtype = torch.float8_e4m3fn
        cache = torch.zeros(8, 128, dtype=torch.uint8)
        pool.get_swa_key_buffer_radix.return_value = cache
        pool.get_swa_key_page_size.return_value = 16
        pool.get_swa_key_bytes_per_token.return_value = 8
        extra = torch.zeros_like(cache)
        pool.get_extra_key_buffer.return_value = extra
        pool.get_extra_key_page_size.return_value = 16
        pool.get_extra_key_bytes_per_token.return_value = 8

        core = Mock(spec=backend.DSV4AttnMetadata)
        row_ids = torch.arange(rows, dtype=torch.int32)
        indices = (row_ids[:, None] + torch.arange(128, dtype=torch.int32)) % 127
        lengths = row_ids % 127 + 1
        core.swa_page_indices = indices
        core.swa_topk_lengths = lengths
        core.sparse_page_indices.return_value = indices.flip(0)
        core.sparse_topk_lengths.return_value = lengths.flip(0)
        runner = object.__new__(backend.DeepseekV4AttnBackend)
        runner.token_to_kv_pool = pool
        runner.forward_metadata = SimpleNamespace(
            core_attn_metadata=core, late_layer_tail=None
        )
        runner.trtllm_attn = False
        runner.is_dsv41 = True
        runner.is_dspark_draft = False
        runner.store_cache = Mock()
        runner.head_dim_v = 2
        runner.softmax_scale = 0.5
        sink = torch.zeros(2)
        q = torch.arange(rows * 2 * 4, dtype=torch.float32).view(rows, 2, 4)
        if mixed:
            q = q.bfloat16()
        flash = Mock()
        flash.get_mla_metadata.side_effect = lambda: (object(), None)
        flash.flash_mla_with_kvcache.side_effect = lambda **kw: (
            kw["q"][..., :2].float() + 1,
            None,
        )
        platform = SimpleNamespace(is_sm120=False, is_sm100=False, is_blackwell=False)
        with (
            patch.dict(sys.modules, flash_mla=flash),
            patch.multiple(backend, _is_maca=True, _is_xpu=False),
            patch.object(backend, "get_platform", return_value=platform),
        ):
            result = runner.forward(
                q,
                None,
                None,
                SimpleNamespace(layer_id=0),
                SimpleNamespace(forward_mode=mode),
                compress_ratio=2 if compressed else 0,
                attn_sink=sink,
                save_kv_cache=save,
            )

        if save:
            runner.store_cache.assert_called_once()
        else:
            runner.store_cache.assert_not_called()
        pool.request_window.commit.assert_called_once()
        calls = [c.kwargs for c in flash.flash_mla_with_kvcache.call_args_list]
        self.assertEqual([c["q"].shape[0] for c in calls], expected_sizes)
        torch.testing.assert_close(result, q[..., :2].float() + 1, rtol=0, atol=0)
        schedules = [c["tile_scheduler_metadata"] for c in calls]
        if len(calls) == 1:
            self.assertIs(schedules[0], core.get_flashmla_metadata.return_value)
        else:
            self.assertEqual(len(set(schedules)), len(calls))
            core.get_flashmla_metadata.assert_not_called()
        start = 0
        for call, size in zip(calls, expected_sizes):
            span = slice(start, start + size)
            self.assertEqual(call["k_cache"].data_ptr(), cache.data_ptr())
            self.assertIs(call["attn_sink"], sink)
            self.assertTrue(call["is_fp8_kvcache"])
            torch.testing.assert_close(call["indices"], indices[span, None])
            torch.testing.assert_close(call["topk_length"], lengths[span])
            if compressed:
                self.assertEqual(call["extra_k_cache"].data_ptr(), extra.data_ptr())
                torch.testing.assert_close(
                    call["extra_indices_in_kvcache"],
                    core.sparse_page_indices.return_value[span, None],
                )
                torch.testing.assert_close(
                    call["extra_topk_length"],
                    core.sparse_topk_lengths.return_value[span],
                )
            else:
                self.assertIsNone(call["extra_indices_in_kvcache"])
                self.assertIsNone(call["extra_topk_length"])
            start += size

    def test_long_prefill(self):
        self._check_dispatch(ForwardMode.EXTEND, 8192, [1024] * 8)
        self._check_dispatch(ForwardMode.EXTEND, 1025, [1024, 1], compressed=True)

    def test_chunked_output_preserves_kernel_dtype(self):
        # The split path should have the same return contract as one launch.
        self._check_dispatch(ForwardMode.EXTEND, 1024, [1024], mixed=True)
        self._check_dispatch(ForwardMode.EXTEND, 1025, [1024, 1], mixed=True)

    def test_reported_boundary_without_cache_store(self):
        for rows in (6553, 6554):
            with self.subTest(rows=rows):
                self._check_dispatch(
                    ForwardMode.EXTEND,
                    rows,
                    [1024] * 6 + [rows - 6144],
                    compressed=True,
                    save=False,
                )

    def test_non_chunked_paths(self):
        self._check_dispatch(ForwardMode.EXTEND, 1024, [1024])
        self._check_dispatch(ForwardMode.DECODE, 1025, [1025])
        self._check_dispatch(ForwardMode.TARGET_VERIFY, 1025, [1025])


if __name__ == "__main__":
    unittest.main()
