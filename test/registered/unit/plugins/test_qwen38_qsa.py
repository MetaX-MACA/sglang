from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from sglang.srt.plugins.Qwen.feature import qsa
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestQSA(TestCase):
    def test_partial_prefix_and_causal_tail(self):
        shared = SimpleNamespace(
            layer_slots={5: 0},
            tail_width=3,
            _tail_offsets=torch.arange(3),
            indices=torch.tensor(
                [[[1, 2, -1, 0, 0, 0], [2, 4, 6, 0, 0, 0]]], dtype=torch.int32
            ),
            captured_len=torch.tensor([[3, 7]]),
        )
        result = qsa.lookup(shared, torch.tensor([1, 0]), torch.tensor([8, 3]), 5)
        self.assertEqual(result.tolist(), [[2, 4, 6, 7, 8, -1], [1, 2, 3, -1, -1, -1]])
        self.assertEqual(shared.indices[0, 0, 2].item(), -1)

    def test_builtin_override(self):
        backend = SimpleNamespace(token_to_kv_pool=None, _kv_shard_pool=None)
        with patch.dict("os.environ", SGLANG_QSA_USE_EXTERNAL_KERNEL="0"):
            qsa.init_backend(None, backend)
        original = Mock()
        result = qsa.forward_paged(original, backend, 1, 2, 3, 4)
        self.assertIs(result, original.return_value)
        original.assert_called_once_with(backend, 1, 2, 3, 4)

    @patch.dict("os.environ", SGLANG_QSA_USE_EXTERNAL_KERNEL="1")
    @patch.object(qsa, "is_maca", return_value=True)
    def test_optional_wheel_fallback(self, _):
        backend = SimpleNamespace(token_to_kv_pool=None, _kv_shard_pool=None)
        with patch(
            "sglang.srt.plugins.Qwen.feature.qwen_sparse_attn_adapter.QSAPagedAttention"
        ) as adapter:
            adapter.side_effect = ModuleNotFoundError(name="qwen_sparse_attn")
            qsa.init_backend(None, backend)
            self.assertIsNone(backend._external_qsa)
            adapter.side_effect = ModuleNotFoundError(name="nested_dependency")
            with self.assertRaises(ModuleNotFoundError):
                qsa.init_backend(None, backend)

    @patch.dict("os.environ", SGLANG_QSA_USE_EXTERNAL_KERNEL="1")
    def test_native_pool_formats(self):
        for dtype, shard in ((torch.float8_e4m3fn, None), (torch.bfloat16, object())):
            backend = SimpleNamespace(
                token_to_kv_pool=SimpleNamespace(dtype=dtype), _kv_shard_pool=shard
            )
            qsa.init_backend(None, backend)
            self.assertIsNone(backend._external_qsa)

    def test_layer_router_and_block_expansion(self):
        backend = Mock(compress_ratio=4, _external_qsa_logged_modes=set())
        backend._external_qsa.return_value = torch.ones(2, 3, 256)
        q = torch.ones(2, 3, 256)
        layer = SimpleNamespace(layer_id=5, scaling=256**-0.5)
        batch = Mock(seq_lens_cpu=None)
        indices = torch.zeros(2, 512, dtype=torch.int32)
        result = qsa.forward_paged(None, backend, q, layer, batch, indices)
        self.assertEqual(result.shape, (2, 768))
        backend.token_to_kv_pool.layer_router.read.assert_called_once_with(5)
        backend._expand_block_indices.assert_called_once_with(
            indices, backend._resolve_metadata.return_value
        )
        self.assertIs(
            backend._external_qsa.call_args.args[3],
            backend._expand_block_indices.return_value,
        )
