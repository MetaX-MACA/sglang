# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""Dependency-free GPU linear-verify regression tests (mock kernels only)."""

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from test_minimax_sparse_backend_metadata import (
    BACKEND,
    OPS,
    Tensor,
    make_backend,
    make_batch,
    make_layer,
)


def make_verify_batch():
    batch = make_batch("verify")
    batch.spec_info = SimpleNamespace(draft_token_num=3, topk=1)
    batch.extend_seq_lens = None
    batch.extend_seq_lens_cpu = None
    batch.extend_prefix_lens = None
    batch.positions = Tensor([8, 9, 10, 12, 13, 14])
    batch.out_cache_loc = Tensor([1, 2, 3, 4, 5, 6])
    batch.batch_size = 2
    batch.seq_lens_sum = 20
    return batch


def initialize(backend, batch, **kwargs):
    backend.init_forward_metadata_out_graph(batch, **kwargs)
    backend.init_forward_metadata_in_graph(batch)


class TestMiniMaxSparseLinearVerify(unittest.TestCase):
    def test_positions_define_causality_with_either_length_convention(self):
        backend, batch = make_backend(), make_verify_batch()
        for seq_lens in ([8, 12], [11, 15]):
            batch.seq_lens = Tensor(seq_lens)
            batch.seq_lens_cpu = Tensor(seq_lens)
            initialize(backend, batch)
            meta = backend._linear_verify_metadata
            self.assertEqual(meta.seq_lens.values, [9, 10, 11, 13, 14, 15])
            self.assertEqual(meta.req_pool_indices.values, [2, 2, 2, 7, 7, 7])
            self.assertIsNone(backend._prefill_seqblock_meta)
            self.assertGreaterEqual(backend._max_seqlen_k, 15)

    def test_graph_capture_bound_and_gpu_only_host_mirror(self):
        backend, batch = make_backend(), make_verify_batch()
        initialize(backend, batch, in_capture=True)
        self.assertEqual(backend._max_seqlen_k, backend.max_context_len)
        batch.seq_lens_cpu = None
        initialize(backend, batch)
        self.assertEqual(backend._max_seqlen_k, backend.max_context_len)
        self.assertEqual(backend._linear_verify_metadata.seq_lens.values[-1], 15)

    def test_device_metadata_hook_rereads_reused_input_storage(self):
        backend, batch = make_backend(), make_verify_batch()
        initialize(backend, batch)
        old = backend._linear_verify_metadata
        batch.positions.values[:] = [20, 21, 22, 30, 31, 32]
        batch.req_pool_indices.values[:] = [4, 9]
        backend.init_forward_metadata_in_graph(batch)
        meta = backend._linear_verify_metadata
        self.assertEqual(meta.seq_lens.values, [21, 22, 23, 31, 32, 33])
        self.assertEqual(meta.req_pool_indices.values, [4, 4, 4, 9, 9, 9])
        self.assertIsNot(meta, old)
        backend.init_forward_metadata_out_graph(make_batch("decode"))
        self.assertIsNone(backend._linear_verify_metadata)

    def test_decode_routing_and_original_batch_unchanged(self):
        backend, batch, layer = make_backend(), make_verify_batch(), make_layer()
        initialize(backend, batch)
        backend.forward_decode = Mock(return_value=("idx", "main"))
        q = Tensor([0] * 6, (6, 2, 4))
        old_fields = vars(batch).copy()
        for _ in range(2):
            result = backend.forward_extend(
                q, q, q, layer, batch, False, idx_q=q, idx_k=q, idx_v=q
            )
            self.assertEqual(result, ("idx", "main"))
        first, second = backend.forward_decode.call_args_list
        view = first.args[4]
        self.assertIsNot(view, batch)
        self.assertIs(view.seq_lens, second.args[4].seq_lens)
        self.assertIs(view.out_cache_loc, batch.out_cache_loc)
        self.assertIs(view.positions, batch.positions)
        self.assertEqual(view.batch_size, 6)
        self.assertIsNone(view.seq_lens_cpu)
        self.assertFalse(first.args[5])
        for name, value in old_fields.items():
            self.assertIs(getattr(batch, name), value)

    def test_actual_decode_call_fp8_scales_and_fused_kv(self):
        backend, batch, layer = make_backend(), make_verify_batch(), make_layer()
        initialize(backend, batch)
        backend.fp8_attn_gemm = True
        events = []
        backend.kv_pool.set_fused_kv_index_buffer.side_effect = lambda *a: (
            events.append("store")
        )

        def quant(q, scale):
            events.append(("quant", scale))
            return q

        backend.forward_decode.__func__.__globals__["_quant_q_fp8"] = quant
        ops = types.ModuleType(OPS)
        kernel = Mock(
            return_value=(Tensor([1] * 6, (6, 2, 4)), Tensor([2] * 6, (6, 2, 4)))
        )
        ops.minimax_sparse_decode = kernel
        q = Tensor([0] * 6, (6, 2, 4))
        with patch.dict(sys.modules, {OPS: ops}):
            idx, out = backend.forward_extend(
                q, q, q, layer, batch, idx_q=q, idx_k=q, idx_v=q
            )
            self.assertEqual((idx.shape, out.shape), ((6, 8), (6, 8)))
            self.assertEqual(events[:3], ["store", ("quant", 0.5), ("quant", 3.5)])
            self.assertEqual(kernel.call_args.args[10].values, [9, 10, 11, 13, 14, 15])
            self.assertEqual(kernel.call_args.args[9].values, [2, 2, 2, 7, 7, 7])
            for name in ("q", "k", "v", "idx_q", "idx_k", "idx_v"):
                self.assertEqual(
                    kernel.call_args.kwargs[name + "_scale"],
                    getattr(layer, name + "_scale_float"),
                )
            batch.minimax_m3_precached_sparse_layers = {layer.layer_id}
            backend.kv_pool.set_fused_kv_index_buffer.reset_mock()
            backend.forward_extend(q, q, q, layer, batch, idx_q=q, idx_k=q, idx_v=q)
            backend.kv_pool.set_fused_kv_index_buffer.assert_not_called()

    def test_disabled_index_value_preserves_none_output(self):
        backend, batch, layer = make_backend(), make_verify_batch(), make_layer()
        initialize(backend, batch)
        backend.disable_value_layer_ids = {layer.layer_id}
        ops = types.ModuleType(OPS)
        kernel = Mock(return_value=(None, Tensor([2] * 6, (6, 2, 4))))
        ops.minimax_sparse_decode = kernel
        q = Tensor([0] * 6, (6, 2, 4))
        with patch.dict(sys.modules, {OPS: ops}):
            idx, out = backend.forward_extend(
                q, q, q, layer, batch, idx_q=q, idx_k=q, idx_v=None
            )
        self.assertIsNone(idx)
        self.assertEqual(out.shape, (6, 8))
        self.assertIsNone(kernel.call_args.args[7])
        self.assertTrue(kernel.call_args.kwargs["disable_index_value"])
        self.assertIsNone(backend.kv_pool.set_fused_kv_index_buffer.call_args.args[5])

    def test_eager_msa_plan_uses_expanded_query_rows(self):
        backend, batch = make_backend(), make_verify_batch()
        backend._msa_owns_decode = True
        backend._prepare_msa_decode_meta = Mock()
        module = types.ModuleType("sglang.srt.layers.attention.minimax_sparse_ops.msa")
        module.MSAUnavailableError = RuntimeError
        with patch.dict(sys.modules, {module.__name__: module}):
            initialize(backend, batch)
        view = backend._prepare_msa_decode_meta.call_args.args[0]
        self.assertEqual(view.seq_lens.values, [9, 10, 11, 13, 14, 15])
        self.assertEqual(view.req_pool_indices.values, [2, 2, 2, 7, 7, 7])

    def test_unavailable_msa_plan_falls_back_to_triton(self):
        backend, batch = make_backend(), make_verify_batch()
        backend._msa_owns_decode = backend._use_msa_decode = backend.use_msa = True
        module = types.ModuleType("sglang.srt.layers.attention.minimax_sparse_ops.msa")
        module.MSAUnavailableError = type("MSAUnavailableError", (RuntimeError,), {})
        backend._prepare_msa_decode_meta = Mock(
            side_effect=module.MSAUnavailableError("unsupported planner layout")
        )
        with (
            patch.dict(sys.modules, {module.__name__: module}),
            patch.dict(
                backend.init_forward_metadata_out_graph.__globals__, logger=Mock()
            ),
        ):
            initialize(backend, batch)
        self.assertFalse(backend.use_msa)
        self.assertFalse(backend._msa_owns_decode)
        self.assertFalse(backend._use_msa_decode)
        self.assertIsNone(backend._msa_dec_meta)
        self.assertEqual(backend._linear_verify_metadata.seq_lens.numel(), 6)

    def test_invalid_tree_or_missing_metadata_fails_explicitly(self):
        backend, batch = make_backend(), make_verify_batch()
        for runtime_topk, input_topk in ((2, 1), (1, 2)):
            backend.speculative_eagle_topk = runtime_topk
            batch.spec_info.topk = input_topk
            with self.assertRaisesRegex(NotImplementedError, "topk 1"):
                initialize(backend, batch)
        backend.speculative_eagle_topk = batch.spec_info.topk = 1
        batch.spec_info.draft_token_num = 0
        with self.assertRaisesRegex(RuntimeError, "positive draft_token_num"):
            initialize(backend, batch)
        batch.spec_info.draft_token_num = 3
        batch.positions = None
        with self.assertRaisesRegex(RuntimeError, "one position per query"):
            initialize(backend, batch)
        batch.positions = Tensor([8])
        with self.assertRaisesRegex(RuntimeError, "one position per query"):
            initialize(backend, batch)
        q = Tensor([0] * 6, (6, 2, 4))
        with self.assertRaisesRegex(RuntimeError, "linear verify metadata"):
            backend.forward_extend(
                q, q, q, make_layer(), batch, idx_q=q, idx_k=q, idx_v=q
            )
        batch = make_verify_batch()
        initialize(backend, batch)
        q = Tensor([0] * 7, (7, 2, 4))
        with self.assertRaisesRegex(RuntimeError, "linear verify metadata"):
            backend.forward_extend(
                q, q, q, make_layer(), batch, idx_q=q, idx_k=q, idx_v=q
            )

    def test_npu_verify_keeps_existing_route(self):
        backend, batch, layer = make_backend(), make_batch("verify"), make_layer()
        backend.is_npu = True
        backend.speculative_num_draft_tokens = None
        backend._verify_meta_cg = {}
        backend._extend_meta = None
        backend._extend_meta_key = None
        backend._forward_npu_triton_verify = Mock(
            return_value=(Tensor([1] * 5, (5, 2, 4)), Tensor([2] * 5, (5, 2, 4)))
        )
        backend.forward_decode = Mock(side_effect=AssertionError("GPU route on NPU"))
        initialize(backend, batch)
        q = Tensor([0] * 5, (5, 2, 4))
        backend.forward_extend(q, q, q, layer, batch, idx_q=q, idx_k=q, idx_v=q)
        backend._forward_npu_triton_verify.assert_called_once()
        backend.forward_decode.assert_not_called()

    def test_runtime_configuration_uses_get_spec(self):
        source = BACKEND.read_text()
        self.assertIn(
            "self.speculative_eagle_topk = spec.speculative_eagle_topk", source
        )
        self.assertNotIn("runner.server_args.speculative_eagle_topk", source)


if __name__ == "__main__":
    unittest.main()
