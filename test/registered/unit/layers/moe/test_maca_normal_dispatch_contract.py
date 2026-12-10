# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""MACA normal dispatch keeps native runner layouts and packed rows aligned."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.batch_overlap import two_batch_overlap
from sglang.srt.layers.moe.ep_moe import layer as ep_moe_layer
from sglang.srt.layers.moe.token_dispatcher.deepep import (
    DeepEPNormalDispatchOutput,
    _DeepEPDispatcherImplNormal,
)
from sglang.srt.layers.moe.utils import DeepEPMode, MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8Config
from sglang.srt.models.deepseek_common import moe_transport
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestMacaNormalDispatchContract(CustomTestCase):
    def test_wrapped_constructor_enables_each_legacy_maca_normal_dispatcher(self):
        """A wrapped legacy INT8 layer must produce expert-ordered rows for its GEMM.

        TBO owns two inner dispatchers; omitting either leaves that subbatch
        without its permutation plan. Native and modern runners retain their
        existing received-row layout.
        """

        def init_inner(inner, **kwargs):
            # Distributed buffers are external to this constructor wiring test.
            inner._normal_dispatcher = SimpleNamespace(use_maca_normal_permute=False)
            inner.expert_mask_gpu = None

        def init_base(layer, **kwargs):
            # Avoid allocating model weights; run the real TBO wrapper init.
            torch.nn.Module.__init__(layer)
            layer.runner_backend = MoeRunnerBackend.TRITON
            layer.quant_method = SimpleNamespace()
            layer.dispatcher = two_batch_overlap.MaybeTboDeepEPDispatcher()

        for tbo in (False, True):
            for maca, modern in ((True, False), (False, False), (True, True)):
                with self.subTest(tbo=tbo, maca=maca, modern=modern), ExitStack() as s:
                    s.enter_context(
                        patch.object(ep_moe_layer.FusedMoE, "__init__", init_base)
                    )
                    s.enter_context(
                        patch.object(
                            two_batch_overlap.DeepEPDispatcher,
                            "__init__",
                            init_inner,
                        )
                    )
                    s.enter_context(
                        patch.object(
                            two_batch_overlap, "is_tbo_enabled", return_value=tbo
                        )
                    )
                    for module in (two_batch_overlap, ep_moe_layer):
                        s.enter_context(
                            patch.object(
                                module,
                                "get_moe_a2a_backend",
                                return_value=MoeA2ABackend.DEEPEP,
                            )
                        )
                    s.enter_context(
                        patch.object(
                            ep_moe_layer,
                            "get_deepep_mode",
                            return_value=DeepEPMode.NORMAL,
                        )
                    )
                    s.enter_context(
                        patch.object(ep_moe_layer, "is_maca", return_value=maca)
                    )
                    s.enter_context(patch.object(ep_moe_layer, "_is_npu", False))
                    s.enter_context(patch.object(ep_moe_layer, "_use_aiter", False))
                    s.enter_context(
                        patch.object(
                            ep_moe_layer.deep_gemm_wrapper,
                            "ENABLE_JIT_DEEPGEMM",
                            modern,
                        )
                    )
                    layer = ep_moe_layer.DeepEPMoE(
                        num_experts=8,
                        top_k=2,
                        hidden_size=256,
                        intermediate_size=256,
                        layer_id=0,
                        quant_config=W8A8Int8Config(),
                    )
                    self.assertEqual(len(layer.dispatcher._inners), 2 if tbo else 1)
                    for inner in layer.dispatcher._inners:
                        self.assertEqual(
                            inner._normal_dispatcher.use_maca_normal_permute,
                            maca and not modern,
                        )

    def test_native_runner_preserves_received_quantized_rows_and_scales(self):
        impl = object.__new__(_DeepEPDispatcherImplNormal)
        impl.async_finish = False
        impl.use_maca_normal_permute = False
        rows = torch.arange(24, dtype=torch.int8).view(3, 8)
        scales = torch.tensor([[0.25], [0.5], [1.0]])
        ids = torch.tensor([[0], [1], [0]])
        weights = torch.ones((3, 1))
        impl._dispatch_core = MagicMock(
            return_value=((rows, scales), ids, weights, [2, 1], None)
        )
        impl._deepep_permute = MagicMock(side_effect=AssertionError("native layout"))
        output = impl.dispatch_b(rows, ids, weights, None)
        self.assertIs(output.hidden_states, rows)
        self.assertIs(output.hidden_states_scale, scales)
        self.assertIsNone(output.seg_indptr)
        impl._deepep_permute.assert_not_called()
        # Existing constructors remain usable when no MACA reorder is requested.
        self.assertIsNone(
            DeepEPNormalDispatchOutput(rows, scales, ids, weights, []).seg_indptr
        )

    def test_maca_legacy_runner_receives_permuted_operand_and_plan(self):
        impl = object.__new__(_DeepEPDispatcherImplNormal)
        impl.async_finish = False
        impl.use_maca_normal_permute = True
        rows = torch.arange(24, dtype=torch.bfloat16).view(3, 8)
        ids = torch.tensor([[0], [1], [0]])
        weights = torch.ones((3, 1))
        reordered = rows[[0, 2, 1]]
        reorder_ids = torch.tensor([0, 0, 1])
        segments = torch.tensor([0, 2, 3])
        impl._dispatch_core = MagicMock(return_value=(rows, ids, weights, [2, 1], None))
        impl._deepep_permute = MagicMock(
            return_value=(reorder_ids, segments, reordered)
        )
        output = impl.dispatch_b(rows, ids, weights, None)
        self.assertIs(output.hidden_states, reordered)
        self.assertIs(output.reorder_topk_ids, reorder_ids)
        self.assertIs(output.seg_indptr, segments)

    def test_uneven_attention_scatter_keeps_all_packed_representations_aligned(self):
        packed = torch.arange(30).view(5, 6).bfloat16()
        bf16 = torch.arange(20).view(5, 4).bfloat16()
        quant = torch.arange(20).view(5, 4).to(torch.int8)
        scale = torch.arange(5).view(5, 1).float()
        parallel = SimpleNamespace(attn_tp_size=2, attn_tp_rank=1)
        with patch.object(moe_transport, "get_parallel", return_value=parallel):
            transport = moe_transport.MoeRowTransport(
                SimpleNamespace(),
                (packed, bf16, (quant, scale)),
                SimpleNamespace(dp_padding_mode=None),
                torch.arange(5),
                None,
                use_cp=False,
                moe_gather=False,
                attn_scatter=True,
            )
        a, b, (q, s) = transport.input
        for actual, original in ((a, packed), (b, bf16), (q, quant), (s, scale)):
            torch.testing.assert_close(actual, original[3:])
            self.assertTrue(actual.is_contiguous())
        torch.testing.assert_close(transport.input_ids, torch.tensor([3, 4]))
        self.assertEqual([x.shape[0] for x in transport._a2a_scatter_chunks], [3, 2])

    def test_padding_mask_clears_all_packed_representations(self):
        operand = (
            torch.ones((4, 8), dtype=torch.bfloat16),
            torch.ones((4, 6), dtype=torch.bfloat16),
            (torch.ones((4, 6), dtype=torch.int8), torch.ones((4, 1))),
        )
        moe_transport._mask_dp_pad_rows(
            operand, SimpleNamespace(num_token_non_padded=torch.tensor(2))
        )
        for leaf in (operand[0], operand[1], *operand[2]):
            self.assertTrue((leaf[:2] == 1).all())
            self.assertTrue((leaf[2:] == 0).all())


if __name__ == "__main__":
    unittest.main()
