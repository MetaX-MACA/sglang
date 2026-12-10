# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""MACA fast decode must plan the same KV rail that the updater submits."""

import unittest
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from sglang.srt.layers.attention import flashinfer_backend as backend
from sglang.test.test_utils import CustomTestCase


class TestMacaDecodeIndptr(CustomTestCase):
    def test_window_and_full_rails_use_their_own_host_indptr(self):
        full = torch.tensor([0, 1001], dtype=torch.int32)
        window = torch.tensor([0, 129], dtype=torch.int32)
        calls = []
        wrapper = NS(
            is_cuda_graph_enabled=True,
            _fixed_batch_size=1,
            _paged_kv_indices_buf=torch.arange(1001),
            _float_workspace_buffer=None,
            _int_workspace_buffer=None,
            _pin_memory_int_workspace_buffer=None,
            device=0,
            use_tensor_cores=False,
            _window_left=128,
            _logits_soft_cap=0,
            _cached_q_data_type=torch.bfloat16,
            _cached_kv_data_type=torch.bfloat16,
            _cached_module=NS(plan=lambda *args: calls.append(args)),
        )
        wrapper.begin_forward = partial(backend.fast_decode_plan, wrapper)
        updater = NS(
            attn_backend=NS(runner_ids=NS(reads_are_translated=False)),
            kv_last_page_len=torch.ones(1, dtype=torch.int32),
            num_qo_heads=16,
            num_kv_heads=1,
            head_dim=128,
            data_type=torch.bfloat16,
            q_data_type=torch.bfloat16,
        )
        spec = NS(
            kv_indptr=full,
            kv_indices=torch.arange(1001),
            window_kv_indptr=window,
            window_kv_indices=torch.arange(129),
        )
        with (
            patch.object(backend, "global_override_indptr_cpu", full),
            patch.object(backend, "global_override_window_indptr_cpu", window),
            patch.object(torch.cuda, "device", return_value=nullcontext()),
        ):
            for window_rail, expected in ((True, window), (False, full)):
                backend.FlashInferIndicesUpdaterDecode.call_begin_forward(
                    updater,
                    wrapper,
                    torch.tensor([129]),
                    129,
                    window,
                    None,
                    spec,
                    None,
                    plan=None,
                    req_pool_indices=None,
                    window_rail=window_rail,
                )
                torch.testing.assert_close(calls[-1][3], expected)
                self.assertIs(backend.global_override_indptr_cpu, full)
            # A direct call without a host override must use its own indptr.
            wrapper.begin_forward(
                window, spec.window_kv_indices, torch.ones(1), 16, 1, 128, 1
            )
            torch.testing.assert_close(calls[-1][3], window)


if __name__ == "__main__":
    unittest.main()
