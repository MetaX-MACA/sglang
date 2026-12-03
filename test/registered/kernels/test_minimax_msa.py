# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""Block32 adapter/parity checks; GPU tests call MSA directly, never fallback.

Run from the repository root with PYTHONPATH=python:
    python test/registered/kernels/test_minimax_msa.py TestMSAAdapter -v
    timeout 120s python test/registered/kernels/test_minimax_msa.py TestMSABlock32 -v
"""

import ast
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

OPS = (
    Path(__file__).resolve().parents[3]
    / "python/sglang/srt/layers/attention/minimax_sparse_ops"
)
spec = importlib.util.spec_from_file_location("_msa_under_test", OPS / "msa.py")
msa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(msa)


class TestMSAAdapter(unittest.TestCase):
    def test_blockq2_expansion_preserves_selection_order_and_request_boundaries(self):
        topk = torch.tensor([[[4, 0, 2, -1], [3, 1, -1, -1], [6, 0, 3, -1]]])
        actual = msa._expand_prefill_topk(topk, torch.tensor([0, 3, 4]), 4, 2)
        expected = topk[:, [0, 0, 1, 2], :].permute(1, 0, 2).to(torch.int32)
        torch.testing.assert_close(actual, expected)
        self.assertTrue(actual.is_contiguous())
        self.assertEqual(actual.dtype, torch.int32)

    def test_msa_requires_matching_physical_pages(self):
        tree = ast.parse((OPS.parent / "minimax_sparse_backend.py").read_text())
        backend = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef)
            and node.name == "MiniMaxSparseAttnBackend"
        )
        init = next(
            node
            for node in backend.body
            if isinstance(node, ast.FunctionDef) and node.name == "__init__"
        )
        assignment = next(
            node
            for node in ast.walk(init)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Attribute) and target.attr == "use_msa"
                for target in node.targets
            )
            and isinstance(node.value, ast.BoolOp)
        )
        condition = compile(ast.Expression(assignment.value), "<msa-gate>", "eval")
        envs = SimpleNamespace(SGLANG_DISABLE_MSA=SimpleNamespace(get=lambda: False))
        for block_size in (32, 128):
            for page_size in (1, 32, 128):
                with self.subTest(block_size=block_size, page_size=page_size):
                    backend = SimpleNamespace(
                        block_size_k=block_size,
                        topk_blocks=16,
                        kv_pool=SimpleNamespace(page_size=page_size),
                    )
                    enabled = eval(
                        condition,
                        dict(
                            self=backend,
                            envs=envs,
                            msa_available=lambda: True,
                            _main_kv_is_fp8=False,
                            _msa_fp8_ok=False,
                        ),
                    )
                    self.assertEqual(enabled, page_size == block_size)

    def test_metax_can_use_installed_package(self):
        msa.msa_available.cache_clear()
        try:
            with (
                patch.object(torch, "__version__", "2.10.0+metax3.8.2"),
                patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)),
                patch.object(
                    msa, "_load_fmha_msa", return_value=(lambda: None, lambda: None)
                ),
            ):
                self.assertTrue(msa.msa_available())
        finally:
            msa.msa_available.cache_clear()


def make_inputs(decode=False):
    torch.manual_seed(20261020)
    page = 32
    q_lengths = [1, 1] if decode else [3, 5]
    seq_lengths = [141, 225]
    slots = torch.tensor([3, 1], device="cuda", dtype=torch.int32)
    table = torch.zeros((4, 256), device="cuda", dtype=torch.int32)
    pages = [[9, 2, 18, 5, 12, 6, 17, 3], [20, 4, 25, 7, 22, 8, 27, 11]]
    for slot, physical in zip([3, 1], pages):
        table[slot] = (
            (
                torch.tensor(physical, device="cuda")[:, None] * page
                + torch.arange(page, device="cuda")[None, :]
            )
            .flatten()
            .to(torch.int32)
        )
    # Deliberately retain the indexer's non-ID-sorted order; no duplicates.
    selections = (
        [[[4, 0, 2, -1], [6, 0, 3, -1]]]
        if decode
        else [
            [[4, 0, 2, -1], [3, 1, -1, -1], [6, 0, 3, -1], [5, 0, 2, -1], [6, 1, 3, -1]]
        ]
    )
    return SimpleNamespace(
        q=torch.randn((sum(q_lengths), 16, 128), device="cuda", dtype=torch.bfloat16),
        k=torch.randn((40 * page, 1, 128), device="cuda", dtype=torch.bfloat16),
        v=torch.randn((40 * page, 1, 128), device="cuda", dtype=torch.bfloat16),
        topk=torch.tensor(selections, device="cuda", dtype=torch.int32),
        table=table,
        slots=slots,
        seq=torch.tensor(seq_lengths, device="cuda", dtype=torch.int32),
        cu=torch.tensor(
            [0, q_lengths[0], sum(q_lengths)], device="cuda", dtype=torch.int32
        ),
        prefix=torch.tensor(
            [s - q for s, q in zip(seq_lengths, q_lengths)],
            device="cuda",
            dtype=torch.int32,
        ),
    )


class TestMSABlock32(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or not msa.msa_available():
            raise unittest.SkipTest("A supported GPU and fmha_msa package are required")

    def check_accuracy(self, actual, expected):
        torch.cuda.synchronize()
        self.assertTrue(torch.isfinite(actual).all().item())
        torch.testing.assert_close(
            actual.float(), expected.float(), rtol=2e-2, atol=5e-3
        )
        relative_l2 = (
            actual.float() - expected.float()
        ).norm() / expected.float().norm()
        self.assertLess(relative_l2.item(), 1e-2)
        print(f"relative_l2={relative_l2.item():.6g}")

    def test_prefill_same_unsorted_topk_as_triton(self):
        inputs = make_inputs()
        actual = msa.msa_sparse_prefill_main(
            inputs.q,
            inputs.k,
            inputs.v,
            inputs.topk,
            inputs.table,
            inputs.slots,
            inputs.cu,
            inputs.seq,
            inputs.prefix,
            32,
            block_size_q=2,
        )
        from sglang.kernels.ops.attention.minimax_sparse.prefill.topk_sparse import (
            flash_prefill_with_gqa_share_sparse,
        )

        expected = flash_prefill_with_gqa_share_sparse(
            q=inputs.q,
            k_cache=inputs.k,
            v_cache=inputs.v,
            sink=None,
            req_to_token=inputs.table,
            slot_ids=inputs.slots,
            topk_idx=inputs.topk,
            block_size_q=2,
            block_size_k=32,
            cu_seqlens=inputs.cu,
            seq_lens=inputs.seq,
            prefix_lens=inputs.prefix,
            max_seqlen_q=5,
        )
        self.check_accuracy(actual, expected)

    def test_decode_same_unsorted_topk_as_triton(self):
        inputs = make_inputs(decode=True)
        actual = msa.msa_sparse_decode_main(
            inputs.q,
            inputs.k,
            inputs.v,
            inputs.topk,
            inputs.table,
            inputs.slots,
            inputs.seq,
            32,
        )
        from sglang.kernels.ops.attention.minimax_sparse.decode.topk_sparse import (
            flash_decode_with_gqa_share_sparse,
        )

        expected = flash_decode_with_gqa_share_sparse(
            q=inputs.q,
            sink=None,
            k_cache=inputs.k,
            v_cache=inputs.v,
            req_to_token=inputs.table,
            seq_lens=inputs.seq,
            slot_ids=inputs.slots,
            block_size=32,
            topk_idx=inputs.topk,
        )
        self.check_accuracy(actual, expected)


if __name__ == "__main__":
    unittest.main()
