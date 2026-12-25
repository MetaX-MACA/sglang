"""Offline checks for the opt-in S1 Decode Indexer plugin."""

from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

try:
    import torch
except ImportError:
    torch = None


PYTHON = Path(__file__).resolve().parents[2] / "python"
PACKAGE = PYTHON / "ds41_c600u_prefill_plugin/ds41_c600u_prefill/indexer"


def load(name):
    spec = importlib.util.spec_from_file_location(
        "_indexer_test." + name, PACKAGE / (name + ".py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class IndexerBoundary(unittest.TestCase):
    def test_s1_targets_match_unmodified_sources(self):
        manifest = json.loads((PACKAGE / "native.json").read_text())
        self.assertEqual(set(manifest), {"score", "topk"})
        for group in manifest.values():
            for filename, digest in group.items():
                data = (PYTHON / "sglang" / filename).read_bytes()
                self.assertEqual(sha256(data).hexdigest(), digest, filename)
        native = PYTHON / "sglang/kernels/ops/attention/dsv4"
        self.assertFalse(list(native.glob("*c600u_int8_score*")))

    def test_no_implicit_activation(self):
        plugin = load("plugin")
        for selection, flag in (
            ("", "1"),
            ("ds41_c600u_prefill", "1"),
            (plugin.ENTRY_POINT, "0"),
        ):
            with patch.dict(
                os.environ,
                SGLANG_PLUGINS=selection,
                DS41_S1_INT8_SCORE=flag,
                DS41_S1_INDEX_TOPK=flag,
            ):
                plugin.install()
                self.assertFalse(plugin._installed)


@unittest.skipIf(torch is None, "CPU torch is required for tensor layout checks")
class VerifyDispatch(unittest.TestCase):
    def setUp(self):
        # Stand in for device kernels only. The plugin uses real tensor layouts
        # and the same verification context as both S1 Decode entry points.
        self.fast = Mock(return_value="plugin")
        self.original = Mock(return_value="native")
        pkg = ModuleType("_indexer_test")
        pkg.c600u_int8_score = SimpleNamespace(int8_paged_mqa_logits=self.fast)
        dsv4 = ModuleType("sglang.kernels.ops.attention.dsv4")
        dsv4.index_logits = SimpleNamespace(
            is_maca=lambda: True,
            dsv4_index_cache_kind=lambda: SimpleNamespace(is_int8=True),
            maca_fp4_mqa_backend=lambda: "maca_c",
            index_weights_dtype=lambda: torch.float32,
        )
        with patch.dict(sys.modules, {pkg.__name__: pkg, dsv4.__name__: dsv4}):
            self.score = load("score")
        self.q = torch.zeros((8, 32, 128), dtype=torch.int8)
        self.k = torch.zeros((17, 64, 1, 132), dtype=torch.int8)
        self.w = torch.ones((8, 32))
        self.lengths = torch.tensor([0, 1, 63, 64, 65, 73, 89, 128])
        self.pages = torch.arange(16, dtype=torch.int32).reshape(2, 8).T
        self.args = [self.q, self.k, self.w, self.lengths, self.pages, object(), 128]

    def run_score(self, verify=True, **kwargs):
        def invoke(_, inputs):
            return self.score.paged_logits(self.original, *self.args, **kwargs)

        return self.score.verify_scope(invoke, None, SimpleNamespace(is_verify=verify))

    def test_independent_row_lengths_and_page_ids(self):
        self.assertEqual(self.run_score(next_n=1), "plugin")
        q, _, _, lengths, pages, _, _ = self.fast.call_args.args
        self.assertEqual(q.shape, (8, 1, 32, 128))
        self.assertEqual(lengths.dtype, torch.int32)
        self.assertEqual(lengths.shape, (8, 1))
        self.assertEqual(lengths.flatten().tolist(), self.lengths.tolist())
        self.assertTrue(pages.is_contiguous())
        self.assertTrue(torch.equal(pages, self.pages))
        self.original.assert_not_called()

    def test_grouped_verify_uses_each_positions_causal_length(self):
        self.args[0] = self.q.view(2, 4, 32, 128)
        self.args[3] = self.lengths.view(2, 4)
        self.args[4] = self.pages[:2]
        self.assertEqual(self.run_score(next_n=4), "plugin")
        q, _, _, lengths, pages, _, _ = self.fast.call_args.args
        self.assertEqual(q.shape, (8, 1, 32, 128))
        self.assertEqual(lengths.flatten().tolist(), self.lengths.tolist())
        self.assertTrue(torch.equal(pages, self.pages[:2].repeat_interleave(4, dim=0)))

    def test_unhandled_calls_forward_original_arguments(self):
        self.assertEqual(self.run_score(verify=False, next_n=1), "native")
        self.original.assert_called_once_with(*self.args, indices=None, next_n=1)
        indices = torch.arange(8)
        self.assertEqual(self.run_score(indices=indices), "native")
        self.original.assert_called_with(*self.args, indices=indices, next_n=None)
        self.args[0] = self.q.float()
        self.assertEqual(self.run_score(), "native")
        self.args[0] = self.q
        self.args[4] = self.pages[:, :1]
        self.assertEqual(self.run_score(), "native")
        self.fast.assert_not_called()

    def test_nested_call_and_exception_restore_context(self):
        def fail(_, inputs):
            self.assertEqual(self.run_score(verify=False), "native")
            self.assertEqual(
                self.score.paged_logits(self.original, *self.args), "plugin"
            )
            raise RuntimeError("scope exit")

        with self.assertRaisesRegex(RuntimeError, "scope exit"):
            self.score.verify_scope(fail, None, SimpleNamespace(is_verify=True))
        self.assertEqual(self.score.paged_logits(self.original, *self.args), "native")


if __name__ == "__main__":
    unittest.main()
