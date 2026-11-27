# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""Dependency-free FMHA loader, planner and backend gate regression tests."""

import ast
import functools
import importlib
import inspect
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

OPS = (
    Path(__file__).resolve().parents[4]
    / "python/sglang/srt/layers/attention/minimax_sparse_ops"
)


def load_adapter(version="2.10.0+metax"):
    names = {
        "MSAUnavailableError",
        "_load_fmha_msa",
        "_accepts_keyword",
        "_run_fmha_msa_plan",
        "msa_available",
    }
    tree = ast.parse((OPS / "msa.py").read_text())
    tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
    namespace = dict(
        functools=functools,
        importlib=importlib,
        inspect=inspect,
        torch=SimpleNamespace(
            __version__=version,
            cuda=SimpleNamespace(get_device_capability=lambda: (8, 9)),
        ),
    )
    exec(compile(tree, str(OPS / "msa.py"), "exec"), namespace)
    return SimpleNamespace(**namespace)


class TestMSAAdapter(unittest.TestCase):
    def test_metax_loads_compatibility_package(self):
        adapter = load_adapter()
        package = SimpleNamespace(fmha_msa=lambda: None, fmha_msa_plan=lambda: None)
        with patch.object(importlib, "import_module", return_value=package) as loader:
            self.assertTrue(adapter.msa_available())
            loader.assert_called_once_with("fmha_msa")

    def test_nvidia_retains_existing_package(self):
        adapter = load_adapter("2.10.0")
        adapter.torch.cuda.get_device_capability = lambda: (10, 0)
        package = SimpleNamespace(fmha_sm100=lambda: None, fmha_sm100_plan=lambda: None)
        with patch.object(importlib, "import_module", return_value=package) as loader:
            self.assertTrue(adapter.msa_available())
            loader.assert_called_once_with("fmha_sm100")

    def test_missing_or_invalid_exports_disable_msa(self):
        for result in (ImportError("not installed"), SimpleNamespace(fmha_msa=None)):
            adapter = load_adapter()
            kwargs = (
                {"side_effect": result}
                if isinstance(result, Exception)
                else {"return_value": result}
            )
            with patch.object(importlib, "import_module", **kwargs):
                self.assertFalse(adapter.msa_available())

    def test_legacy_planner_drops_only_safe_optional_arguments(self):
        adapter = load_adapter()
        planner = Mock(spec=lambda value: None, return_value="plan")

        # Give the mock the actual legacy signature for inspect.signature.
        def legacy(value):
            return planner(value)

        package = SimpleNamespace(fmha_msa=lambda: None, fmha_msa_plan=legacy)
        with patch.object(importlib, "import_module", return_value=package):
            self.assertEqual(
                adapter._run_fmha_msa_plan(
                    1, use_fp8_kvcache=False, split_prefill_decode=False
                ),
                "plan",
            )
            planner.assert_called_once_with(1)
            with self.assertRaisesRegex(adapter.MSAUnavailableError, "FP8"):
                adapter._run_fmha_msa_plan(1, use_fp8_kvcache=True)

    def test_planner_errors_become_fallback_errors(self):
        adapter = load_adapter()

        def planner(**kwargs):
            raise ValueError("unsupported shape")

        package = SimpleNamespace(fmha_msa=lambda: None, fmha_msa_plan=planner)
        with patch.object(importlib, "import_module", return_value=package):
            with self.assertRaisesRegex(
                adapter.MSAUnavailableError, "unsupported shape"
            ):
                adapter._run_fmha_msa_plan()

    def test_backend_requires_matching_pages_and_safe_dtype(self):
        tree = ast.parse((OPS.parent / "minimax_sparse_backend.py").read_text())
        backend = next(
            n
            for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "MiniMaxSparseAttnBackend"
        )
        init = next(
            n
            for n in backend.body
            if isinstance(n, ast.FunctionDef) and n.name == "__init__"
        )
        gate = next(
            n.value
            for n in ast.walk(init)
            if isinstance(n, ast.Assign)
            and isinstance(n.value, ast.BoolOp)
            and any(
                isinstance(t, ast.Attribute) and t.attr == "use_msa" for t in n.targets
            )
        )
        gate = compile(ast.Expression(gate), "<msa-gate>", "eval")
        for block in (32, 128):
            for page in (1, 32, 128):
                for fp8, fp8_ok in ((False, False), (True, False), (True, True)):
                    context = dict(
                        self=SimpleNamespace(
                            block_size_k=block,
                            hisparse_coordinator=None,
                            topk_blocks=16,
                            kv_pool=SimpleNamespace(page_size=page),
                        ),
                        envs=SimpleNamespace(
                            SGLANG_DISABLE_MSA=SimpleNamespace(get=lambda: False)
                        ),
                        msa_available=lambda: True,
                        _main_kv_is_fp8=fp8,
                        _msa_fp8_ok=fp8_ok,
                    )
                    self.assertEqual(
                        eval(gate, context), page == block and (not fp8 or fp8_ok)
                    )


if __name__ == "__main__":
    unittest.main()
