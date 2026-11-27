# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""Dependency-free tests for PD retraction failure and cleanup contracts."""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[4] / "python/sglang/srt"


def methods(path, owner, names, **bindings):
    tree = ast.parse((ROOT / path).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner)
    body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            *body,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(ROOT / path), "exec"), bindings)
    return type(owner, (), {name: bindings[name] for name in names})


class TestPDRetractionContract(unittest.TestCase):
    def make_req(self):
        req_type = methods(
            "managers/schedule_batch.py",
            "Req",
            ("offload_kv_cache", "load_kv_cache", "discard_retraction_backup"),
            RetractionBackup=lambda **kwargs: NS(**kwargs),
        )
        req = req_type()
        req.kv = NS(retraction_backup=None, req_pool_idx=0, mamba_pool_idx=None)
        req.seqlen = 4
        req._mamba_pool_needing_backup = Mock(return_value=None)

        class Mapping:
            def __getitem__(self, key):
                return [1, 2, 3]

        table = NS(req_to_token=Mapping())
        allocator = NS(
            get_cpu_copy=Mock(return_value="target"),
            get_draft_cpu_copy=Mock(return_value=("draft",)),
            load_cpu_copy=Mock(),
            load_draft_cpu_copy=Mock(),
        )
        return req, table, allocator

    def test_backup_is_published_only_after_both_copies_succeed(self):
        req, table, allocator = self.make_req()
        allocator.get_draft_cpu_copy.side_effect = RuntimeError("copy failed")
        with self.assertRaisesRegex(RuntimeError, "copy failed"):
            req.offload_kv_cache(table, allocator)
        self.assertIsNone(req.kv.retraction_backup)
        self.assertFalse(hasattr(req, "draft_kv_cache_cpu"))
        allocator.get_draft_cpu_copy.side_effect = None
        req.offload_kv_cache(table, allocator)
        self.assertEqual(req.draft_kv_cache_cpu, ("draft",))

    def test_restore_failure_keeps_backup_for_retry(self):
        req, table, allocator = self.make_req()
        req.offload_kv_cache(table, allocator)
        backup = req.kv.retraction_backup
        allocator.load_draft_cpu_copy.side_effect = RuntimeError("restore failed")
        with self.assertRaisesRegex(RuntimeError, "restore failed"):
            req.load_kv_cache(table, allocator)
        self.assertIs(req.kv.retraction_backup, backup)
        allocator.load_draft_cpu_copy.side_effect = None
        req.load_kv_cache(table, allocator)
        self.assertIsNone(req.kv.retraction_backup)
        self.assertFalse(hasattr(req, "draft_kv_cache_cpu"))

    def test_discard_is_idempotent(self):
        req, table, allocator = self.make_req()
        req.offload_kv_cache(table, allocator)
        req.retracted_draft_input = {"hidden_states": "latest"}
        req.discard_retraction_backup()
        req.discard_retraction_backup()
        self.assertIsNone(req.kv.retraction_backup)
        self.assertFalse(hasattr(req, "draft_kv_cache_cpu"))
        self.assertFalse(hasattr(req, "retracted_draft_input"))

    def test_resume_preserves_checkpoint_until_restore_succeeds(self):
        restore = Mock()
        cls = methods(
            "disaggregation/decode.py",
            "DecodePreallocQueue",
            ("resume_retracted_reqs",),
            restore_kv_cache=restore,
            logger=Mock(),
            get_disagg=lambda: NS(disaggregation_decode_retraction_backup="cpu_tensor"),
        )
        for fails in (True, False):
            with self.subTest(fails=fails):
                restore.reset_mock()
                restore.side_effect = RuntimeError("restore failed") if fails else None
                req = NS(
                    rid="req",
                    seqlen=6,
                    is_retracted=True,
                    retracted_draft_input={"latest": True},
                )
                queue = cls()
                queue.retracted_queue = [req]
                queue.req_to_token_pool = NS(available_size=lambda: 1)
                queue.token_to_kv_pool_allocator = NS(
                    prealloc_fits_assumes_reclaim=lambda: False
                )
                queue.tree_cache = object()
                queue._uses_swa_reservation = Mock(return_value=True)
                queue._swa_aware_allocatable_token_budgets = Mock(
                    return_value=(100, 100)
                )
                queue._allocatable_token_budgets = Mock(return_value=95)
                queue._swa_tail_allocatable_token_budget = Mock(return_value=95)
                queue._prealloc_required_tokens = Mock(return_value=(5, 5))
                queue._prealloc_reservation_fits = Mock(return_value=True)
                queue._pre_alloc = Mock()
                if fails:
                    with self.assertRaisesRegex(RuntimeError, "restore failed"):
                        queue.resume_retracted_reqs()
                    self.assertTrue(req.is_retracted)
                    self.assertEqual(queue.retracted_queue, [req])
                else:
                    self.assertEqual(queue.resume_retracted_reqs(), [req])
                    self.assertFalse(req.is_retracted)
                    self.assertEqual(queue.retracted_queue, [])
                self.assertEqual(req.retracted_draft_input, {"latest": True})
                queue._allocatable_token_budgets.assert_called_once_with(
                    count_retracted=False, extra_reserved_reqs=1
                )
                queue._swa_tail_allocatable_token_budget.assert_called_once_with(
                    count_retracted=False, extra_reserved_reqs=1
                )

    def test_draft_pool_registration_and_payload_validation(self):
        cls = methods(
            "mem_cache/allocator/base.py",
            "BaseTokenToKVPoolAllocator",
            ("register_draft_kv_pool", "get_draft_cpu_copy", "load_draft_cpu_copy"),
        )
        obj = cls()
        obj._kvcache = object()
        obj._draft_kv_pools = []
        module = ModuleType("sglang.srt.mem_cache.memory_pool")
        module.HybridLinearKVPool = type("HybridLinearKVPool", (), {})
        pool = NS(get_cpu_copy=Mock(return_value="draft"), load_cpu_copy=Mock())
        with patch.dict(sys.modules, {module.__name__: module}):
            obj.register_draft_kv_pool(obj._kvcache)
            obj.register_draft_kv_pool(pool)
            obj.register_draft_kv_pool(pool)
        self.assertEqual(obj.get_draft_cpu_copy([1]), ("draft",))
        with self.assertRaises(TypeError):
            obj.load_draft_cpu_copy([], [1])
        with self.assertRaises(ValueError):
            obj.load_draft_cpu_copy((), [1])
        obj.load_draft_cpu_copy(("draft",), [1])
        pool.load_cpu_copy.assert_called_once_with("draft", [1])

    def test_snapshot_rejects_uncovered_backends_and_unsettled_overlap(self):
        config = NS(
            disaggregation_mode="decode",
            disaggregation_decode_retraction_backup="host_pool",
        )
        cls = methods(
            "managers/schedule_batch.py",
            "ScheduleBatch",
            ("_snapshot_spec_for_retract",),
            get_disagg=lambda: config,
        )
        obj = cls()
        obj.spec_algorithm = NS(is_eagle=lambda: True)
        obj.enable_overlap = True
        obj.spec_info = NS(future_indices=None)
        with self.assertRaisesRegex(NotImplementedError, "cpu_tensor"):
            obj._snapshot_spec_for_retract(0)
        config.disaggregation_decode_retraction_backup = "cpu_tensor"
        with self.assertRaisesRegex(NotImplementedError, "disable-overlap"):
            obj._snapshot_spec_for_retract(0)


if __name__ == "__main__":
    unittest.main()
