#!/usr/bin/env python3
# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""CPU-only PD EAGLE retraction regression against AST-extracted source.

Run from the repository root: python test/registered/unit/disaggregation/test_pd_eagle_retraction.py -v
No sglang module is imported, no pool constructor/device initialization runs,
and every tensor is allocated on CPU. Only platform synchronization and external
metadata containers are stubbed; KV get/load and checkpoint logic are production
methods. Source edits are picked up on each invocation.
"""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from typing import NamedTuple
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[4] / "python/sglang"
MEMORY = "srt/mem_cache/memory_pool.py"
BASE = "srt/mem_cache/allocator/base.py"
SCHEDULE = "srt/managers/schedule_batch.py"
BUILDER = "srt/speculative/eagle_disaggregation.py"


def extract(path, owner, names, **bindings):
    """Compile selected real methods only, excluding imports/bases/decorators."""
    filename = ROOT / path
    tree = ast.parse(filename.read_text(encoding="utf-8"), filename=str(filename))
    body = tree.body
    if owner is not None:
        body = next(
            n for n in body if isinstance(n, ast.ClassDef) and n.name == owner
        ).body
    selected = []
    for name in names:
        node = next(
            n
            for n in body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name
        )
        node.decorator_list = []
        selected.append(node)
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            )
        ]
        + selected,
        type_ignores=[],
    )
    namespace = {"torch": torch, **bindings}
    exec(compile(ast.fix_missing_locations(module), str(filename), "exec"), namespace)
    return {name: namespace[name] for name in names}


def source_class(path, owner, names, **bindings):
    return type(owner, (), extract(path, owner, names, **bindings))


# Never call a real platform hook: even synchronize can initialize MACA.
PLATFORM = NS(synchronize=lambda: None)
MHA = source_class(
    MEMORY,
    "MHATokenToKVPool",
    ("get_cpu_copy", "load_cpu_copy"),
    current_platform=PLATFORM,
)
KONLY = source_class(
    MEMORY,
    "MHATokenToKOnlyPool",
    ("get_cpu_copy", "load_cpu_copy"),
    current_platform=PLATFORM,
)
COMPOSITE = source_class(
    MEMORY, "MiniMaxSparseKVPool", ("get_cpu_copy", "load_cpu_copy")
)
ALLOCATOR = source_class(
    BASE,
    "BaseTokenToKVPoolAllocator",
    (
        "__init__",
        "get_kvcache",
        "register_draft_kv_pool",
        "get_draft_cpu_copy",
        "load_draft_cpu_copy",
    ),
)
CONTEXT = NS(
    disagg=NS(
        disaggregation_mode="decode",
        disaggregation_decode_retraction_backup="cpu_tensor",
    ),
    spec=None,
)
RetractionBackup = extract(
    "srt/mem_cache/common.py", None, ("RetractionBackup",), NamedTuple=NamedTuple
)["RetractionBackup"]


class HybridReqPoolStub:
    pass


REQ = source_class(
    SCHEDULE,
    "Req",
    (
        "_mamba_pool_needing_backup",
        "offload_kv_cache",
        "load_kv_cache",
        "discard_retraction_backup",
    ),
    RetractionBackup=RetractionBackup,
    HybridReqToTokenPool=HybridReqPoolStub,
)
BATCH = source_class(
    SCHEDULE,
    "ScheduleBatch",
    ("_snapshot_spec_for_retract",),
    get_disagg=lambda: CONTEXT.disagg,
)


def snapshot(batch, idx, settings):
    CONTEXT.disagg.disaggregation_mode = settings.disaggregation_mode
    batch._snapshot_spec_for_retract(idx)


def build(batch, settings, last_tokens, future_map, **overrides):
    CONTEXT.spec = settings
    return builder(**overrides)(batch, last_tokens, future_map)


class HybridStub:
    def __init__(self, full_kv_pool, mamba_pool):
        self.full_kv_pool = full_kv_pool
        self.mamba_pool = mamba_pool


MEMORY_STUB = ModuleType("sglang.srt.mem_cache.memory_pool")
MEMORY_STUB.HybridLinearKVPool = HybridStub


def pool(seed, k_only=False):
    obj = (KONLY if k_only else MHA)()
    obj.cpu_copy_carries_mamba = False
    obj.layer_num = 2
    obj.cpu_offloading_chunk_size = 2  # Exercise multiple chunks and a short tail.
    obj.use_hnd = False
    obj.k_buffer = [
        torch.arange(64, dtype=torch.float32, device="cpu").reshape(16, 2, 2)
        + seed
        + layer * 100
        for layer in range(obj.layer_num)
    ]
    if not k_only:
        obj.v_buffer = [k + 1000 for k in obj.k_buffer]
    return obj


def composite(seed, index_kind="k"):
    obj = COMPOSITE()
    obj.cpu_copy_carries_mamba = False
    obj.main_pool = pool(seed)
    obj.index_k_pool = (
        pool(seed + 2000, k_only=True) if index_kind in ("k", "both") else None
    )
    obj.index_kv_pool = pool(seed + 4000) if index_kind in ("kv", "both") else None
    return obj


def buffers(obj):
    if isinstance(obj, COMPOSITE):
        for name in ("main_pool", "index_k_pool", "index_kv_pool"):
            child = getattr(obj, name)
            if child is not None:
                yield from buffers(child)
    else:
        yield from obj.k_buffer
        yield from getattr(obj, "v_buffer", ())


def allocator(target, drafts=()):
    obj = ALLOCATOR(16, 1, torch.float32, "cpu", target, False)
    # The paged allocator's routing is irrelevant; use real target pool methods.
    obj.get_cpu_copy = lambda indices, mamba_indices=None, req_pool_index=None: (
        target.get_cpu_copy(indices, mamba_indices=mamba_indices)
    )
    obj.load_cpu_copy = (
        lambda payload, indices, mamba_indices=None, req_pool_index=None: (
            target.load_cpu_copy(payload, indices, mamba_indices=mamba_indices)
        )
    )
    with patch.dict(sys.modules, {MEMORY_STUB.__name__: MEMORY_STUB}):
        for draft in drafts:
            obj.register_draft_kv_pool(draft)
    return obj


def request():
    req = REQ()
    req.kv = NS(
        req_pool_idx=0, mamba_pool_idx=None, retraction_backup=None, holds_mamba=False
    )
    req.output_dsa_topk_indices = None
    req.seqlen = 6
    req.rid = "cpu-regression"
    req.output_ids = [7, 42]
    req.output_topk_p = [0.8, 0.2]
    req.output_topk_index = [11, 12]
    req.hidden_states_tensor = torch.tensor([1.0, 2.0], device="cpu")
    return req


def token_map(indices):
    return NS(req_to_token=torch.tensor([indices], dtype=torch.int64, device="cpu"))


def args(**kwargs):
    settings = NS(
        **{
            "disaggregation_mode": "decode",
            "speculative_eagle_topk": 2,
            "enable_multi_layer_eagle": False,
            "speculative_num_steps": 2,
            "speculative_use_rejection_sampling": False,
            **kwargs,
        }
    )
    CONTEXT.disagg.disaggregation_mode = settings.disaggregation_mode
    CONTEXT.spec = settings
    return settings


def spec_batch(reqs, *, probs=True):
    batch = BATCH()
    batch.reqs = reqs
    batch.device = "cpu"
    batch.enable_overlap = False
    batch.spec_algorithm = NS(is_eagle=lambda: True)
    n = len(reqs)
    batch.spec_info = NS(
        topk_p=torch.tensor([[0.6, 0.4]] * n, device="cpu", requires_grad=True),
        topk_index=torch.tensor([[99, 98]] * n, device="cpu"),
        hidden_states=torch.tensor([[9.0, 8.0]] * n, device="cpu", requires_grad=True),
        draft_probs=(
            torch.tensor([[0.1, 0.2, 0.7]] * n, device="cpu", requires_grad=True)
            if probs
            else None
        ),
        bonus_tokens=torch.tensor([r.output_ids[-1] for r in reqs], device="cpu"),
        future_indices=None,
    )
    return batch


def builder(**overrides):
    return extract(
        BUILDER,
        None,
        ("build_eagle_disagg_draft_input",),
        EagleDraftInput=overrides.get("EagleDraftInput", NS),
        CaptureHiddenMode=NS(LAST="last"),
        RelayPayload=NS(),
        get_spec=lambda: CONTEXT.spec,
    )["build_eagle_disagg_draft_input"]


class KVRetractionTests(unittest.TestCase):
    def assert_backup(self, req, target, drafts):
        self.assertIs(req.kv.retraction_backup, target)
        self.assertIs(req.draft_kv_cache_cpu, drafts)

    def test_target_two_drafts_overwritten_slots_reallocated_and_repeated(self):
        for index_kind in ("k", "kv", "both", "none"):
            with self.subTest(index_kind=index_kind):
                pools = [
                    composite(10, index_kind),
                    pool(300),
                    composite(600, index_kind),
                ]
                alloc = allocator(pools[0], pools[1:])
                req = request()
                mapping = token_map([1, 3, 5, 7, 9, 15])
                for destination in ([2, 4, 6, 8, 10, 14], [1, 3, 5, 7, 9, 15]):
                    old = mapping.req_to_token[0, :5].clone()
                    expected = [[b[old].clone() for b in buffers(p)] for p in pools]
                    req.offload_kv_cache(mapping, alloc)
                    self.assertEqual(len(req.draft_kv_cache_cpu), 2)
                    for p in pools:
                        for b in buffers(p):
                            b.fill_(
                                -1234
                            )  # Reuse all old slots, including target/index state.
                    mapping = token_map(destination)
                    new = mapping.req_to_token[0, :5]
                    req.load_kv_cache(mapping, alloc)
                    for p, values in zip(pools, expected):
                        for b, value in zip(buffers(p), values):
                            torch.testing.assert_close(b[new], value)
                            self.assertTrue(torch.all(b[destination[-1]] == -1234))
                    self.assertIsNone(req.kv.retraction_backup)
                    self.assertFalse(hasattr(req, "draft_kv_cache_cpu"))

    def test_no_draft(self):
        target = pool(0)
        alloc = allocator(target)
        self.assertIsInstance(alloc._draft_kv_pools, list)
        req = request()
        mapping = token_map([1, 2, 3, 4, 5, 6])
        expected = target.k_buffer[0][1:6].clone()
        req.offload_kv_cache(mapping, alloc)
        self.assertEqual(req.draft_kv_cache_cpu, ())
        target.k_buffer[0].zero_()
        req.load_kv_cache(mapping, alloc)
        torch.testing.assert_close(target.k_buffer[0][1:6], expected)

    def test_identity_dedup_and_target_exclusion(self):
        target, draft = pool(0), pool(100)
        alloc = allocator(target, (target, draft, draft))
        self.assertEqual(len(alloc._draft_kv_pools), 1)
        self.assertIs(alloc._draft_kv_pools[0], draft)
        other = pool(100)  # Equal values are not equal identity.
        with patch.dict(sys.modules, {MEMORY_STUB.__name__: MEMORY_STUB}):
            alloc.register_draft_kv_pool(other)
        self.assertEqual(len(alloc._draft_kv_pools), 2)

    def test_hybrid_shared_state_dedup_and_independent_state_rejection(self):
        target, draft, state = pool(0), pool(100), object()
        alloc = ALLOCATOR(16, 1, torch.float32, "cpu", HybridStub(target, state), False)
        with patch.dict(sys.modules, {MEMORY_STUB.__name__: MEMORY_STUB}):
            for p in (
                alloc._kvcache,
                target,
                HybridStub(target, state),
                HybridStub(draft, state),
                draft,
            ):
                alloc.register_draft_kv_pool(p)
            with self.assertRaises(NotImplementedError):
                alloc.register_draft_kv_pool(HybridStub(pool(200), object()))
        self.assertEqual(len(alloc._draft_kv_pools), 1)
        self.assertIs(alloc._draft_kv_pools[0], draft)

    def test_payload_type_and_count_rejected_before_any_draft_write(self):
        alloc = allocator(pool(0), (pool(100), pool(200)))
        indices = torch.tensor([1, 2, 3], device="cpu")
        payload = alloc.get_draft_cpu_copy(indices)
        self.assertIsInstance(payload, tuple)
        for bad, error in (
            (list(payload), TypeError),
            (None, TypeError),
            (payload[:1], ValueError),
            (payload + payload[:1], ValueError),
        ):
            with self.subTest(payload_type=type(bad), error=error):
                with (
                    patch.object(alloc._draft_kv_pools[0], "load_cpu_copy") as first,
                    patch.object(alloc._draft_kv_pools[1], "load_cpu_copy") as second,
                ):
                    with self.assertRaises(error):
                        alloc.load_draft_cpu_copy(bad, indices)
                    first.assert_not_called()
                    second.assert_not_called()

    def test_failed_load_keeps_both_backups_and_allows_retry(self):
        for failure in ("target", "first_draft", "second_draft"):
            with self.subTest(failure=failure):
                target, first, second = pool(0), pool(100), pool(200)
                alloc = allocator(target, (first, second))
                req = request()
                mapping = token_map([1, 2, 3, 4, 5, 6])
                expected = [
                    [b[1:6].clone() for b in buffers(p)]
                    for p in (target, first, second)
                ]
                req.offload_kv_cache(mapping, alloc)
                backup, drafts = req.kv.retraction_backup, req.draft_kv_cache_cpu
                req.retracted_draft_input = {"retained": True}
                for p in (target, first, second):
                    for b in buffers(p):
                        b.fill_(-1)
                victim = {
                    "target": alloc,
                    "first_draft": first,
                    "second_draft": second,
                }[failure]
                with patch.object(
                    victim,
                    "load_cpu_copy",
                    side_effect=RuntimeError("injected load failure"),
                ):
                    with self.assertRaisesRegex(RuntimeError, "injected"):
                        req.load_kv_cache(mapping, alloc)
                self.assert_backup(req, backup, drafts)
                self.assertEqual(req.retracted_draft_input, {"retained": True})
                req.load_kv_cache(mapping, alloc)
                for p, values in zip((target, first, second), expected):
                    for b, value in zip(buffers(p), values):
                        torch.testing.assert_close(b[1:6], value)
                self.assertIsNone(req.kv.retraction_backup)
                self.assertFalse(hasattr(req, "draft_kv_cache_cpu"))

    def test_failed_offload_does_not_publish_partial_backup(self):
        req = request()
        alloc = allocator(pool(0), (pool(100),))
        with patch.object(
            alloc, "get_draft_cpu_copy", side_effect=RuntimeError("copy failed")
        ):
            with self.assertRaises(RuntimeError):
                req.offload_kv_cache(token_map([1, 2, 3, 4, 5, 6]), alloc)
        self.assertIsNone(req.kv.retraction_backup)
        self.assertFalse(hasattr(req, "draft_kv_cache_cpu"))

    def test_abort_discards_all_backups_idempotently(self):
        req = request()
        req.offload_kv_cache(
            token_map([1, 2, 3, 4, 5, 6]), allocator(pool(0), (pool(100),))
        )
        req.retracted_draft_input = {"hidden_states": torch.ones(2, device="cpu")}
        for _ in range(2):
            req.discard_retraction_backup()
            self.assertIsNone(req.kv.retraction_backup)
            for name in ("draft_kv_cache_cpu", "retracted_draft_input"):
                self.assertFalse(hasattr(req, name))
        self.assertEqual(req.output_ids, [7, 42])


class SpecRetractionTests(unittest.TestCase):
    def test_snapshot_owns_cpu_storage_and_restores_latest_not_initial_pd(self):
        req = request()
        batch = spec_batch([request(), req])
        # Distinguish rows so extracting index zero cannot accidentally pass.
        with torch.no_grad():
            for name in ("topk_p", "topk_index", "hidden_states", "draft_probs"):
                getattr(batch.spec_info, name)[0].fill_(3)
        snapshot(batch, 1, args())
        checkpoint = req.retracted_draft_input
        expected = {name: tensor.clone() for name, tensor in checkpoint.items()}
        for name, value in checkpoint.items():
            source = getattr(batch.spec_info, name)
            self.assertEqual(value.device.type, "cpu")
            self.assertFalse(value.requires_grad)
            self.assertIsNone(value.grad_fn)
            self.assertNotEqual(
                value.untyped_storage().data_ptr(), source.untyped_storage().data_ptr()
            )
            with torch.no_grad():
                source.fill_(0)
            torch.testing.assert_close(value, expected[name])
        resumed = spec_batch([req])
        result = build(
            resumed,
            args(speculative_use_rejection_sampling=True),
            torch.tensor([42], device="cpu"),
            None,
        )
        self.assertEqual(req.output_topk_index[0], 11)
        self.assertEqual(result.topk_index[0, 0].item(), 99)
        for name, value in expected.items():
            torch.testing.assert_close(getattr(result, name)[0], value)
        self.assertEqual(result.bonus_tokens.tolist(), [42])
        self.assertFalse(hasattr(req, "retracted_draft_input"))
        # A second retraction must replace the first checkpoint with newer state.
        resumed.spec_info = result
        result.future_indices = None
        result.topk_index[0, 0] = 123
        snapshot(resumed, 0, args())
        result2 = build(resumed, args(), torch.tensor([42], device="cpu"), None)
        self.assertEqual(result2.topk_index[0, 0].item(), 123)

    def test_mixed_fresh_pd_and_resumed(self):
        resumed, fresh = request(), request()
        batch = spec_batch([resumed, fresh], probs=False)
        snapshot(batch, 0, args())
        result = build(batch, args(), torch.tensor([42, 42], device="cpu"), None)
        self.assertEqual(result.topk_index.tolist(), [[99, 98], [11, 12]])
        torch.testing.assert_close(
            result.hidden_states, torch.tensor([[9.0, 8.0], [1.0, 2.0]], device="cpu")
        )
        torch.testing.assert_close(
            result.topk_p, torch.tensor([[0.6, 0.4], [0.8, 0.2]], device="cpu")
        )
        self.assertFalse(hasattr(resumed, "retracted_draft_input"))
        self.assertFalse(hasattr(fresh, "retracted_draft_input"))

    def test_multi_layer_restores_none_hidden_states_and_full_topk_width(self):
        resumed, fresh = request(), request()
        settings = args(enable_multi_layer_eagle=True, speculative_num_steps=3)
        width = settings.speculative_eagle_topk * settings.speculative_num_steps
        batch = spec_batch([resumed, fresh], probs=False)
        batch.spec_info.hidden_states = None
        resumed.hidden_states_tensor = fresh.hidden_states_tensor = None
        # Include an extra column to verify the topk * steps slice boundary.
        batch.spec_info.topk_p = torch.arange(
            2 * (width + 1), dtype=torch.float32, device="cpu"
        ).reshape(2, width + 1)
        batch.spec_info.topk_index = torch.arange(
            99, 99 + 2 * (width + 1), dtype=torch.int64, device="cpu"
        ).reshape(2, width + 1)
        fresh.output_topk_p = [0.1 * i for i in range(width + 1)]
        fresh.output_topk_index = list(range(11, 11 + width + 1))
        snapshot(batch, 0, settings)
        self.assertIsNone(resumed.retracted_draft_input["hidden_states"])
        expected_p = resumed.retracted_draft_input["topk_p"][:width].clone()
        expected_index = resumed.retracted_draft_input["topk_index"][:width].clone()
        batch.spec_info.topk_p.zero_()
        batch.spec_info.topk_index.zero_()
        result = build(batch, settings, torch.tensor([42, 42], device="cpu"), None)
        self.assertIsNone(result.hidden_states)
        self.assertEqual(tuple(result.topk_p.shape), (2, width))
        self.assertEqual(tuple(result.topk_index.shape), (2, width))
        torch.testing.assert_close(result.topk_p[0], expected_p)
        torch.testing.assert_close(result.topk_index[0], expected_index)
        torch.testing.assert_close(
            result.topk_p[1], torch.tensor(fresh.output_topk_p[:width], device="cpu")
        )
        self.assertEqual(result.topk_index[1].tolist(), fresh.output_topk_index[:width])
        self.assertFalse(hasattr(resumed, "retracted_draft_input"))
        self.assertFalse(hasattr(fresh, "retracted_draft_input"))

    def test_optional_rejection_distribution_all_resumed(self):
        reqs = [request(), request()]
        batch = spec_batch(reqs)
        for idx in range(2):
            snapshot(batch, idx, args())
        result = build(
            batch,
            args(speculative_use_rejection_sampling=True),
            torch.tensor([42, 42], device="cpu"),
            None,
        )
        torch.testing.assert_close(result.draft_probs, batch.spec_info.draft_probs)

    def test_rejection_mixed_missing_full_distribution_is_explicit_error(self):
        for missing in ("fresh", "checkpoint"):
            with self.subTest(missing=missing):
                reqs = [request(), request()]
                batch = spec_batch(reqs)
                snapshot(batch, 0, args())
                checkpoint = reqs[0].retracted_draft_input
                if missing == "checkpoint":
                    batch.spec_info.draft_probs = None
                    snapshot(batch, 1, args())
                with self.assertRaises((ValueError, RuntimeError, NotImplementedError)):
                    build(
                        batch,
                        args(speculative_use_rejection_sampling=True),
                        torch.tensor([42, 42], device="cpu"),
                        None,
                    )
                self.assertIs(reqs[0].retracted_draft_input, checkpoint)

    def test_failed_builder_keeps_snapshot_for_retry(self):
        req = request()
        batch = spec_batch([req])
        snapshot(batch, 0, args())
        checkpoint = req.retracted_draft_input
        with self.assertRaisesRegex(RuntimeError, "constructor failed"):
            build(
                batch,
                args(),
                torch.tensor([42], device="cpu"),
                None,
                EagleDraftInput=Mock(side_effect=RuntimeError("constructor failed")),
            )
        self.assertIs(req.retracted_draft_input, checkpoint)
        build(batch, args(), torch.tensor([42], device="cpu"), None)
        self.assertFalse(hasattr(req, "retracted_draft_input"))

    def test_future_and_overlap_reject_without_publishing(self):
        for overlap, future in ((True, None), (False, torch.tensor([3], device="cpu"))):
            with self.subTest(overlap=overlap):
                req = request()
                batch = spec_batch([req])
                batch.enable_overlap = overlap
                batch.spec_info.future_indices = future
                with self.assertRaises(NotImplementedError):
                    snapshot(batch, 0, args())
                self.assertFalse(hasattr(req, "retracted_draft_input"))

    def test_bonus_checkpoint_mismatch_rejects_without_publishing(self):
        req = request()
        batch = spec_batch([req])
        batch.spec_info.bonus_tokens[0] = 41
        with self.assertRaisesRegex(RuntimeError, "[Tt]oken mismatch"):
            snapshot(batch, 0, args())
        self.assertFalse(hasattr(req, "retracted_draft_input"))

    def test_snapshot_only_pd_decode_eagle(self):
        for mode, eagle in (("prefill", True), ("null", True), ("decode", False)):
            with self.subTest(mode=mode, eagle=eagle):
                req = request()
                batch = spec_batch([req])
                batch.spec_algorithm = NS(is_eagle=lambda: eagle)
                batch.enable_overlap = True  # Gating precedes unsupported-state checks.
                snapshot(batch, 0, args(disaggregation_mode=mode))
                self.assertFalse(hasattr(req, "retracted_draft_input"))


class DecodeResumeBookkeepingTests(unittest.TestCase):
    def test_resume_marks_success_only_after_load_and_removes_only_resumed(self):
        queue_cls = source_class(
            "srt/disaggregation/decode.py",
            "DecodePreallocQueue",
            ("resume_retracted_reqs",),
            logger=Mock(),
            get_disagg=lambda: CONTEXT.disagg,
            restore_kv_cache=lambda req, tree, req_pool, alloc, backend: (
                req.load_kv_cache(req_pool, alloc)
            ),
        )
        for failure in ("prealloc", "load", None):
            with self.subTest(failure=failure):
                logger = Mock()
                # Bind a fresh logger per case; no decode module imports execute.
                queue_cls.resume_retracted_reqs.__globals__["logger"] = logger
                req, waiting = request(), request()
                waiting.rid = "not-selected"
                req.is_retracted = waiting.is_retracted = True
                mapping = token_map([1, 2, 3, 4, 5, 6])
                mapping.available_size = Mock(return_value=2)
                alloc = allocator(pool(0), (pool(100),))
                req.offload_kv_cache(mapping, alloc)
                backup, draft_backup = req.kv.retraction_backup, req.draft_kv_cache_cpu
                req.retracted_draft_input = {"checkpoint": True}
                checkpoint = req.retracted_draft_input
                queue = queue_cls()
                queue.retracted_queue = [req, waiting]
                original_queue = queue.retracted_queue
                queue.tree_cache = object()
                queue.req_to_token_pool = mapping
                queue.token_to_kv_pool_allocator = alloc
                queue._uses_swa_reservation = Mock(return_value=False)
                queue._allocatable_token_budgets = Mock(return_value=100)
                queue._prealloc_required_tokens = Mock(return_value=(5, 0))
                queue._prealloc_reservation_fits = Mock(return_value=True)
                alloc.prealloc_fits_assumes_reclaim = Mock(return_value=False)
                events = []

                def prealloc(candidate):
                    self.assertIs(candidate, req)
                    self.assertTrue(req.is_retracted)
                    events.append("prealloc")
                    if failure == "prealloc":
                        raise RuntimeError("injected prealloc failure")

                real_load = req.load_kv_cache

                def load(req_pool, kv_allocator):
                    self.assertTrue(req.is_retracted)
                    self.assertIs(queue.retracted_queue, original_queue)
                    self.assertIs(req.kv.retraction_backup, backup)
                    self.assertIs(req.draft_kv_cache_cpu, draft_backup)
                    logger.info.assert_not_called()
                    events.append("load")
                    if failure == "load":
                        raise RuntimeError("injected load failure")
                    real_load(req_pool, kv_allocator)

                # Only bookkeeping is under test here, not allocation rollback.
                queue._pre_alloc = Mock(side_effect=prealloc)
                with patch.object(req, "load_kv_cache", side_effect=load) as load_mock:
                    if failure is not None:
                        with self.assertRaisesRegex(
                            RuntimeError, "injected " + failure
                        ):
                            queue.resume_retracted_reqs(rids_to_check=[req.rid])
                        self.assertTrue(req.is_retracted)
                        self.assertIs(queue.retracted_queue, original_queue)
                        self.assertEqual(queue.retracted_queue, [req, waiting])
                        self.assertIs(req.kv.retraction_backup, backup)
                        self.assertIs(req.draft_kv_cache_cpu, draft_backup)
                        logger.info.assert_not_called()
                    else:
                        resumed = queue.resume_retracted_reqs(rids_to_check=[req.rid])
                        self.assertEqual(resumed, [req])
                        self.assertFalse(req.is_retracted)
                        self.assertEqual(queue.retracted_queue, [waiting])
                        self.assertIsNone(req.kv.retraction_backup)
                        self.assertFalse(hasattr(req, "draft_kv_cache_cpu"))
                        logger.info.assert_called_once()
                    queue._pre_alloc.assert_called_once_with(req)
                    if failure == "prealloc":
                        load_mock.assert_not_called()
                        self.assertEqual(events, ["prealloc"])
                    else:
                        load_mock.assert_called_once_with(mapping, alloc)
                        self.assertEqual(events, ["prealloc", "load"])
                self.assertIs(req.retracted_draft_input, checkpoint)
                self.assertTrue(waiting.is_retracted)
                self.assertEqual(
                    queue._allocatable_token_budgets.call_args_list[0].kwargs,
                    {"count_retracted": False},
                )
                if failure != "prealloc":
                    queue._allocatable_token_budgets.assert_called_with(
                        count_retracted=False, extra_reserved_reqs=1
                    )


class WorkerRegistrationTests(unittest.TestCase):
    def test_single_and_multi_runner_pd_registration(self):
        for multi in (False, True):
            filename = (
                "multi_layer_eagle_worker_v2.py" if multi else "eagle_worker_v2.py"
            )
            owner = "MultiLayerEagleDraftWorker" if multi else "EagleDraftWorker"
            worker_cls = source_class(
                "srt/speculative/" + filename,
                owner,
                ("alloc_memory_pool",),
                get_disagg=lambda: CONTEXT.disagg,
                get_spec=lambda: CONTEXT.spec,
            )
            for mode in ("prefill", "decode", "null"):
                with self.subTest(multi=multi, mode=mode):
                    target, draft1, draft2 = pool(0), pool(100), pool(200)
                    alloc = allocator(target)
                    runners = [NS(token_to_kv_pool=draft1), NS(token_to_kv_pool=draft2)]
                    worker = worker_cls()
                    args(disaggregation_mode=mode)
                    worker.draft_worker = NS(alloc_memory_pool=Mock())
                    worker.draft_runner = runners[0]
                    worker.draft_runner_list = runners + runners[:1]
                    worker.init_token_map = Mock()
                    worker.init_lm_head = Mock()
                    worker._init_boundary_kv_fix_state = Mock()
                    req_pool, config = object(), object()
                    with patch.dict(sys.modules, {MEMORY_STUB.__name__: MEMORY_STUB}):
                        worker.alloc_memory_pool(config, req_pool, alloc)
                    worker.draft_worker.alloc_memory_pool.assert_called_once_with(
                        memory_pool_config=config,
                        req_to_token_pool=req_pool,
                        token_to_kv_pool_allocator=alloc,
                    )
                    self.assertIs(worker.req_to_token_pool, req_pool)
                    self.assertIs(worker.token_to_kv_pool_allocator, alloc)
                    expected = (
                        ([draft1, draft2] if multi else [draft1])
                        if mode != "null"
                        else []
                    )
                    self.assertEqual(len(alloc._draft_kv_pools), len(expected))
                    for actual, wanted in zip(alloc._draft_kv_pools, expected):
                        self.assertIs(actual, wanted)


if __name__ == "__main__":
    unittest.main()
