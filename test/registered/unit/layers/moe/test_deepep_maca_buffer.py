"""MACA DeepEP low-latency startup checks without a device or DeepEP wheel."""

import logging
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.layers.moe import utils as moe_utils
from sglang.srt.layers.moe.token_dispatcher import deepep
from sglang.srt.layers.moe.utils import DeepEPMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

GIB = 1 << 30
RDMA_BYTES = 4_076_912_768


@pytest.fixture
def runtime(monkeypatch):
    group = Mock()
    group.size.return_value = 16
    buffer = Mock()
    buffer.get_low_latency_rdma_size_hint.side_effect = (
        lambda tokens, hidden, ranks, experts: (
            RDMA_BYTES if experts == 384 else 1_358_971_008
        )
    )
    buffer.return_value.group_size = 16

    def gather_local(out, local, group):
        out[:] = [local] * group.size()

    gather = Mock(side_effect=gather_local)
    resources = SimpleNamespace(buffers={})
    monkeypatch.setattr(deepep, "get_resources", lambda: resources)
    monkeypatch.setattr(deepep, "Buffer", buffer, raising=False)
    monkeypatch.setattr(deepep, "is_maca", lambda: True, raising=False)
    monkeypatch.setattr(deepep, "check_deepep_package", lambda: "deep_ep")
    monkeypatch.setattr(deepep, "_is_npu", False)
    monkeypatch.setattr(deepep.dist, "all_gather_object", gather)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        Mock(return_value=SimpleNamespace(multi_processor_count=80)),
    )
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", Mock(return_value=(14 * GIB, 72 * GIB))
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", Mock(return_value=0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setenv("MXSHMEM_SYMMETRIC_SIZE", str(4 * GIB))
    monkeypatch.setenv("SGLANG_DEEPEP_MAX_NUM_EXPERTS", "0")
    monkeypatch.setenv("NVSHMEM_QP_DEPTH", "1024")

    def get(experts=384, rows=None):
        return deepep.DeepEPBuffer.get_deepep_buffer(
            group, 5120, 2, DeepEPMode.LOW_LATENCY, 256, experts, dispatch_rows=rows
        )

    return SimpleNamespace(get=get, group=group, buffer=buffer, gather=gather)


def test_small_heap_fails_before_buffer_construction(runtime, monkeypatch):
    monkeypatch.setenv("MXSHMEM_SYMMETRIC_SIZE", str(2 * GIB))
    with pytest.raises(ValueError, match="MXSHMEM_SYMMETRIC_SIZE.*4076912768"):
        runtime.get()
    runtime.buffer.assert_not_called()
    assert deepep.DeepEPBuffer._state().buffer is None


def test_peer_heap_error_is_visible_before_local_allocation(runtime):
    def small_peer(out, local, group):
        out[:] = [local] * group.size()
        out[7] = (*local[:-1], 2 * GIB)

    runtime.gather.side_effect = small_peer
    with pytest.raises(ValueError, match="rank 7.*MXSHMEM_SYMMETRIC_SIZE"):
        runtime.get()
    runtime.buffer.assert_not_called()


def test_inconsistent_layout_fails_before_allocation(runtime):
    def other_capacity(out, local, group):
        out[:] = [local] * group.size()
        out[1] = (0, 128, *local[2:])

    runtime.gather.side_effect = other_capacity
    with pytest.raises(ValueError, match="ranks 0 and 1 disagree"):
        runtime.get()
    runtime.buffer.assert_not_called()


def test_peer_queue_pair_mismatch_fails_before_allocation(runtime):
    def short_peer(out, local, group):
        out[:] = [local] * group.size()
        out[1] = (*local[:3], 8, local[-1])

    runtime.gather.side_effect = short_peer
    with pytest.raises(ValueError, match="ranks 0 and 1 disagree.*queue pairs"):
        runtime.get()
    runtime.buffer.assert_not_called()


def test_no_collective_inside_graph_recording(runtime, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="Warm up DeepEP"):
        runtime.get()
    runtime.gather.assert_not_called()
    torch.cuda.mem_get_info.assert_not_called()
    runtime.buffer.assert_not_called()


def test_dispatch_uses_actual_rows_before_first_allocation(runtime):
    dispatcher = object.__new__(deepep._DeepEPDispatcherImplLowLatency)
    dispatcher.group = runtime.group
    dispatcher.hidden_size = 5120
    dispatcher.params_bytes = 2
    dispatcher.deepep_mode = DeepEPMode.LOW_LATENCY
    dispatcher.num_max_dispatch_tokens_per_rank = 128
    dispatcher.num_experts = 384
    dispatcher._dispatch_core = Mock(return_value=(None, None, None, None))
    topk = SimpleNamespace(
        topk_ids=torch.zeros(192, 8, dtype=torch.int64),
        topk_weights=torch.empty(192, 8),
    )
    with pytest.raises(
        ValueError, match="192.*SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128"
    ):
        dispatcher.dispatch_a(torch.empty(32 * 6, 5120), topk)
    runtime.buffer.assert_not_called()


@pytest.mark.parametrize("rows", [None, 0, 32])
def test_check_first_warmup_after_early_allocation(runtime, rows):
    runtime.get(rows=rows)
    if rows:
        deepep.DeepEPBuffer.prepare_capture()
    with pytest.raises(ValueError, match="257 dispatch rows"):
        runtime.get(rows=257)
    runtime.buffer.assert_called_once()
    assert runtime.gather.call_count == 2


def test_no_repeated_checks_on_warm_path(runtime):
    first = runtime.get(rows=256)
    deepep.DeepEPBuffer.prepare_capture()
    for rows in [256, 256, 192, 160, 1, 0]:
        assert runtime.get(rows=rows) is first
    assert runtime.gather.call_count == 2
    assert torch.cuda.mem_get_info.call_count == 2


def test_empty_warmups_leave_the_first_real_dispatch_pending(runtime, monkeypatch):
    first = runtime.get(rows=0)
    assert runtime.get(rows=0) is first
    with monkeypatch.context() as recording:
        recording.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        assert runtime.get(rows=0) is first
    assert runtime.gather.call_count == 2
    with pytest.raises(ValueError, match="257 dispatch rows"):
        runtime.get(rows=257)
    for rows in [160, 0, 1]:
        assert runtime.get(rows=rows) is first
    assert runtime.gather.call_count == 4


def test_draft_first_requires_capacity_for_target(runtime):
    first = runtime.get(128)
    with pytest.raises(ValueError, match="SGLANG_DEEPEP_MAX_NUM_EXPERTS=384"):
        runtime.get(384)
    assert runtime.get(128) is first
    runtime.buffer.assert_called_once()
    runtime.gather.assert_called_once()


def test_extra_rdma_space_cannot_replace_missing_queue_pairs(runtime):
    # An allocation can have sufficient bytes while it still only has
    # 128 / 16 = 8 queue pairs per rank. The target needs 384 / 16 = 24.
    runtime.buffer.get_low_latency_rdma_size_hint.side_effect = None
    runtime.buffer.get_low_latency_rdma_size_hint.return_value = RDMA_BYTES
    first = runtime.get(128, rows=160)
    with pytest.raises(ValueError, match="24 queue pairs.*8.*MAX_NUM_EXPERTS=384"):
        runtime.get(384, rows=192)
    assert runtime.get(128, rows=160) is first
    runtime.buffer.assert_called_once()
    runtime.gather.assert_called_once()


def test_peer_input_ends_empty_warmup_on_every_rank(runtime):
    first = runtime.get(rows=0)

    def peer_has_rows(out, local, group):
        out[:] = [local] * group.size()
        out[7] = (192, *local[1:])

    runtime.gather.side_effect = peer_has_rows
    assert runtime.get(rows=0) is first
    assert runtime.get(rows=160) is first
    assert runtime.gather.call_count == 2


def test_default_arguments_do_not_reach_the_layout_hint(runtime):
    first = runtime.get(128)
    assert (
        deepep.DeepEPBuffer.get_deepep_buffer(
            runtime.group, 8192, 2, DeepEPMode.LOW_LATENCY
        )
        is first
    )
    runtime.buffer.get_low_latency_rdma_size_hint.assert_called_once_with(
        256, 5120, 16, 128
    )


def test_preallocated_target_and_draft_reuse(runtime, monkeypatch):
    monkeypatch.setenv("SGLANG_DEEPEP_MAX_NUM_EXPERTS", "384")
    first = runtime.get(128)
    assert runtime.get(384) is first
    assert runtime.get(128) is first
    runtime.buffer.assert_called_once_with(
        runtime.group, 0, RDMA_BYTES, low_latency_mode=True, num_qps_per_rank=24
    )
    runtime.gather.assert_called_once()
    assert torch.cuda.mem_get_info.call_count == 2


@pytest.mark.parametrize("heap", [None, "4G", str(RDMA_BYTES)])
def test_heap_without_explicit_byte_shortfall(runtime, monkeypatch, heap):
    if heap is None:
        monkeypatch.delenv("MXSHMEM_SYMMETRIC_SIZE")
    else:
        monkeypatch.setenv("MXSHMEM_SYMMETRIC_SIZE", heap)
    assert runtime.get() is runtime.buffer.return_value


def test_free_memory_is_advisory(runtime, caplog):
    torch.cuda.mem_get_info.return_value = (3 * GIB, 72 * GIB)
    with caplog.at_level(logging.WARNING):
        runtime.get()
    assert "--mem-fraction-static" in caplog.text


def test_non_maca_skips_mxshmem(runtime, monkeypatch):
    monkeypatch.setattr(deepep, "is_maca", lambda: False, raising=False)
    monkeypatch.setenv("MXSHMEM_SYMMETRIC_SIZE", "1")
    runtime.get()
    runtime.gather.assert_not_called()
    torch.cuda.mem_get_info.assert_not_called()


def test_mxmesh_skips_mxshmem(runtime, monkeypatch):
    monkeypatch.setattr(deepep, "check_deepep_package", lambda: "mxmesh")
    monkeypatch.setenv("MXSHMEM_SYMMETRIC_SIZE", "1")
    runtime.get()
    runtime.gather.assert_not_called()
    torch.cuda.mem_get_info.assert_not_called()


def test_capture_accounts_for_init_only_once(runtime, monkeypatch, caplog):
    from sglang.srt.model_executor.model_runner_components import (
        cuda_graph_setup as setup,
    )

    model = SimpleNamespace(
        is_generation=True,
        is_draft_worker=False,
        device="cuda",
        gpu_id=0,
        spec_algorithm=SimpleNamespace(is_speculative=lambda: False),
        _decode_cuda_graph_runner_cls=lambda: lambda mr: runtime.get(),
    )
    graph = SimpleNamespace(
        cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(backend="full"))
    )
    monkeypatch.setattr(setup, "get_model", lambda: SimpleNamespace(model_impl="auto"))
    monkeypatch.setattr(setup, "get_exec", lambda: SimpleNamespace(graph=graph))
    monkeypatch.setattr(setup, "is_maca", lambda: True, raising=False)
    monkeypatch.setattr(
        moe_utils,
        "get_moe_a2a_backend",
        lambda: SimpleNamespace(is_deepep=lambda: True),
        raising=False,
    )
    monkeypatch.setattr(setup, "check_cuda_graph_backend", lambda *_: False)
    monkeypatch.setattr(setup, "get_batch_sizes_to_capture", lambda *_: ([32], None))
    monkeypatch.setattr(setup.current_platform, "is_out_of_tree", lambda: False)
    monkeypatch.setattr(
        setup, "get_available_gpu_memory", Mock(side_effect=[14, 3, 3, 2])
    )
    torch.cuda.mem_get_info.side_effect = [(14 * GIB, 72 * GIB), (7 * GIB, 72 * GIB)]
    torch.cuda.memory_reserved.side_effect = [0, 0, GIB, 4 * GIB, 4 * GIB, 5 * GIB]
    with caplog.at_level(logging.INFO):
        target = setup.capture_decode_graph(model_runner=model)
        assert target.memory_usage_gb == 11
        assert (
            "DeepEP init=7.00 GiB, other torch reserved=3.00 GiB, residual=1.00 GiB"
            in caplog.text
        )
        caplog.clear()
        model.is_draft_worker = True
        draft = setup.capture_decode_graph(model_runner=model)
        assert draft.memory_usage_gb == 1
        assert (
            "DeepEP init=0.00 GiB, other torch reserved=1.00 GiB, residual=0.00 GiB"
            in caplog.text
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
