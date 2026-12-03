from contextlib import nullcontext
from types import SimpleNamespace
from weakref import WeakKeyDictionary

import pytest

from sglang.srt.layers.moe.token_dispatcher import deepep
from sglang.srt.model_executor.runner_backend import full_cuda_graph_backend as full
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class FakeBuffer:
    def __init__(self, events, name="buffer"):
        self.events = events
        self.name = name
        self.group = object()

    def clean_low_latency_buffer(self, *layout):
        self.events.append(("clean", self.name, layout))


@pytest.fixture
def runtime(monkeypatch):
    events = []
    capturing = [False]
    monkeypatch.setattr(
        deepep.DeepEPBuffer, "_low_latency_layouts", WeakKeyDictionary()
    )
    monkeypatch.setattr(deepep.DeepEPBuffer, "_low_latency_capture_stack", [])
    monkeypatch.setattr(
        deepep.torch.cuda, "is_current_stream_capturing", lambda: capturing[0]
    )
    monkeypatch.setattr(
        deepep.torch.cuda, "synchronize", lambda: events.append(("sync",))
    )
    monkeypatch.setattr(
        deepep.dist, "barrier", lambda **kw: events.append(("barrier", kw["group"]))
    )
    return events, capturing


@pytest.mark.parametrize(
    "changed", [(256, 5120, 128), (128, 5120, 384), (256, 4096, 384)]
)
def test_layout_change_fences_and_cleans_target(runtime, changed):
    events, _ = runtime
    buf = FakeBuffer(events)
    main = (256, 5120, 384)
    deepep.DeepEPBuffer.prepare_low_latency_buffer(buf, *main)
    events.clear()
    deepep.DeepEPBuffer.prepare_low_latency_buffer(buf, *main)
    assert events == []
    deepep.DeepEPBuffer.prepare_low_latency_buffer(buf, *changed)
    assert events == [
        ("sync",),
        ("barrier", buf.group),
        ("clean", "buffer", changed),
        ("sync",),
        ("barrier", buf.group),
    ]
    events.clear()
    deepep.DeepEPBuffer.prepare_low_latency_buffer(buf, *main)
    assert events[2] == ("clean", "buffer", main)


def test_layout_is_tracked_per_physical_buffer(runtime):
    events, _ = runtime
    a, b = FakeBuffer(events, "a"), FakeBuffer(events, "b")
    deepep.DeepEPBuffer.prepare_low_latency_buffer(a, 256, 5120, 384)
    deepep.DeepEPBuffer.prepare_low_latency_buffer(b, 256, 5120, 128)
    events.clear()
    deepep.DeepEPBuffer.prepare_low_latency_buffer(a, 256, 5120, 384)
    assert events == []


def test_capture_records_real_buffer_without_fences(runtime):
    events, capturing = runtime
    buf = FakeBuffer(events)
    layout = (256, 5120, 384)
    deepep.DeepEPBuffer.prepare_low_latency_buffer(buf, *layout)
    events.clear()
    capturing[0] = True
    with deepep.DeepEPBuffer.capture_low_latency_layouts() as captured:
        deepep.DeepEPBuffer.prepare_low_latency_buffer(buf, *layout)
    assert captured == {buf: layout}
    assert events == []
    assert deepep.DeepEPBuffer._low_latency_capture_stack == []


def test_unprepared_layout_cannot_clean_inside_capture(runtime):
    events, capturing = runtime
    capturing[0] = True
    with pytest.raises(RuntimeError, match="prepared before graph capture"):
        deepep.DeepEPBuffer.prepare_low_latency_buffer(
            FakeBuffer(events), 256, 5120, 128
        )
    assert events == []


def test_capture_collector_is_restored_on_failure(runtime):
    with pytest.raises(ValueError):
        with deepep.DeepEPBuffer.capture_low_latency_layouts():
            raise ValueError("capture failed")
    assert deepep.DeepEPBuffer._low_latency_capture_stack == []


def test_normal_dispatch_invalidates_layout(runtime, monkeypatch):
    events, _ = runtime
    buf = FakeBuffer(events)
    deepep.DeepEPBuffer.prepare_low_latency_buffer(buf, 256, 5120, 384)
    state = SimpleNamespace(
        buffer=buf, dispatch_mode=deepep.DeepEPDispatchMode.LOW_LATENCY
    )
    monkeypatch.setattr(deepep.DeepEPBuffer, "_state", classmethod(lambda cls: state))
    events.clear()
    deepep.DeepEPBuffer.set_dispatch_mode_as_normal()
    deepep.DeepEPBuffer.set_dispatch_mode_as_low_latency()
    assert events == []
    deepep.DeepEPBuffer.prepare_low_latency_buffer(buf, 256, 5120, 128)
    assert events[2] == ("clean", "buffer", (256, 5120, 128))


def test_graph_replay_uses_shape_recorded_layout(runtime, monkeypatch):
    events, _ = runtime
    buf = FakeBuffer(events)
    backend = object.__new__(full.FullCudaGraphBackend)
    backend._outputs = {"main": "main_output", "draft": "draft_output"}
    backend._graphs = {
        name: SimpleNamespace(replay=lambda n=name: events.append(("replay", n)))
        for name in ["main", "draft"]
    }
    backend._deepep_low_latency_layouts = {
        "main": ((buf, (256, 5120, 384)),),
        "draft": ((buf, (256, 5120, 128)),),
    }
    monkeypatch.setattr(full, "graph_pool_replay_scope", nullcontext)
    for name in ["main", "draft", "main"]:
        assert backend.replay(name, None) == name + "_output"
    assert [e for e in events if e[0] == "clean"] == [
        ("clean", "buffer", (256, 5120, 384)),
        ("clean", "buffer", (256, 5120, 128)),
        ("clean", "buffer", (256, 5120, 384)),
    ]
    assert [e for e in events if e[0] == "replay"] == [
        ("replay", "main"),
        ("replay", "draft"),
        ("replay", "main"),
    ]


def test_empty_graph_has_no_deepep_work(runtime, monkeypatch):
    events, _ = runtime
    backend = object.__new__(full.FullCudaGraphBackend)
    backend._outputs = {"plain": "output"}
    backend._graphs = {
        "plain": SimpleNamespace(replay=lambda: events.append(("plain",)))
    }
    backend._deepep_low_latency_layouts = {}
    monkeypatch.setattr(full, "graph_pool_replay_scope", nullcontext)
    assert backend.replay("plain", None) == "output"
    assert events == [("plain",)]
