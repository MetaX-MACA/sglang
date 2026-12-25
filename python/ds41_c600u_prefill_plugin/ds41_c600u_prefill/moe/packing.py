"""CP8 experiment for immutable weights. Keep one extra 64-column tail per layer."""

import torch
import triton
import triton.language as tl
from .exchange import prepare
from . import service


@triton.jit
def _weight_tiles(full, head, tail, JOIN: tl.constexpr, BLOCK: tl.constexpr):
    # One 288 x 2560 byte half contains 160 main and 20 tail tiles of 4096 bytes.
    pid = tl.program_id(0)
    row = pid // 180
    col = pid % 180
    lane = tl.arange(0, BLOCK)
    x = full + pid * BLOCK + lane
    if col < 160:
        y = head + (row * 160 + col) * BLOCK + lane
        if JOIN:
            tl.store(x, tl.load(y))
        else:
            tl.store(y, tl.load(x))
    else:
        z = tail + (row * 20 + col - 160) * BLOCK + lane
        if JOIN:
            tl.store(x, tl.load(z))
        else:
            tl.store(z, tl.load(x))


@triton.jit
def _move(full, head, tail, JOIN: tl.constexpr, BLOCK: tl.constexpr):
    # Each half contains 72 int32 words: 64 main and 8 tail.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = i // 72
    j = i % 72
    main = j < 64
    a = row * 64 + j
    b = row * 8 + j - 64
    if JOIN:
        v = tl.load(head + a, main, 0)
        w = tl.load(tail + b, ~main, 0)
        tl.store(full + i, tl.where(main, v, w))
    else:
        v = tl.load(full + i)
        tl.store(head + a, v, main)
        tl.store(tail + b, v, ~main)


def _move_bytes(full, head, tail, dim, join):
    assert full.is_contiguous() and head.is_contiguous() and tail.is_contiguous()
    assert full.numel() % 1024 == 0 and full.size(dim) == 576
    assert full.element_size() == head.element_size() == tail.element_size() == 1
    args = [t.view(torch.int32) for t in (full, head, tail)]
    grid = (full.numel() // 4096,)
    if dim == 1:
        assert full.shape == (384, 576, 2560)
        _weight_tiles[grid](*args, join, 1024)
    else:
        assert full.shape == (384, 160, 576)
        _move[grid](*args, join, 1024)


def _split(t, dim):
    shape = list(t.shape)
    shape[dim] = 512
    main = t.new_empty(shape)
    shape[dim] = 64
    tail = t.new_empty(shape)
    _move_bytes(t, main, tail, dim, False)
    return main, tail


def _unpack(head, tail, dim):
    shape = list(head.shape)
    shape[dim] = 576
    full = head.new_empty(shape)
    _move_bytes(full, head, tail, dim, True)
    return full


def _store(head, tail, target):
    assert head.numel() + tail.numel() == target.numel()
    left, right = target.flatten().split([head.numel(), tail.numel()])
    left, right = left.view_as(head), right.view_as(tail)
    left.copy_(head)
    right.copy_(tail)
    return left, right


def install(layer, tp):
    ex = layer.mlp.experts
    plan = service.prepare_layer(layer.mlp, tp)
    sw = service.workspace(tp, layer.mlp.gate.weight, plan.s2)
    w, s = ex.w13_weight, plan.s13
    assert w.is_contiguous() and s.is_contiguous()
    assert s.data_ptr() == ex.w13_weight_scale_inv.data_ptr()
    assert not hasattr(plan, "parts")
    if hasattr(plan, "exchanged_tail"):
        mapping, edge, scales = plan.exchanged_tail
        assert w.data_ptr() == plan.w13_ptr
        head, local = _split(w, 1)
        head_scales, local_scales = _split(s, 2)
        del plan.exchanged_tail
    else:
        dummy = w.new_empty(1, dtype=torch.int32)
        _, parts = prepare(layer, tp, sw, plan, dummy)
        mapping, head, head_scales, edge, scales = parts
        plan.w13_ptr = w.data_ptr()
        cols = torch.arange(64, device=w.device)
        cols = cols + 256 + (cols // 32) * 256
        local = w.index_select(1, cols)
        local_scales = s.index_select(2, cols)
    # The incoming native tails belong to this rank. Save before overwriting.
    plan.local_tail = local, local_scales
    a, b = _store(head, edge, w)
    c, d = _store(head_scales, scales, s)
    plan.parts = mapping, a, c, b, d
    plan.workspace = sw
    plan.cp8_allocation = object()
    plan.tail_layouts = {}
    return plan


def restore(layer, tp):
    plan = service.prepare_layer(layer.mlp, tp)
    mapping, a, c, b, d = plan.parts
    w = layer.mlp.experts.w13_weight
    assert w.data_ptr() == plan.w13_ptr
    # b,d alias the backing weights. Clone before reconstructing in-place.
    plan.exchanged_tail = mapping, b.clone(), d.clone()
    ew, es = plan.local_tail
    w.copy_(_unpack(a, ew, 1))
    plan.s13.copy_(_unpack(c, es, 2))
    del plan.parts, plan.local_tail, plan.tail_layouts


def native_once(mlp, *args, **kwargs):
    """Only in serial, eager CP8 Prefill. Never rebind the persistent packed storage."""
    plan = mlp._prefill_w128
    _, head, scales, _, _ = plan.parts
    ew, es = plan.local_tail
    ex = mlp.experts
    assert ex.w13_weight.data_ptr() == plan.w13_ptr
    sw = plan.workspace
    stream = torch.cuda.current_stream().cuda_stream
    if not hasattr(sw, "plain_w13"):
        sw.plain_w13 = (
            torch.empty_like(ex.w13_weight),
            torch.empty_like(plan.s13),
            stream,
        )
    native, raw_scale, owner = sw.plain_w13
    if owner != stream:
        from . import local_replay

        if (
            not torch.cuda.is_current_stream_capturing()
            or owner != local_replay.capturing_for
        ):
            raise RuntimeError(
                "W13 scratch requires serial execution on one compute stream"
            )
    from . import graph_projection

    if not graph_projection.defer(plan):
        _move_bytes(native, head, ew, 1, True)
        _move_bytes(raw_scale, scales, es, 2, True)
    scale = raw_scale.view(ex.w13_weight_scale_inv.dtype)
    assert scale.shape == ex.w13_weight_scale_inv.shape
    overrides = {"experts.w13_weight": native, "experts.w13_weight_scale_inv": scale}
    return torch.func.functional_call(mlp, overrides, args, kwargs, tie_weights=False)
