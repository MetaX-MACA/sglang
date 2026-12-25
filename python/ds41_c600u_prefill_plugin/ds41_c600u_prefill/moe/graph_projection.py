"""Only active while the CP8 owner builds one local FFN graph.
Read native W13 column pieces directly and reassemble the 576 OUTPUTS.
Do not restore a 384x576x2560 weight and a 384x160x576 scale table.
Warm the exact request shape before capture. Binding, skip and launch are
checked as a transaction. Any miss leaves eager execution intact.
"""

import torch
from sglang.srt.flashmla_diag import PREFILL as _AUDIT
from .w13_stitch import stitch, group
from types import SimpleNamespace
from contextlib import contextmanager

cur = None
audited = set()


def supports_w2(rows):
    return 1 <= rows <= 1984


@contextmanager
def bind(m, b):
    global cur
    assert cur is None
    plan = getattr(m, "_prefill_w128", None)
    layout = choose(b)
    direct = (
        m.layer_id < 21
        and layout
        and hasattr(plan, "parts")
        and hasattr(plan, "local_tail")
    )
    if not direct and not (21 <= m.layer_id < 40 and supports_w2(b)):
        yield None
        return

    meta = SimpleNamespace(
        plan=plan if direct else None,
        n=b,
        armed=0,
        called=0,
        skipped=0,
        seen=False,
        next_m=0,
        tuned=0,
    )
    if direct:
        meta.g, meta.fold = layout
        if meta.g not in plan.tail_layouts:
            plan.tail_layouts[meta.g] = group(*plan.local_tail, meta.g)
        meta.local = plan.tail_layouts[meta.g]
    cur = meta
    try:
        yield meta
    finally:
        cur = None


def defer(plan):
    t = cur
    if (
        t is None
        or not t.armed
        or t.plan is not plan
        or not torch.cuda.is_current_stream_capturing()
    ):
        return False
    assert not t.skipped
    t.skipped = 1
    return True


def launch(
    gemm,
    a,
    b,
    out,
    scales,
    probs,
    ids,
    sorted_ids,
    exps,
    padded,
    mul,
    topk,
    config,
    filter_expert,
):
    t = cur
    if t is None:
        return False
    if b.shape == (384, 5120, 144):
        if supports_w2(t.n):
            return project(
                t,
                gemm,
                a,
                b,
                out,
                scales,
                probs,
                ids,
                sorted_ids,
                exps,
                padded,
                mul,
                topk,
                config,
                filter_expert,
            )
        return False
    if t.plan is None or b.shape != (384, 576, 2560):
        return False
    capture = torch.cuda.is_current_stream_capturing()
    if capture and not t.skipped:
        return False
    p = t.plan
    n = t.n
    scratch, sc, _ = p.workspace.plain_w13
    tile = config.get("BLOCK_SIZE_M")
    if not (
        topk == 6
        and not mul
        and a.shape == (n, 5120)
        and a.is_contiguous()
        and a.dtype == out.dtype == torch.bfloat16
        and ids.shape == (n, 6)
        and ids.dtype == torch.int32
        and ids.is_contiguous()
        and probs.shape == ids.shape
        and out.shape == (n * 6, 576)
        and out.is_contiguous()
        and tile in (16, 64)
        and b.data_ptr() == scratch.data_ptr()
        and scales.data_ptr() == sc.data_ptr()
    ):
        if _AUDIT and not t.seen:
            t.seen = True
            k = (tile, topk, mul)
            if k not in audited:
                audited.add(k)
                print(
                    "W13_PIECE_BYPASS",
                    k,
                    a.shape,
                    ids.shape,
                    ids.dtype,
                    out.shape,
                    filter_expert,
                    b.data_ptr() == scratch.data_ptr(),
                    scales.data_ptr() == sc.data_ptr(),
                    flush=True,
                )
        return False
    main, main_sc = p.parts[1:3]
    tail, tail_sc = t.local
    h = out.new_empty((n * 6, 512))
    z = out.new_empty((n * 6, t.g * 64))
    key = "GROUPWISE32_GEMM_FP4BF16_TN_" + (
        "16X256X256" if tile == 16 else "64X128X256"
    )
    if not capture:

        def tile_ok(w, y):
            return (
                gemm.get_kernel_m(
                    a,
                    w.view(torch.quint4x2),
                    y,
                    len(w),
                    n,
                    w.shape[1],
                    5120,
                    6,
                    is_blockwise=True,
                    group_size=32,
                    is_scale_ue8m0=True,
                    is_b_e2m1fp4x2=True,
                    mul_weight=False,
                    is_scale_b_1d=True,
                    kernel_key=key,
                )
                == tile
            )

        if not (tile_ok(main, h) and tile_ok(tail, z)):
            return False
        t.armed += 1
    else:
        t.called += 1

    def run(w, s, v, grid):
        order, expert, valid = grid
        gemm(
            n,
            w.shape[1],
            5120,
            len(w),
            order.shape[0],
            6,
            a,
            w.view(torch.quint4x2),
            v,
            None,
            s,
            None,
            probs,
            order,
            expert,
            valid,
            False,
            is_blockwise=True,
            group_size=32,
            use_fp8=True,
            is_scale_a_1d=True,
            is_scale_b_1d=True,
            scale_b_layout="n-major",
            is_scale_ue8m0=True,
            is_b_e2m1fp4x2=True,
            filter_expert=filter_expert,
            kernel_key=key,
        )

    grid = (sorted_ids, exps, padded)
    run(main, main_sc, h, grid)
    if t.g == 1:
        tail_grid = grid
    elif t.fold:
        from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
            moe_align_block_size,
        )

        tail_grid = moe_align_block_size(ids // t.g, tile, 384 // t.g)
    else:
        tail_grid = sorted_ids, exps // t.g, padded
    run(tail, tail_sc, z, tail_grid)
    stitch(h, z, ids, out, t.g)
    return True


def choose(b):
    # Early CP gathers have 64-row alignment. The original GEMM switches
    # to an M=64 tile between 1984 and 2048 aligned rows. Its
    # short M=16 kernel benefits from filling partial tail tiles together.
    if 0 < b < 8:
        return (1, False)
    if not (64 <= b <= 2496 and b % 64 == 0):
        return None
    return (4, True) if b < 2048 else (1, False)


def project(
    t, gemm, a, b, out, s, prob, ids, order, exp, pad, mul, topk, config, filter_expert
):
    # W2 consumes 288 BF16 inputs, produces 5120 for each (token,expert).
    # Keep the direct M=16 layout for tiny requests. Once enough rows are
    # available, realign the same routed IDs to M=64 and compute all 288 columns in one K tile.
    n = t.n
    cap = torch.cuda.is_current_stream_capturing()
    if not (
        config.get("BLOCK_SIZE_M") in (16, 128)
        and mul
        and topk == 1
        and a.shape == (6 * n, 288)
        and out.shape == (6 * n, 5120)
        and a.dtype == out.dtype == torch.bfloat16
        and s.shape == (384, 9, 5120)
        and ids.shape == prob.shape == (n, 6)
        and ids.dtype == torch.int32
        and all(x.is_contiguous() for x in (ids, a, b, s, out, prob))
    ):
        desc = (config.get("BLOCK_SIZE_M"), topk, mul, a.shape[-1], b.shape, s.shape)
        if _AUDIT and not cap and desc not in audited:
            audited.add(desc)
            print(
                "W2_PIECE_BYPASS",
                desc,
                n,
                ids.shape,
                prob.shape,
                out.shape,
                [u.is_contiguous() for u in (ids, a, b, s, out, prob)],
                flush=True,
            )
        return False
    tile = 16 if n < 96 else 64
    key = "GROUPWISE32_GEMM_FP4BF16_TN_" + (
        "16X256X256" if tile == 16 else "64X128X384_LOOPN"
    )
    if not cap:
        current = gemm.get_kernel_m(
            a,
            b.view(torch.quint4x2),
            out,
            len(b),
            len(a),
            5120,
            288,
            1,
            is_blockwise=True,
            group_size=32,
            is_scale_ue8m0=True,
            is_b_e2m1fp4x2=True,
            mul_weight=True,
            is_scale_b_1d=True,
            kernel_key=key,
        )
        if current != tile:
            return False
        t.next_m = tile
    else:
        if t.next_m != tile:
            return False
        t.tuned = tile
    if tile != config.get("BLOCK_SIZE_M"):
        from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
            moe_align_block_size,
        )

        order, exp, pad = moe_align_block_size(ids, tile, 384)
    if config.get("BLOCK_SIZE_M") == 128:
        return False

    gemm(
        len(a),
        5120,
        288,
        len(b),
        order.numel(),
        1,
        a,
        b.view(torch.quint4x2),
        out,
        None,
        s,
        None,
        prob,
        order,
        exp,
        pad,
        True,
        is_blockwise=True,
        group_size=32,
        use_fp8=True,
        is_scale_a_1d=True,
        is_scale_b_1d=True,
        scale_b_layout="n-major",
        is_scale_ue8m0=True,
        is_b_e2m1fp4x2=True,
        filter_expert=filter_expert,
        kernel_key=key,
    )
    return True
