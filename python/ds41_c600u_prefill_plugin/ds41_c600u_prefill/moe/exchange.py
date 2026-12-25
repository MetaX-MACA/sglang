"""CP8 W128 experts with explicit all-to-all of activated tail columns."""

import torch, triton
from ds41_c600u_prefill.moe import service, batched_route
from ds41_c600u_prefill.moe.route_kernel import exact


def finish(box, routes, sh, codes, block, out):
    # One input collective on the main stream has already rendezvoused all
    # ranks after their previous consume. Keep the post-publication fence.
    stream = torch.cuda.current_stream().cuda_stream
    ret = box.dll.publish_fp4_moe(
        routes.data_ptr(),
        sh.data_ptr(),
        box.ptrs.data_ptr(),
        box.tp.rank_in_group,
        out.numel(),
        2,
        stream,
    )
    if ret:
        raise RuntimeError(("publish", ret))
    box.fence()
    ret = box.dll.ordered_read(
        box.g.data_ptr(),
        codes.data_ptr(),
        out.data_ptr(),
        out.numel(),
        block,
        int(block == 0),
        stream,
    )
    if ret:
        raise RuntimeError(("consume", ret))
    return out


def run(layer, x, ids, tp, batch, mode):
    assert mode == "exchange"
    rows = len(x)
    assert (
        328 <= rows <= service.MAX_ROWS
        and rows % 8 == 0
        and not 4672 <= 8 * rows <= 4736
    )
    plan = service.prepare_layer(layer.mlp, tp)
    sw = tp._prefill_w128
    codes, block, _ = sw.orders[rows]
    rank = tp.rank_in_group
    side = sw.comm
    main = torch.cuda.current_stream()
    width = batched_route.gate_window(rows)
    local = x
    if width != rows:
        local = x.new_empty((width, 5120))
        local[:rows].copy_(x)
        local[rows:].zero_()
    logits = layer.mlp.gate(local)[:rows]
    packet, _, _ = exact(
        layer.mlp, logits, ids.narrow(0, rank * rows, rows), packed=True
    )
    data = packet.new_empty((8 * rows, 12))
    tp.all_gather_into_tensor(data, packet)
    # Both streams must share the same CP buffer lifetime across iterations.
    # The S1 DP scratch length may already be a shard. As in v1's
    # attn_cp_interleave_gather, size the CP result from the actual input.
    from sglang.srt.layers.cp.interleave import (
        is_allocation_symmetric,
        use_symmetric_memory,
    )

    with use_symmetric_memory(tp, disabled=not is_allocation_symmetric()):
        g = x.new_empty((tp.world_size * rows, x.shape[1]))
    layout = sw.deliver
    mapping = plan.parts[0]
    # Allocate on the final consumer stream to allow reuse by the next layer.
    # The side stream waits here and project_experts joins it before finish.
    sh = torch.empty_like(g)
    side.wait_stream(main)
    with torch.cuda.stream(side):
        tp.all_gather_into_tensor(g, x)
        import deep_gemm
        from .quant512 import activate_quant

        ready = torch.cuda.Event()
        ready.record(side)
        q, scale = activate_quant(service.w128.project(g, plan.up, plan.su))
        deep_gemm.fp8_gemm_nt((q, scale), plan.padded, sh, recipe=(1, 128, 128))
    sc = data[:, :6].contiguous().view(torch.float32)
    ei = data[:, 6:].contiguous()
    if len(x) >= 512:
        service.effective_scales[(triton.cdiv(plan.s2.numel(), 4096),)](
            plan.s2, sw.scale_work, plan.s2.numel(), 4096
        )
        _w2sc = sw.scale_work
    else:
        _w2sc = plan.s2
    if len(x) < 512:
        from .short_layout import pack

        pack(layout, ei, rank, mapping)
        down_grid = layout.short_all
        down_key = layout.down_key
    else:
        layout.build(ei, rank, mapping)
        down_grid = layout.native
        down_key = "64X128X384_LOOPN"
    main.wait_event(ready)
    output = x.new_empty((48 * rows, 5120))
    ex = layer.mlp.experts
    act = project_experts(sw, plan, tp, g, sc, ei, output)
    service.launch(
        sw.gemm, act, ex.w2_weight, output, _w2sc, sc, down_grid, 1, down_key, True
    )
    routes = output.view(len(g), 6, 5120)
    return finish(sw.mailbox, routes, sh, codes, block, torch.empty_like(x))


import torch.distributed as dist


def pack_weights(w, s, tp, group, order):
    # Same number of FP4 bytes and scale codes per rank after repacking.
    cols = torch.cat((torch.arange(256), torch.arange(288, 544))).cuda()
    edge = torch.cat((torch.arange(256, 288), torch.arange(544, 576))).cuda()
    pref, ps = w.index_select(1, cols), s.index_select(2, cols)
    rank = tp.rank_in_group
    local = rank % group

    def exchange(a, dim):
        # Each rank sends only the expert subset needed by its three partners.
        packets = [a[order[i::group]].contiguous() for i in range(group)]
        tx = torch.stack(packets)
        rx = torch.empty_like(tx)
        quota = a.numel() // group
        sizes = [quota if j // group == rank // group else 0 for j in range(8)]
        dist.all_to_all_single(
            rx.flatten(), tx.flatten(), sizes, sizes, group=tp.device_group
        )
        return torch.cat(list(rx.unbind(0)), dim=dim)

    tail = exchange(w.index_select(1, edge), 1)
    ts = exchange(s.index_select(2, edge), 2)
    assert (
        pref.numel() + tail.numel() == w.numel()
        and ps.numel() + ts.numel() == s.numel()
    )
    return pref, ps, tail, ts


def prepare(layer, tp, sw, plan, ids):
    from .mapped import StableLayout

    if not hasattr(sw, "deliver"):
        from pathlib import Path
        import ctypes

        sw.pair = ctypes.CDLL(
            str(Path(__file__).with_name("libdeliver.so"))
        ).act_exchange
        sw.pair.argtypes = (
            [ctypes.c_int]
            + [ctypes.c_void_p] * 5
            + [ctypes.c_int] * 2
            + [ctypes.c_void_p]
        )
        sw.deliver = StableLayout(ids.new_empty((service.MAX_ROWS * 8, 6)), 4)
    assert 0 <= layer.mlp.layer_id < 21
    if not hasattr(plan, "parts"):
        from pathlib import Path
        import json

        table = json.loads(Path(__file__).with_name("map4.json").read_bytes())[
            layer.mlp.layer_id
        ]
        order = [e for group in zip(*table) for e in group]
        assert sorted(order) == list(range(384))
        order = torch.tensor(order, device=ids.device)
        mapping = torch.argsort(order).int()
        ex = layer.mlp.experts
        plan.parts = (mapping, *pack_weights(ex.w13_weight, plan.s13, tp, 4, order))
    return sw.deliver, plan.parts


def project_experts(sw, plan, tp, g, sc, ei, output):
    side = sw.comm
    main = torch.cuda.current_stream()
    count = ei.numel()
    rank = tp.rank_in_group
    layout = sw.deliver
    mapping, pref, ps, wt, ts = plan.parts
    prefix = output.flatten()[: count * 512].view(count, 512)
    tail = output.flatten()[count * 512 : count * 768].view(count, 256)
    tx = output.flatten()[count * 768 : count * 896].view(4, count, 32)
    rx = output.flatten()[count * 896 : count * 1024].view(4, count, 32)
    act = g.new_empty((count, 288))

    def work(part, v, dest):
        ret = sw.pair(
            part,
            v.data_ptr(),
            rx.data_ptr(),
            dest.data_ptr(),
            ei.data_ptr(),
            mapping.data_ptr(),
            count,
            rank,
            main.cuda_stream,
        )
        if ret:
            raise RuntimeError(("exchange", ret))

    if count // 48 < 512:
        service.launch(
            sw.gemm, g, wt, tail, ts, sc, layout.short_mine, 6, layout.up_key, False
        )
    else:
        for m in (128, 16):
            service.launch(
                sw.gemm, g, wt, tail, ts, sc, layout.mine[m], 6, f"{m}X256X256", False
            )
    work(0, tail, tx)
    side.wait_stream(main)
    with torch.cuda.stream(side):
        sizes = [32 * count if k // 4 == rank // 4 else 0 for k in range(8)]
        dist.all_to_all_single(
            rx.flatten(), tx.flatten(), sizes, sizes, group=tp.device_group
        )
    if count // 48 < 512:
        service.launch(
            sw.gemm, g, pref, prefix, ps, sc, layout.short_all, 6, layout.up_key, False
        )
    else:
        for m in (128, 16):
            service.launch(
                sw.gemm,
                g,
                pref,
                prefix,
                ps,
                sc,
                layout.full[m],
                6,
                f"{m}X256X256",
                False,
            )
    main.wait_stream(side)
    work(1, prefix, act)
    return act


# run() resolves finish at call time. Preserve the S1 pre-publish rendezvous.
import os as _os

if _os.environ.get("DS41_PREFILL_MX_RELAY", "0") == "1":

    def finish(box, routes, sh, codes, block, out):
        return box.finish(routes, sh, codes, block, out)
