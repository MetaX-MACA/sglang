"""CP8 rank-local routing for mixed EXTEND batches, using the existing CP row order."""

import torch


def gate_window(rows):
    # On this C600U mcBLAS build the original global-M gate changes reduction
    # algorithm for small problems and briefly switches back around M=4704.
    if rows < 128 or 4672 <= 8 * rows <= 4736:
        return 8 * rows
    return max(1024, ((rows + 63) // 64) * 64)


def rank_gate(gate, local, gathered, rank):
    rows = local.shape[0]
    width = gate_window(rows)
    if width == rows:
        return gate(local)
    # CP already gathered rank-major contiguous rows. A real neighboring row
    # can fill a GEMM tile: no output from a neighbor enters this rank's Top-K.
    start = rank * rows
    offset = min(start, gathered.shape[0] - width)
    return gate(gathered.narrow(0, offset, width)).narrow(0, start - offset, rows)


def begin(layer, local, gathered, ids, tp, *, overlap=None):
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from .route_kernel import exact

    rows = local.shape[0]
    if rows <= 320 or 4672 <= 8 * rows <= 4736:
        from .compact_topk import run

        logits = layer.mlp.gate(gathered)
        data = torch.empty((2, len(ids), 6), dtype=torch.int32, device=local.device)
        weights, experts = data[0].view(torch.float32), data[1]
        run(layer.mlp, logits, ids, weights, experts)
        return None, StandardTopKOutput(weights, experts, logits.new_empty((0, 384)))
    logits = rank_gate(layer.mlp.gate, local, gathered, tp.rank_in_group)
    tokens = ids.narrow(0, tp.rank_in_group * rows, rows)
    packet, _, _ = exact(layer.mlp, logits, tokens, packed=True)
    result = packet.new_empty((gathered.shape[0], packet.shape[1]))
    if overlap is None:
        tp.all_gather_into_tensor(result, packet)
    else:
        # Retain both tensors on main until after the rendezvous. Only the
        # packed AllGather executes on the side stream, never a W128 kernel.
        stream, compute = overlap
        main = torch.cuda.current_stream()
        stream.wait_stream(main)
        with torch.cuda.stream(stream):
            tp.all_gather_into_tensor(result, packet)
        shared = compute()
        main.wait_stream(stream)
    return shared if overlap is not None else None, StandardTopKOutput(
        result[:, :6].contiguous().view(torch.float32),
        result[:, 6:].contiguous(),
        logits[:0],
    )
