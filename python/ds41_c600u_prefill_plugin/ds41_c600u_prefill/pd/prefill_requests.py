"""CP8 Prefill request coalescing and startup request lengths."""

from sglang.srt import flashmla_diag as _diag
import os
import time

import zmq

join_ms = int(os.environ.get("DS41_CP8_IDLE_JOIN_MS", "5"))
gap_ms = int(os.environ.get("DS41_CP8_BURST_GAP_MS", "2"))
if not 0 <= join_ms <= 15:
    raise ValueError("DS41_CP8_IDLE_JOIN_MS must be in [0,15]")
if not 0 <= gap_ms <= 5:
    raise ValueError("DS41_CP8_BURST_GAP_MS must be in [0,5]")
_IDLE_AUDITED = set()


def join_requests(rcv, pending):
    from sglang.srt.managers.io_struct import TokenizedGenerateReqInput, sock_recv
    from sglang.srt.runtime_context import get_disagg, get_parallel, get_schedule

    first, gap = join_ms, gap_ms
    if (
        not pending
        or rcv.get_last_batch() is not None
        or rcv.recv_limit_reached(len(pending))
        or rcv.scripted_scheduler_hook is not None
        or rcv.input_blocker is not None
        or not isinstance(rcv.recv_from_tokenizer, zmq.Socket)
        or get_disagg().disaggregation_mode != "prefill"
    ):
        return
    par = get_parallel()
    if (
        par.pp_size != 1
        or par.attn_cp_size != 8
        or par.tp_size != 8
        or par.attn_tp_rank != 0
        or par.attn_cp_rank != 0
        or par.attn_dp_size != 1
        or par.dp_size != 1
    ):
        return
    sch = get_schedule()
    limit = getattr(sch, "max_running_requests", None) or 32
    budget = sch.chunked_prefill_size
    if not budget or budget <= 0 or len(pending) >= limit:
        return

    def size(z):
        if (
            not isinstance(z, TokenizedGenerateReqInput)
            or z.input_ids is None
            or getattr(z, "priority", None) is not None
            or getattr(z, "mm_inputs", None) is not None
        ):
            return budget
        return len(z.input_ids)

    total = sum(map(size, pending))
    if total >= budget:
        return
    # Use one nonrenewable time budget. A control request can end the wait early.
    # Drain in socket order within the same time and admission budget.
    start = time.monotonic_ns()
    hard = start + (12 if first <= 5 else min(48, first * 3)) * 1_000_000
    end = start + (gap if gap and len(pending) > 1 else first) * 1_000_000
    count = len(pending)
    sock = rcv.recv_from_tokenizer
    ctrl = rcv.recv_from_rpc
    io = zmq.Poller()
    io.register(sock, zmq.POLLIN)
    if isinstance(ctrl, zmq.Socket):
        io.register(ctrl, zmq.POLLIN)
    while (
        len(pending) < limit
        and total < budget
        and not rcv.recv_limit_reached(len(pending))
    ):
        rest = end - time.monotonic_ns()
        if rest <= 0:
            break
        try:
            seen = dict(io.poll(max(0, (rest + 500000) // 1_000_000)))
            if ctrl in seen or sock not in seen:
                break
            one = sock_recv(sock, zmq.NOBLOCK)
        except zmq.Again:
            break
        except zmq.ZMQError as e:
            import errno

            if e.errno == errno.EINTR:
                break
            raise
        pending.append(one)
        total += size(one)
        if gap:
            end = min(hard, time.monotonic_ns() + gap * 1_000_000)
    more = len(pending) > count
    if more not in _IDLE_AUDITED and _diag.PREFILL:
        _IDLE_AUDITED.add(more)
        print(
            "AB_IDLE_JOIN",
            first,
            gap,
            count,
            len(pending),
            total,
            (time.monotonic_ns() - start) // 1000,
            flush=True,
        )


def warmup_lengths(chunk, context_len):
    # The first two lengths pack W13 and exercise the local FFN path.
    if chunk not in (4096, 8192, 16384, 32768, 49152):
        return ()
    sizes = dict.fromkeys((4096, 1024, 2051, chunk, 2 * chunk))
    # The first continuation after a complete chunk exercises different
    # mHC, Engram and MoE kernels from a short prompt with no history.
    if os.environ.get("DS41_CP8_WARM_FRAGMENTS") == "1":
        from sglang.srt.layers.attention.deepseek_v4_backend import SWA_WINDOW

        sizes.update(dict.fromkeys((chunk + 1, chunk + SWA_WINDOW)))
    return tuple(n for n in sizes if not context_len or n < context_len)
