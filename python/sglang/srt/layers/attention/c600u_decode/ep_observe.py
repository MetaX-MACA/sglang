"""Observe the EP16 persistent status in the owner process, outside graph capture.
The device control error is sticky. Never clear it. A single nonzero status
invalidates that service and stops the worker, irrespective of timing.
"""

from sglang.srt.flashmla_diag import EP as _EP_ENABLED
import torch, os, json, time, collections
from pathlib import Path

run = Path(os.environ.get("AB_RUN", ".")) if _EP_ENABLED else None
post = run / "MOE_CHECK" if _EP_ENABLED else None
step = 0
prev = None
stack = None
output = None
history = collections.deque(maxlen=36) if _EP_ENABLED else None
signals = set() if _EP_ENABLED else None


def guard(runner, batch):
    global step, prev, stack, output
    if not _EP_ENABLED or runner.model_runner.is_draft_worker:
        return
    from sglang.srt.layers.moe.c600u_ep16 import runtime

    obj = runtime._runtime
    if obj is None:
        return
    step += 1
    now = time.monotonic()
    gap = now - prev if prev is not None else 0
    prev = now
    size = int(runner._replay_graph_key.size)
    raw = int(batch.batch_size)
    history.append((step, size, raw, round(gap, 4)))
    if stack is None:
        stack = {}
        for band in obj.bands.values():
            a = band.arena
            loc = a.work.data_ptr()
            if loc in stack:
                continue
            assert a.error_offset % 4 == 0 and a.error_offset + 4 <= a.work.numel()
            raw32 = a.work.view(torch.int32)
            stack[loc] = (a, [raw32[a.error_offset // 4], raw32[0], raw32[a.grid - 1]])
        assert len(stack) >= 1
        output = run / ("ep_%02d.jsonl" % obj.rank)
    forced = post.exists()
    if step > 4 and step % 96 and gap < 2 and size in signals and not forced:
        return
    signals.add(size)
    state = (
        torch.stack([cell for a, views in stack.values() for cell in views])
        .view(-1, 3)
        .cpu()
        .tolist()
    )
    bad = any(t[0] != 0 for t in state)
    entry = dict(
        rank=obj.rank,
        step=step,
        clock=time.time(),
        graph=size,
        bs=raw,
        after=forced,
        gap=gap,
        capacities=[a.shape.max_tokens for a, _ in stack.values()],
        state=state,
    )
    if bad or gap > 5 or step <= 2:
        entry["recent"] = list(history)
    with open(output, "a") as f:
        f.write(json.dumps(entry, separators=(",", ":")) + "\n")
    if bad:
        print("AB_EP_FAILURE " + json.dumps(entry), flush=True)
        for (a, l), values in zip(stack.values(), state):
            if values[0] != 0:
                try:
                    a.report_failure_state()
                except Exception as e:
                    print("AB_EP_DIAG " + str(e), flush=True)
        raise RuntimeError(
            "EP16 device error on rank " + str(obj.rank) + ": " + str(state)
        )
    if step == 1:
        print("AB_EP_GUARD " + json.dumps(entry), flush=True)
