"""Initialize the private FlashMLA routes before memory profiling and admission.
The two lengths exercise Triton's aligned/unaligned integer specializations.
Everything uses private tensors. No stream synchronization in the request path.
"""

import time


def prewarm(runner=None):
    if runner is not None:
        from sglang.srt.runtime_context import get_parallel, get_disagg

        if (
            runner.is_draft_worker
            or get_parallel().tp_size != 8
            or get_disagg().disaggregation_mode != "prefill"
        ):
            return
    started = time.perf_counter()
    import torch
    from . import p22_pack, p22_padded, p_bridge, p_window

    dev = torch.cuda.current_device()
    if "C600-U" not in torch.cuda.get_device_name(dev):
        return
    dt = torch.bfloat16
    d = torch.device("cuda", dev)

    def run():
        from .p65_capacity import wide_image

        for kind in ("window", "b3c3d12", "b4c0d8", "b6c5d8"):
            wide_image(dev, kind)

        stats = torch.zeros(2, dtype=torch.int32, device=d)
        bad, repairs = stats[:1], stats[1:]
        calls = 0
        # No model parameters, KV pages, random number generators or streams shared with requests.
        for n in (384, 387):
            q = torch.zeros((n, 64, 512), dtype=dt, device=d)
            sink = torch.zeros((64,), dtype=torch.float32, device=d)
            for size in (656, 659):
                v = torch.zeros((size, 1, 512), dtype=dt, device=d)
                for pitch in (128, 640):
                    idx = (
                        torch.arange(pitch, dtype=torch.int32, device=d)
                        .view(1, 1, -1)
                        .repeat(n, 1, 1)
                    )
                    l = torch.full((n,), pitch, dtype=torch.int32, device=d)
                    clean, count = p_bridge.prepare(idx, l, n, size, bad)
                    if pitch == 640:
                        tab = p22_pack.create(q.device)
                        for j, skip in enumerate((0, 64, 128)):
                            for bit in (0, 1):
                                l[-1:] = 623 if bit else 640
                                i, t, flag = p22_pack.pack(
                                    idx, l, n, size, bad, tab, 2 * j + bit, skip
                                )
                                kind = "split" if skip else "select"
                                ans = p22_padded.Plan(dev, n, pitch, kind, skip).run(
                                    q, v, i, sink, t, repairs, flag, n + 3
                                )
                                assert (
                                    flag.item() == bit
                                    and torch.count_nonzero(ans).item() == 0
                                )
                                calls += 1
                    if size == 656:
                        names = (
                            ["b4c0d8", "b3c3d12", "b6c5d8"]
                            if pitch == 640
                            else ["window"]
                        )
                        for key in names:
                            y = p22_padded.Plan(dev, n, pitch, key).run(
                                q, v, clean, sink, count, repairs, None
                            )
                            assert torch.count_nonzero(y).item() == 0
                            calls += 1
                    if pitch == 128:
                        clean, count = p_window.prepare(idx, l, n, size, bad)
                        z = p_window.op(q, v, clean, sink, count, "p13")()
                        assert torch.count_nonzero(z).item() == 0
                        calls += 1
        assert stats.tolist() == [0, 0]
        return calls

    with torch.inference_mode():
        count = run()
    torch.cuda.synchronize()
    print(
        "P_PREFILL_PRELOADED",
        dev,
        count,
        "ms",
        round((time.perf_counter() - started) * 1000, 2),
        flush=True,
    )
