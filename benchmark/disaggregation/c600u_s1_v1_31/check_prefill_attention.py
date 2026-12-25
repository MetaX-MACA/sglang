"""C600U CP8 FlashMLA reader check against sampled FP32 attention.

Run with a single allocated device and the freshly built Prefill wheel.
The large case checks one reader address bound, not end-to-end context support.
"""

import torch

from ds41_c600u_prefill.attn.flashmla import p22_pack, p65_capacity, p_bridge, p_window


@torch.inference_mode()
def trial(n, pitch, kind, nk, skip=0, partial=False, padded=0):
    torch.manual_seed(1214 + n)
    dev = torch.device("cuda", torch.cuda.current_device())
    rows = n + padded
    q = torch.randn(rows, 64, 512, device=dev, dtype=torch.bfloat16) * 0.5
    v = torch.randn(nk, 1, 512, device=dev, dtype=torch.bfloat16) * 0.25
    sink = torch.linspace(-2.0, 4.0, 64, device=dev, dtype=torch.float32)
    ii = torch.arange(rows, device=dev, dtype=torch.int32)
    jj = torch.arange(pitch, device=dev, dtype=torch.int32)
    # Start from the end of the KV buffer, including offsets above 1 Mi rows.
    idx = (nk - 1 - (ii[:, None] * 33 + jj[None]) % nk)[:, None, :].contiguous()
    lengths = torch.full((rows,), pitch, dtype=torch.int32, device=dev)
    if partial:
        lengths[::3] -= 17
        lengths[-1 - padded] = 13
    if skip:
        lengths[:skip] = 1 + ii[:skip] * 7 % pitch
    if padded:
        lengths[n:] = 0
    idx.masked_fill_(jj[None, None, :] >= lengths[:, None, None], -1)
    assert p65_capacity.supported(q, v, idx, lengths, sink, 512**-0.5, 512, n)

    checks = torch.zeros(2, device=dev, dtype=torch.int32)
    bad, repairs = checks[:1], checks[1:]
    flag = None
    if kind in ("split", "select"):
        table = p22_pack.create(dev)
        clean, counts, flag = p22_pack.pack(idx, lengths, n, nk, bad, table, 2, skip)
    elif kind == "swa":
        # A reversed or wrapped SWA map must be rejected on device.
        invalid = torch.zeros_like(bad)
        p_window.prepare(idx, lengths, n, nk, invalid)
        assert int(invalid[0]) == 1
        start = ii * 8 % (nk - pitch + 1)
        idx = (start[:, None] + jj[None])[:, None, :].contiguous()
        clean, counts = p_window.prepare(idx, lengths, n, nk, bad)
    else:
        clean, counts = p_bridge.prepare(idx, lengths, n, nk, bad)
    if kind == "swa":
        y = p_window.op(q[:n], v, clean, sink, counts, "p13")()
    else:
        plan = p65_capacity.Plan(dev.index, n, pitch, kind, skip)
        y = plan.run(q[:n], v, clean, sink, counts, repairs, flag, rows)
    assert int(bad[0]) == 0 and torch.isfinite(y[:n]).all()
    assert flag is None or int(flag[0]) == int(partial)
    sample = sorted({0, 1, 3, 15, 16, max(skip - 1, 0), skip, n // 2, n - 2, n - 1})
    ref = []
    for row in sample:
        keys = v[idx[row, 0, : int(lengths[row])].long(), 0].float()
        score = q[row].float() @ keys.T * (512**-0.5)
        prob = torch.softmax(torch.cat((score, sink[:, None]), dim=1), dim=1)
        ref.append(prob[:, :-1] @ keys)
    expected = torch.stack(ref)
    actual = y[sample].reshape_as(expected).float()
    error = actual - expected
    rel, mx = float(error.norm() / expected.norm()), float(error.abs().max())
    assert rel < 0.02 and mx < 0.01, (kind, n, rel, mx)
    print(
        "PASS",
        kind,
        n,
        pitch,
        "kv",
        nk,
        "skip",
        skip,
        "partial",
        partial,
        "padded",
        padded,
        "rel",
        rel,
        "abs",
        mx,
        "repairs",
        int(repairs[0]),
        flush=True,
    )


if __name__ == "__main__":
    trial(256, 128, "window", 513, partial=True)
    trial(387, 128, "swa", 659, padded=5)
    trial(256, 640, "b4c0d8", 4096, partial=True)
    trial(511, 640, "b3c3d12", 4113, partial=True, padded=1)
    trial(2048, 640, "b6c5d8", 16384, partial=True)
    trial(387, 640, "select", 102400, padded=5)
    trial(384, 640, "select", 260096, partial=True)
    trial(2048, 640, "split", 16384, skip=128)
    trial(1535, 640, "split", 32768, skip=64, partial=True, padded=1)
    trial(1024, 640, "b6c5d8", (1 << 20) + 128, partial=True)
