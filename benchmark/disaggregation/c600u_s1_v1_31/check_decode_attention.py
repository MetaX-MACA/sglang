"""Compare actual C600U DSPARK attention with a direct PyTorch reference."""

import argparse
from types import SimpleNamespace
import torch

from sglang.srt.layers.attention.c600u_decode import kernel, route

torch.manual_seed(7291)
D = torch.device("cuda", 0)
print(torch.cuda.get_device_name(D), kernel.__file__, flush=True)


def cache(ps):
    count = 1024
    raw = torch.zeros((count // ps, ps * 585), device=D, dtype=torch.uint8)
    x = (torch.randn((count, 512), device=D) * 0.4).to(torch.bfloat16)
    fp = x[:, :448].to(torch.float8_e4m3fn)
    x[:, :448] = fp.to(torch.bfloat16)
    kv = raw[:, : ps * 576].view(count // ps, ps, 576)
    kv[..., :448].copy_(fp.view(torch.uint8).view(-1, ps, 448))
    kv[..., 448:].copy_(x[:, 448:].contiguous().view(torch.uint8).view(-1, ps, 128))
    raw[:, ps * 576 : ps * 584].fill_(127)
    return raw[:, : ps * 584].view(torch.float8_e4m3fn).view(-1, ps, 1, 584), x.float()


def native(**a):
    raise RuntimeError("Unexpected native fallback")


@torch.no_grad()
def trial(batch, draft=False, short=False, ragged=False, live=None, one_token=False):
    width = 3 if draft else 4
    n = batch * width
    r = torch.arange(n, device=D, dtype=torch.int32)
    sink = torch.randn(64, device=D)
    win = 131 if draft else 128
    w = ((r // width) * 7 + (0 if draft else r % width) + 480)[:, None] - torch.arange(
        win, device=D, dtype=torch.int32
    )
    l = torch.full((n,), win, device=D, dtype=torch.int32)
    if draft:
        w = torch.nn.functional.pad(w, (0, 192 - win), value=-1)
    if ragged:
        l[width:] = 93
        w[width:, 93:] = -1
    w = w[:, None, :]
    e = (torch.arange(512, device=D, dtype=torch.int32)[None, :] + 2 * r[:, None])[
        :, None, :
    ]
    j = (100 + r % 170) if short else torch.full_like(l, 512)
    e.masked_fill_(torch.arange(512, device=D)[None, None, :] >= j[:, None, None], -1)
    sw, ref = cache(256)
    extras = {p: cache(p) for p in (256, 128)}
    backend = SimpleNamespace(is_dspark_draft=draft)
    fb = SimpleNamespace(
        batch_size=batch,
        seq_lens=torch.full(
            (batch,), 512 if short else 4096, device=D, dtype=torch.int32
        ),
        num_token_non_padded=torch.tensor([n], device=D, dtype=torch.int32),
        forward_mode=SimpleNamespace(is_target_verify=lambda: True),
    )
    if live is not None:
        assert 0 <= live < batch
        real = live * width
        fb.num_token_non_padded.fill_(real)
        fb.seq_lens[live:] = 1
        # Poison the synthetic rows. Skipping requires *both* the live
        # boundary and a one-token sequence. They may contain stale keys.
        w[real:, :, 1:] = -1
        l[real:] = 1
        j[real:] = 0
        e[real:] = -1
    if one_token:
        assert live is None
        fb.seq_lens[0] = 1
        w[:width, :, 1:] = -1
        l[:width] = 1
        j[:width] = 0
        e[:width] = -1
    t = route.partial_capture.set(short)
    worst = []
    try:
        for i in [-1] if draft else [0, 1, 2, 3, 20, 21]:
            ratio = kernel.stack.ratio(i)
            ps = 256 // ratio if ratio else 256
            q = torch.randn((n, 1, 64, 512), device=D).bfloat16()
            impl = kernel.bind(backend, abs(i), fb, ratio, native)
            kw = dict(
                q=q,
                k_cache=sw,
                indices=w,
                topk_length=l,
                head_dim_v=512,
                is_fp8_kvcache=True,
                softmax_scale=512**-0.5,
                attn_sink=sink,
                extra_k_cache=extras[ps][0] if ratio else None,
                extra_indices_in_kvcache=e if ratio else None,
                extra_topk_length=j if ratio else None,
            )
            y, z = impl(**kw)
            if live is not None:
                assert torch.count_nonzero(y.view(n, 64, 512)[real:]) == 0
                assert torch.isneginf(z.view(n, 64)[real:]).all()
                if live == 0:
                    worst.append((0.0, 0.0))
                    continue
            rows = [
                0,
                (n if live is None else real) // 2,
                (n if live is None else real) - 1,
            ]
            out = y.view(n, 64, 512)[rows].float()
            checks = []
            for row in rows:
                keys = ref[w[row, 0, : int(l[row])].long()]
                if ratio:
                    keys = torch.cat(
                        (keys, extras[ps][1][e[row, 0, : int(j[row])].long()])
                    )
                scores = q[row, 0].float() @ keys.T * (512**-0.5)
                prob = torch.softmax(torch.cat((scores, sink[:, None]), 1), dim=1)
                checks.append(prob[:, :-1] @ keys)
            expected = torch.stack(checks)
            delta = (out - expected).norm() / expected.norm()
            diff = (out - expected).abs().max()
            worst.append((float(delta), float(diff)))
            assert float(delta) < 0.02 and float(diff) < 0.01, (
                batch,
                i,
                short,
                ragged,
                worst,
            )
        print(
            "PASS",
            batch,
            "draft" if draft else "target",
            "partial" if short else "full",
            "ragged" if ragged else "uniform",
            "live",
            live,
            "one_token",
            one_token,
            "rel",
            max(a for a, b in worst),
            "abs",
            max(b for a, b in worst),
            flush=True,
        )
    finally:
        route.partial_capture.reset(t)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all-sizes",
        action="store_true",
        help="Test every per-rank size accepted by the Decode route",
    )
    args = parser.parse_args()
    batches = (
        range(32, 0, -1) if args.all_sizes else (32, 1, 2, 3, 4, 5, 6, 8, 12, 16, 24)
    )
    for b in batches:
        trial(b)
        trial(b, short=True)
        trial(b, draft=True)
    trial(4, ragged=True)
    trial(4, short=True, ragged=True)
    for flags in ({}, {"short": True}, {"draft": True}):
        trial(8, live=0, **flags)
        trial(8, live=5, **flags)
        trial(8, one_token=True, **flags)
