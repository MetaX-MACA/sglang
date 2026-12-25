"""Once per process/device, choose one ordinary 640-key P schedule.

Only eager calls on synthetic data. No request contents, model weights, ranks,
labels, user RNG state or hardware clock controls participate. Kernels remain
loaded and one selection is frozen before any evaluation traffic is run.
"""

import random, time
from statistics import median
from functools import lru_cache
import torch
from .pd_cores31 import mla31, bound


def samples(n, rows, seed):
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    q = (
        torch.randn((n, 64, 512), device="cuda", dtype=torch.bfloat16, generator=gen)
        * 0.23
    )
    v = (
        torch.randn(
            (rows + n * 8 + 128, 1, 512), device="cuda", dtype=q.dtype, generator=gen
        )
        * 0.26
    )
    index = torch.randint(
        rows, (n, 1, 640), device="cuda", dtype=torch.int32, generator=gen
    )
    index[:, 0, 64:192] = (
        torch.arange(128, device="cuda")
        + rows
        + 8 * torch.arange(n, device="cuda")[:, None]
    )
    s = torch.randn(64, device="cuda", generator=gen)
    l = torch.full((n,), 640, dtype=torch.int32, device="cuda")
    return q, v, index, s, l


def compare(fs, reps, repeat, rng):
    # Separate events avoid synchronizing the CPU between candidates.
    events = []
    for _ in range(reps):
        keys = list(fs)
        rng.shuffle(keys)
        for key in keys:
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            f = fs[key]
            a.record()
            for _ in range(repeat):
                f()
            b.record()
            events.append((key, a, b))
    events[-1][2].synchronize()
    raw = {k: [] for k in fs}
    for k, a, b in events:
        raw[k].append(a.elapsed_time(b) * 1000 / repeat)
    return raw


@torch.inference_mode()
def choose(device, *, rounds=13, seed=817032, choices=None):
    if (
        torch.cuda.current_device() != device
        or torch.cuda.is_current_stream_capturing()
    ):
        raise ValueError("current device and eager stream required")
    choices = choices or {
        k: bound(k)
        for k in ["natural", "early", "mixed", "both", "front", "sync", "direct3"]
    }
    start = time.perf_counter()
    result = dict(seed=seed, rounds=rounds, repeat=6, panels=[], order=list(choices))
    rng = random.Random(seed)
    score = {name: 0.0 for name in choices}
    for m, rows in [(800, 32000), (1600, 35200), (1600, 64000), (2048, 32768)]:
        z = samples(m, rows, seed + m + rows)
        base = mla31.prepare(*z, variant="direct3")
        ref = tuple(t.clone() for t in base())
        fs = {}
        for name, cls in choices.items():
            val = cls(*z, "direct3")
            val.out = base.out
            fs[name] = val
            for t in base.out:
                t.fill_(torch.nan)
            if not all(torch.equal(a, b) for a, b in zip(ref, val())):
                raise RuntimeError("P schedule failed startup check " + name)
        compare({"base": base}, 7, 10, rng)
        raw = compare(fs, rounds, 6, rng)
        us = {k: median(t) for k, t in raw.items()}
        for k in choices:
            score[k] += us[k]
        result["panels"].append(dict(n=m, compressed=rows, median_us=us, raw_us=raw))
    result.update(
        scores=score,
        winner=min(score, key=score.get),
        seconds=time.perf_counter() - start,
    )
    return result


@lru_cache(None)
def selected(device):
    return choose(device)
