"""Closed-loop P-only benchmark on the two S1 Prefill replicas."""

import argparse
import asyncio
import hashlib
import json
import random
import secrets
import statistics
import sys
import time
from pathlib import Path

KIT = (
    Path(__file__).resolve().parents[1]
    / "DS41F_S1_v1_Prefill_MegaMoE_DP16_20261221/benchkit"
)
ENDPOINTS = ("http://127.0.0.1:21501", "http://127.0.0.1:23501")
SEED = 201
ROUNDS = 3


def cases(phase):
    if phase == "short":
        for slots in (16, 32, 64, 128, 256):
            yield 1024, slots, max(128, 4 * slots)
    elif phase == "long":
        for length in (64000, 75000, 128000):
            for slots in (2, 4, 6):
                yield length, slots, 48


def prefix_size(length):
    return 0 if length == 1024 else length * 90 // 100 // 256 * 256


def prepare(prefix, length, index, salt, digest):
    # A unique first uncached token prevents accidental suffix hits across rounds.
    rng = random.Random(SEED * 100000 + index)
    ids = (
        prefix
        + [8192 + index]
        + rng.choices(range(1000, 5000), k=length - len(prefix) - 1)
    )
    digest.update(json.dumps(ids, separators=(",", ":")).encode())
    payload = dict(
        input_ids=ids,
        rid=f"{salt}-{index}",
        cache_salt=salt,
        stream=True,
        return_cached_tokens_details=True,
        bootstrap_host="2.2.2.2",
        bootstrap_room=secrets.randbits(62),
        sampling_params=dict(temperature=0, max_new_tokens=1, ignore_eos=True),
    )
    payload["body"] = json.dumps(payload, separators=(",", ":")).encode()
    return payload


def measure(events, slots):
    """Time a complete round, including filling and draining the client slots."""
    boundaries = []
    for event in events:
        start, first = event["start"], event["first"]
        if not start < first:
            raise ValueError("Invalid first token timestamp")
        boundaries.extend(((start, 1), (first, -1)))
    boundaries.sort()
    last = boundaries[0][0]
    active = peak = 0
    area = 0.0
    for t, delta in boundaries:
        area += active * (t - last)
        active += delta
        peak = max(peak, active)
        last = t
    if peak != slots:
        raise ValueError(f"Reached {peak} of {slots} concurrent requests")
    return dict(seconds=last - boundaries[0][0], request_seconds=area, peak=peak)


async def run_round(session, request, payloads, slots, prefix_len):
    pending = iter(enumerate(payloads))
    events = []

    async def worker(url):
        # Each slot submits again as soon as its previous stream completes.
        for i, payload in pending:
            row = {"meta": {}, "start": time.perf_counter()}
            reply = await request(session, url, payload, row, prefill=True)
            meta = row["meta"]
            if (
                reply["ttft_ms"] is None
                or meta.get("completion_tokens") != 1
                or meta.get("prompt_tokens") != len(payload["input_ids"])
                or meta.get("cached_tokens") != prefix_len
            ):
                raise ValueError(
                    f"Invalid P-only response for {payload['rid']}: {meta}"
                )
            events.append(
                dict(
                    index=i,
                    start=row["start"],
                    first=row["start"] + reply["ttft_ms"] / 1000,
                    cached=meta["cached_tokens"],
                    endpoint=url,
                )
            )

    await asyncio.gather(*(worker(ENDPOINTS[i % 2]) for i in range(slots)))
    return events


async def run(out, plan):
    import aiohttp

    sys.path[:0] = [str(KIT / "bench"), str(KIT / "bench/s1_clients")]
    from prime_long import prime
    from run_bench import flush_for_input_length
    from single import request

    root = out / "p-only"
    root.mkdir(exist_ok=True)
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=0, force_close=True),
        trust_env=False,
        timeout=aiohttp.ClientTimeout(total=240),
    ) as session:
        for phase in ("short", "long") if plan == "all" else (plan,):
            results = []
            last_length = None
            for length, slots, count in cases(phase):
                if length != last_length:
                    await flush_for_input_length(
                        session, root / "flush-cache.jsonl", "p-only", length
                    )
                    folder = root / str(length)
                    folder.mkdir()
                    prefix = [
                        1000 + (i * 41 + SEED * 17) % 4000
                        for i in range(prefix_size(length))
                    ]
                    salt = "prefill-" + secrets.token_hex(12)
                    if prefix:
                        await prime(session, ENDPOINTS, prefix, salt, folder)
                    last_length = length
                    offset = 0
                digest = hashlib.sha256()
                rounds = []
                latencies = []
                for rep in range(ROUNDS + 1):
                    n = count if rep else slots
                    payloads = [
                        prepare(prefix, length, offset + i, salt, digest)
                        for i in range(n)
                    ]
                    offset += n
                    events = await run_round(
                        session, request, payloads, slots, len(prefix)
                    )
                    (folder / f"c{slots}-r{rep}.json").write_text(json.dumps(events))
                    if not rep:
                        continue
                    stats = measure(events, slots)
                    rounds.append(stats)
                    latencies.extend((e["first"] - e["start"]) * 1000 for e in events)
                    print(
                        time.strftime("%T"),
                        length,
                        slots,
                        rep,
                        f"{n * length / stats['seconds']:.1f} tok/s",
                        flush=True,
                    )
                results.append(
                    dict(
                        length=length,
                        concurrency=slots,
                        n=len(latencies),
                        cached_tokens=len(prefix),
                        input_digest=digest.hexdigest(),
                        ttft_ms=statistics.mean(latencies),
                        p99_ttft_ms=statistics.quantiles(
                            latencies, n=100, method="inclusive"
                        )[-1],
                        rounds=rounds,
                    )
                )
            (root / f"{phase}.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "phase", choices=("short", "long", "all"), nargs="?", default="all"
    )
    args = parser.parse_args()
    asyncio.run(run(args.out.resolve(), args.phase))
