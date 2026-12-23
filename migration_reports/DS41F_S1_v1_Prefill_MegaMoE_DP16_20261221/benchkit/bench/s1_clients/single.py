"""Measure isolated prefill or decode workers through native streaming /generate."""

import argparse
import array
import asyncio
from collections import Counter
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
from pathlib import Path
import random
import statistics
import time
import uuid

import aiohttp

from run import COUNT, INPUTS, OUTPUT, PORTS, PREFIX_PCT, RATES, SEED, base_url, write_json

FAKE_HOST = "2.2.2.2"


def stats(values):
    values = sorted(value for value in values if value is not None)
    if not values:
        return None
    result = {"mean": statistics.mean(values)}
    for percentile in (50, 95, 99):
        position = (len(values) - 1) * percentile / 100
        lower = int(position)
        upper = min(lower + 1, len(values) - 1)
        result[f"p{percentile}"] = values[lower] + (position - lower) * (values[upper] - values[lower])
    return result


async def request(session, url, payload, row, prefill):
    previous_count = 0
    first = last = None
    first_sse = None
    basis = None
    done = False
    meta = row["meta"]
    async with session.post(url + "/generate", data=payload["body"], headers={"Content-Type": "application/json"}) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {(await response.text())[:1600]}")
        async for raw in response.content:
            received = time.perf_counter()
            if not raw.startswith(b"data:"):
                continue
            body = raw[5:].strip()
            if body == b"[DONE]":
                done = True
                row["sse_done_observed"] = True
                break
            data = json.loads(body)
            first_sse = first_sse or received
            if data.get("error") is not None:
                raise RuntimeError(f"SSE error: {data['error']}")
            meta.update(data.get("meta_info") or {})
            reason = meta.get("finish_reason")
            if isinstance(reason, dict) and reason.get("type") in ("abort", "error"):
                raise RuntimeError(f"Aborted stream: {reason}")
            count = meta.get("completion_tokens") or 0
            if first is None and (count > 0 or data.get("output_ids") or data.get("text")):
                first = received
                basis = "completion_tokens" if count else "output_ids" if data.get("output_ids") else "visible_text"
            if count > previous_count:
                last = received
                previous_count = count
    expected = payload["sampling_params"]["max_new_tokens"]
    if not done or not meta.get("finish_reason"):
        raise RuntimeError("Missing final status or [DONE]")
    observed_prompt = meta.get("prompt_tokens")
    if observed_prompt != len(payload["input_ids"]) and not (prefill and observed_prompt is None):
        raise RuntimeError(f"Wrong prompt length: {meta.get('prompt_tokens')}")
    if not prefill and (previous_count != expected or first is None):
        raise RuntimeError(f"Decode produced {previous_count} of {expected} requested tokens")
    if prefill and previous_count > expected:
        raise RuntimeError(f"Prefill returned {previous_count} tokens for a one-token request")
    return {
        "ttft_ms": (first - row["start"]) * 1000 if first is not None else None,
        "ttft_basis": basis,
        "first_sse_ms": (first_sse - row["start"]) * 1000 if first_sse is not None else None,
        "stream_tpot_ms": (last - first) * 1000 / (previous_count - 1) if not prefill and previous_count > 1 else None,
    }


def summarize(cfg, rows, warmups):
    good = [row for row in rows if row["success"]]
    duration = max(row["end"] for row in rows) - min(row["start"] for row in rows) if rows else None
    input_lengths = [row["meta"].get("prompt_tokens") or cfg["input_tokens"] for row in good]
    observed_cache = [
        (length, count)
        for row, length in zip(good, input_lengths)
        if type(count := row["meta"].get("cached_tokens")) is int and 0 <= count <= length
    ]
    reported = [count for _, count in observed_cache]
    cached = sum(reported) if reported else None
    observed_input_count = sum(length for length, _ in observed_cache) if observed_cache else None
    input_count = sum(input_lengths)
    output_count = sum(row["meta"].get("completion_tokens") or 0 for row in good)
    starts = [row["start"] for row in rows]
    verify = sum(row["meta"].get("spec_verify_ct") or 0 for row in good)
    prefill = cfg["role"] == "p-only"
    prefill_uncached = observed_input_count - cached if prefill and observed_cache else None
    tiers = {}
    for tier in ("device", "host", "storage"):
        observed = [
            (length, value)
            for row, length in zip(good, input_lengths)
            if isinstance(details := row["meta"].get("cached_tokens_details"), dict)
            and type(value := details.get(tier)) is int and 0 <= value <= length
        ]
        tokens = sum(value for _, value in observed) if observed else None
        tiers[tier] = {
            "reported_tokens": tokens,
            "reported_token_throughput": tokens / duration if observed and duration else None,
            "observed_requests": len(observed),
            "observed_request_fraction": len(observed) / len(good) if good else None,
            "observed_logical_input_tokens": sum(length for length, _ in observed) if observed else None,
        }
    return {
        **cfg, "attempted": len(rows), "succeeded": len(good), "failed": len(rows) - len(good),
        "warmup_failed": sum(not row["success"] for row in warmups),
        "duration_s": duration, "actual_send_rate": (len(starts) - 1) / (max(starts) - min(starts)) if len(starts) > 1 else None,
        "input_throughput": input_count / duration if duration else None,
        "logical_input_token_throughput": input_count / duration if duration else None,
        "reported_cache_hit_token_throughput": cached / duration if reported and duration else None,
        "uncached_prefill_input_tokens": prefill_uncached,
        "uncached_prefill_input_token_throughput": (
            prefill_uncached / duration if prefill_uncached is not None and duration else None
        ),
        "output_throughput": output_count / duration if duration and (not prefill or output_count) else None,
        "request_throughput": len(good) / duration if duration else None,
        "total_input_tokens": input_count, "total_output_tokens": output_count,
        "reported_cached_tokens": cached, "reported_cache_requests": len(reported),
        "reported_cache_request_fraction": len(reported) / len(good) if good else None,
        "reported_cache_observed_logical_input_tokens": observed_input_count,
        "reported_cache_ratio": cached / observed_input_count if observed_input_count else None,
        "reported_cache_tiers": tiers,
        "spec_verify_count": verify if not prefill else None,
        "measured_accept_length": output_count / verify if verify else None,
        "error_counts": Counter(row["error"] for row in warmups + rows if not row["success"]),
        **{metric: stats(row.get(metric) for row in good) for metric in
           ("ttft_ms", "tpot_ms", "stream_tpot_ms", "e2e_ms", "prefill_complete_ms", "first_sse_ms")},
    }


def summarize_concurrency(raw_path, expected_ranks, records):
    samples = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines()]
    start = min((row["start"] for row in records), default=None)
    end = max((row["end"] for row in records), default=None)
    window = [sample for sample in samples if start is not None and start <= sample["t"] <= end]
    valid = [sample for sample in window if "error" not in sample]
    metric_names = ("running", "queue", "prealloc", "transfer")
    ranks = {str(rank) for rank in range(expected_ranks)}
    metrics = {}

    for name in metric_names:
        readings = [sample[f"{name}_by_dp"] for sample in valid]
        totals = [sum(reading.values()) for reading in readings if reading.keys() == ranks]
        metrics[name] = {
            "mean": statistics.mean(totals) if totals else None,
            "peak": max(totals, default=None),
            "complete_samples": len(totals),
            "incomplete_samples": len(readings) - len(totals),
            "rank_coverage_counts": Counter(len(reading.keys() & ranks) for reading in readings),
            "by_rank": {},
        }
        for rank in sorted(ranks, key=int):
            values = [reading[rank] for reading in readings if rank in reading]
            metrics[name]["by_rank"][rank] = {
                "mean": statistics.mean(values) if values else None,
                "peak": max(values, default=None),
                "samples": len(values),
            }
        if name == "running":
            metrics[name]["samples_at_or_above_128"] = sum(value >= 128 for value in totals)
    complete = sum(all(sample[f"{name}_by_dp"].keys() == ranks for name in metric_names) for sample in valid)

    changes = Counter()
    for row in records:
        changes[row["start"]] += 1
        changes[row["end"]] -= 1
    inflight = peak = 0
    integral = 0.0
    previous = start
    for instant, change in sorted(changes.items()):
        integral += inflight * (instant - previous)
        inflight += change
        peak = max(peak, inflight)
        previous = instant
    return {
        "raw": raw_path.name,
        "window_start": start,
        "window_end": end,
        "client_inflight": {
            "mean": integral / (end - start) if start is not None and end > start else None,
            "peak": peak if records else None,
            "request_seconds": integral if records else None,
        },
        "server": {
            "expected_ranks": expected_ranks,
            "window_samples": len(window),
            "failed_samples": len(window) - len(valid),
            "complete_samples": complete,
            "incomplete_samples": len(valid) - complete,
            "sample_interval_s": 0.5,
            "metrics": metrics,
        },
    }


async def run_case(args, run, endpoints, length, rate):
    prefill = args.role == "p-only"
    output = 1 if prefill else args.output
    name = f"{args.role}_in{length}_out{output}_r{rate}"
    case = run / name
    case.mkdir()
    print(f"Running {name}: {case}", flush=True)
    namespace = f"{name}_{uuid.uuid4().hex}"
    prefix_len = (length * PREFIX_PCT // 100) // 256 * 256
    prefix = [1000 + (i * 41 + SEED * 17) % 4000 for i in range(prefix_len)]
    cfg = {
        "role": args.role, "label": args.label, "input_tokens": length, "output_tokens": output,
        "request_rate": rate, "count": args.count, "warmup_count": args.warmup, "seed": SEED,
        "shared_prefix_tokens": prefix_len, "shared_prefix_fraction": prefix_len / length,
        "bootstrap_host": FAKE_HOST, "synthetic_kv": not prefill, "endpoints": endpoints,
        "cache_salt": namespace, "arrival_distribution": "constant interval 1/rate",
        "case_timeout_s": args.timeout, "flush_cache": args.flush_cache,
    }
    write_json(case / "config.json", cfg)

    with (case / "client_events.jsonl").open("w", encoding="utf-8") as log:
        def event(kind, row):
            log.write(json.dumps({"event": kind, **row}, ensure_ascii=False) + "\n")
            log.flush()

        async def send(session, index, warmup=False, planned=None):
            rid = f"{namespace}_{index}"
            rng = random.Random(SEED * 100000 + index)
            ids = prefix + [rng.randrange(1000, 5000) for _ in range(length - prefix_len)]
            if prefill:
                from suffix import distinguish_case
                distinguish_case(ids, prefix_len, index, rate, "p-only")
            room = uuid.uuid4().int & ((1 << 63) - 1)
            endpoint = endpoints[(index + args.warmup if warmup else index) % len(endpoints)]
            payload = {
                "input_ids": ids, "rid": rid, "cache_salt": namespace, "stream": True,
                "bootstrap_host": FAKE_HOST, "bootstrap_room": room, "return_cached_tokens_details": True,
                "sampling_params": {"temperature": 0, "max_new_tokens": 1 if warmup else output,
                                    "ignore_eos": True},
            }
            # Hash and serialize before recording dispatch time to avoid charging CPU preparation to TTFT.
            digest = hashlib.sha256(array.array("I", ids).tobytes()).hexdigest()
            payload["body"] = json.dumps(payload, separators=(",", ":")).encode()
            start = time.perf_counter()
            row = {"rid": rid, "start": start, "warmup": warmup, "endpoint": endpoint,
                   "input_sha256": digest, "input_tokens": length, "bootstrap_room": room,
                   "send_lag_ms": (start - planned) * 1000 if planned is not None else None,
                   "meta": {}, "sse_done_observed": False}
            event("start", row)
            try:
                row.update(await request(session, endpoint, payload, row, prefill), success=True)
            except Exception as error:
                row.update(success=False, error=repr(error))
            row["end"] = time.perf_counter()
            row["e2e_ms"] = (row["end"] - start) * 1000
            row["tpot_ms"] = ((row["e2e_ms"] - row["ttft_ms"]) / (output - 1)
                              if row["success"] and not prefill and not warmup and output > 1 else None)
            row["prefill_complete_ms"] = row["e2e_ms"] if prefill and row["success"] else None
            event("end", row)
            return row

        async def snapshot(session, stage, path):
            for index, endpoint in enumerate(endpoints):
                try:
                    async with session.get(endpoint + path, timeout=20) as response:
                        response.raise_for_status()
                        (case / f"{stage}_{index}_{path[1:]}.txt").write_bytes(await response.read())
                except (aiohttp.ClientError, asyncio.TimeoutError) as error:
                    event("snapshot_error", {"stage": stage, "endpoint": endpoint, "path": path, "error": repr(error)})

        connector = aiohttp.TCPConnector(limit=args.count + len(endpoints), limit_per_host=0, force_close=True)
        timeout = aiohttp.ClientTimeout(total=args.timeout)
        async with aiohttp.ClientSession(timeout=timeout, connector=connector, trust_env=False) as session:
            await snapshot(session, "before", "/server_info")
            if args.flush_cache:
                for endpoint in endpoints:
                    async with session.post(endpoint + "/flush_cache?timeout=120", json={}) as response:
                        response.raise_for_status()
            await snapshot(session, "before", "/metrics")
            monitor = None
            if not prefill:
                from pd_concurrency import ConcurrencyMonitor

                monitor = ConcurrencyMonitor(endpoints[0] + "/metrics", case / "d_concurrency.jsonl")
                monitor.start()
            try:
                if prefill:
                    from prime_long import prime
                    await prime(session, endpoints, prefix, namespace, case)
                warmups = [await send(session, i - args.warmup, warmup=True) for i in range(args.warmup)]
                records = []
                if all(row["success"] for row in warmups):
                    begin = time.perf_counter() + 0.25
                    tasks = []
                    for index in range(args.count):
                        planned = begin + index / rate
                        await asyncio.sleep(max(0, planned - time.perf_counter()))
                        tasks.append(asyncio.create_task(send(session, index, planned=planned)))
                    records = await asyncio.gather(*tasks)
            finally:
                if monitor is not None:
                    await asyncio.to_thread(monitor.stop)
            await snapshot(session, "after", "/metrics")
    summary = summarize(cfg, records, warmups)
    if monitor is not None:
        summary["d_concurrency"] = summarize_concurrency(monitor.output, monitor.expected_dp, records)
    write_json(case / "case_summary.json", summary)
    print(json.dumps(summary), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("p-only", "d-only"))
    parser.add_argument("action", choices=("case", "all", "list"))
    parser.add_argument("input", type=int, choices=INPUTS, nargs="?")
    parser.add_argument("rate", type=int, choices=RATES, nargs="?")
    for role in ("p1", "p2", "d"):
        parser.add_argument(f"--{role}-url", type=base_url, default=f"http://127.0.0.1:{PORTS[role]}")
    parser.add_argument("--count", type=int, default=COUNT)
    parser.add_argument("--warmup", type=int, help="warmup requests per case (default 2)")
    parser.add_argument("--output", type=int, default=OUTPUT, help="D-only output length")
    parser.add_argument("--timeout", type=int, default=1800, help="per-request timeout in seconds")
    parser.add_argument("--label", default="")
    location = parser.add_mutually_exclusive_group()
    location.add_argument("--run-dir", type=Path, help="write cases directly into this directory")
    location.add_argument("--run-parent", type=Path, default=Path.cwd() / "logs",
                          help="parent directory for timestamped runs")
    parser.add_argument("--flush-cache", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_intermixed_args()
    if args.warmup is None:
        args.warmup = 2
    supplied = (args.input is not None, args.rate is not None)
    if supplied != ((True, True) if args.action == "case" else (False, False)):
        parser.error("provide input length and rate for the case action")
    if min(args.count, args.output, args.timeout) <= 0 or args.warmup < 0:
        parser.error("expected positive count, output and timeout and nonnegative warmup count")
    cases = [(args.input, args.rate)] if args.action == "case" else list(product(INPUTS, RATES))
    if args.action == "list":
        for length, rate in cases:
            print(args.role, length, 1 if args.role == "p-only" else args.output, rate)
        return 0

    stamp = datetime.now(timezone.utc).strftime(f"%Y%m%dT%H%M%S.%fZ_{args.role}")
    run = args.run_dir.resolve() if args.run_dir else args.run_parent.resolve() / stamp
    run.mkdir(parents=True, exist_ok=args.run_dir is not None)
    print(f"Benchmark results: {run}", flush=True)
    endpoints = [args.p1_url, args.p2_url] if args.role == "p-only" else [args.d_url]
    results = []
    for length, rate in cases:
        summary = asyncio.run(run_case(args, run, endpoints, length, rate))
        results.append(summary)
        write_json(run / f"summary_{stamp}.json", results)
        if summary["warmup_failed"]:
            print("Stopping matrix after a failed warmup. See client_events.jsonl.", flush=True)
            break
    return int(len(results) != len(cases) or any(result["succeeded"] != args.count for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
