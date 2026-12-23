"""Run the official SGLang one_batch_server benchmark against P, D, or PD."""
import argparse
import asyncio
from datetime import datetime
import json
import os
from pathlib import Path
import secrets
import shlex
import sys
import time


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


async def verify_workers(args):
    from aiohttp import ClientSession, ClientTimeout

    roles = {"p-only": ("p1", "p2"), "d-only": ("d",), "pd": ("p1", "p2", "d")}[args.mode]
    async with ClientSession(timeout=ClientTimeout(total=15)) as client:
        async def read(role):
            url = getattr(args, f"{role}_url").rstrip("/") + "/server_info"
            async with client.get(url) as response:
                response.raise_for_status()
                info = await response.json()
            settings = info.get("server_args", info)
            states = info.get("internal_states") or []
            return role, {
                "server_info_url": url,
                "disable_radix_cache": settings.get("disable_radix_cache"),
                "decode_radix": settings.get("disaggregation_decode_enable_radix_cache"),
                "enable_hierarchical_cache": settings.get("enable_hierarchical_cache"),
                "max_running_requests": settings.get("max_running_requests"),
                "effective_max_running_requests_per_dp": sorted({
                    state["effective_max_running_requests_per_dp"]
                    for state in states if state.get("effective_max_running_requests_per_dp") is not None
                }),
                "dp_size": settings.get("attn_dp_size"),
                "disaggregation_mode": settings.get("disaggregation_mode"),
            }

        workers = dict(await asyncio.gather(*(read(role) for role in roles)))

    errors = []
    for role, settings in workers.items():
        if (settings["enable_hierarchical_cache"] != (role != "d" and os.getenv("ENABLE_HICACHE") == "1")
            or settings["disable_radix_cache"] is not (role == "d")
            or (role == "d" and settings["decode_radix"] is True)):
            errors.append(f"{role}: unexpected Radix or HiCache settings")
        if role == "d" and (settings["max_running_requests"] != 512 or settings["dp_size"] != 16):
            errors.append(f"{role}: unexpected max_running_requests or DP size")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"effective_workers_{args.mode}.json"
    write_json(path, {"workers": workers, "validation_errors": errors})
    if errors:
        raise RuntimeError(f"Worker preflight failed. {' | '.join(errors)}. See {path}")
    print(f"Verified worker configuration in {path}", flush=True)


async def run_case(args, bs, case):
    from aiohttp import ClientSession, ClientTimeout, ServerTimeoutError, TCPConnector, web
    import orjson

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pd_concurrency import ConcurrencyMonitor

    native_env = os.environ.copy()
    native_env["NO_PROXY"] = "127.0.0.1,localhost"
    native_env["no_proxy"] = native_env["NO_PROXY"]

    urls = {role: getattr(args, f"{role}_url").rstrip("/") for role in ("p1", "p2", "d", "router")}
    destinations = {
        "p-only": [urls["p1"], urls["p2"]],
        "d-only": [urls["d"]],
        "pd": [urls["router"]],
    }[args.mode]
    flush_targets = [urls[role] for role in ("p1", "p2", "d")] if args.mode == "pd" else destinations
    wire_output = args.p_only_request_output if args.mode == "p-only" else 1024
    expected_output = 1 if args.mode == "p-only" else 1024
    metadata = {
        "mode": args.mode, "bs": bs, "num_prompts": bs,
        "requested_input_tokens": 1024, "requested_output_tokens": 1024,
        "wire_output_tokens": wire_output, "endpoints": destinations,
        "d_url": urls["d"], "repetitions": [],
        "upstream_transport": "native_batch" if args.mode == "d-only" else "concurrent_single_requests",
    }
    metadata_path = case / "metadata.json"
    write_json(metadata_path, metadata)
    timeout = ClientTimeout(total=3700, sock_connect=15)
    worker_idle_seconds = 120
    worker_timeout = ClientTimeout(total=3700, sock_connect=15, sock_read=worker_idle_seconds)
    async with ClientSession(timeout=timeout, connector=TCPConnector(limit=0)) as client:
        active = None

        async def forward(request):
            async def fetch(url, path=request.path):
                async with client.request(request.method, url + path, params=request.query) as response:
                    return response.status, await response.read(), response.headers.get("Content-Type")

            if request.path == "/flush_cache":
                # The S1 matrix owns the actual three-worker flush at each input length.
                if os.getenv("S1_LENGTH_FLUSHED") == "1024":
                    active["cache_flush_policy"] = "already_flushed_at_input_length_start"
                    return web.json_response({"cache_policy": active["cache_flush_policy"]})
                results = await asyncio.gather(*(fetch(url) for url in flush_targets))
                status, data, content_type = next((row for row in results if row[0] != 200), results[0])
            elif args.mode == "pd" and request.path == "/server_info":
                status, data, content_type = await fetch(urls["router"])
                if status in (404, 405):
                    status, data, content_type = await fetch(urls["router"], "/get_server_info")
                active["server_info_url"] = urls["router"]
                if status in (404, 405):
                    status, data, content_type = await fetch(urls["d"])
                    active["server_info_url"] = urls["d"]
            else:
                status, data, content_type = await fetch(destinations[0])
            headers = {"Content-Type": content_type} if content_type else None
            return web.Response(status=status, body=data, headers=headers)

        async def generate(request):
            if active.get("formal_first_monotonic") is not None:
                raise web.HTTPBadRequest(text="Expected one formal batch per invocation")
            payload = await request.json()
            rows = payload.pop("input_ids")
            payload["return_cached_tokens_details"] = True
            if len(rows) != bs or any(len(row) != 1024 for row in rows):
                raise web.HTTPBadRequest(text="Unexpected official input shape")
            if payload["sampling_params"]["max_new_tokens"] != wire_output:
                raise web.HTTPBadRequest(text="Unexpected official output target")

            payload["cache_salt"] = active["cache_salt"]
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            active["formal_first_monotonic"] = time.perf_counter()
            active["formal_first_wall_time"] = time.time()
            write_lock = asyncio.Lock()

            async def send(data):
                async with write_lock:
                    await response.write(b"data: " + data + b"\n\n")

            async def stream(url, indices, body):
                start = time.perf_counter()
                start_wall = time.time()
                events = [{
                    "index": index, "endpoint": url,
                    "start_monotonic": start, "start_wall_time": start_wall,
                } for index in indices]
                done = False
                try:
                    async with client.post(url + "/generate", json=body, timeout=worker_timeout) as upstream:
                        if upstream.status != 200:
                            raise RuntimeError(f"HTTP {upstream.status}: {await upstream.text()}")
                        async for line in upstream.content:
                            if not line.startswith(b"data:"):
                                continue
                            data = line[5:].strip()
                            if data == b"[DONE]":
                                done = True
                                break
                            chunk = orjson.loads(data)
                            if "error" in chunk:
                                raise RuntimeError(str(chunk["error"]))
                            batch_index = chunk["index"] if args.mode == "d-only" else 0
                            event = events[batch_index]
                            chunk["index"] = event["index"]
                            meta = chunk["meta_info"]
                            for name, key in (
                                ("input_tokens", "prompt_tokens"),
                                ("output_tokens", "completion_tokens"),
                                ("finish_reason", "finish_reason"),
                                ("spec_verify_ct", "spec_verify_ct"),
                            ):
                                if meta.get(key) is not None:
                                    event[name] = meta[key]
                            if event.get("output_tokens") and "first_token_monotonic" not in event:
                                event["first_token_monotonic"] = time.perf_counter()
                            if meta.get("finish_reason") is not None:
                                event.update(end_monotonic=time.perf_counter(), end_wall_time=time.time())
                                event["cached_tokens"] = meta.get("cached_tokens")
                                event["cached_tokens_details"] = meta.get("cached_tokens_details")
                            await send(data if args.mode == "d-only" else orjson.dumps(chunk))
                    for event in events:
                        if not (done and event.get("finish_reason")):
                            event["error"] = "Incomplete worker SSE stream"
                except ServerTimeoutError as error:
                    for event in events:
                        event["error"] = (
                            f"Worker SSE timeout for {url}/generate: {error} "
                            f"(read idle limit: {worker_idle_seconds}s)"
                        )
                except Exception as error:
                    for event in events:
                        event["error"] = repr(error)
                end = time.perf_counter()
                end_wall = time.time()
                for event in events:
                    event.setdefault("end_monotonic", end)
                    event.setdefault("end_wall_time", end_wall)
                return events

            if args.mode == "d-only":
                body = {**payload, "input_ids": rows, "bootstrap_room": secrets.randbits(62)}
                events = await stream(destinations[0], range(bs), body)
            else:
                tasks = []
                for index, row in enumerate(rows):
                    body = {**payload, "input_ids": row}
                    if args.mode == "p-only":
                        body["bootstrap_room"] = secrets.randbits(62)
                    tasks.append(stream(destinations[index % len(destinations)], [index], body))
                events = [event for group in await asyncio.gather(*tasks) for event in group]
            last = max(events, key=lambda event: event["end_monotonic"])
            active["formal_last_monotonic"] = last["end_monotonic"]
            active["formal_last_wall_time"] = last["end_wall_time"]
            events_path = case / active["client_events_file"]
            errors = [event for event in events if "error" in event]
            active["observed_input_lengths"] = sorted({event["input_tokens"] for event in events if event.get("input_tokens") is not None})
            active["observed_output_lengths"] = sorted({event["output_tokens"] for event in events if event.get("output_tokens") is not None})
            active["completed"] = sum(
                "error" not in event and event.get("input_tokens") == 1024
                and event.get("output_tokens") == expected_output for event in events
            )
            if errors:
                await send(orjson.dumps({"error": f"{len(errors)} worker stream(s) failed. See {events_path.name}."}))
            await response.write(b"data: [DONE]\n\n")
            await response.write_eof()
            events_path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
            return response

        app = web.Application(client_max_size=16 * 1024 * 1024)
        app.router.add_post("/generate", generate)
        app.router.add_route("*", "/{tail:.*}", forward)
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            _, port = runner.addresses[0]
            for repeat in range(1, args.repetitions + 1):
                suffix = "" if repeat == 1 else f"_rep{repeat}"
                native_file = f"native{suffix}.jsonl"
                active = {
                    "repeat": repeat, "native_file": native_file,
                    "cache_salt": f"short-{secrets.token_hex(12)}",
                    "client_events_file": f"client_events{suffix}.jsonl",
                }
                metadata["repetitions"].append(active)
                command = [
                    sys.executable, "-m", "sglang.benchmark.one_batch_server",
                    "--base-url", f"http://127.0.0.1:{port}",
                    "--model-path", args.model_path, "--local-tokenizer-path", args.model_path, "--dataset-name", "random-ids",
                    "--batch-size", str(bs), "--input-len", "1024", "--output-len", str(wire_output),
                    "--result-filename", str(case / native_file), "--skip-warmup",
                    "--enable-multi-batch", "--seed", str(41 + repeat),
                ]
                if args.mode != "pd":
                    command.append("--fake-prefill")
                active["official_argv"] = command
                print(f"{case}: {shlex.join(command)}", flush=True)
                monitor = None
                if args.mode != "p-only":
                    active["d_concurrency_file"] = f"d_concurrency{suffix}.jsonl"
                    monitor = ConcurrencyMonitor(urls["d"] + "/metrics", case / active["d_concurrency_file"])
                    monitor.start()
                try:
                    with (case / f"console{suffix}.log").open("wb") as console:
                        process = await asyncio.create_subprocess_exec(
                            *command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
                            env=native_env,
                        )
                        try:
                            async for line in process.stdout:
                                console.write(line)
                                console.flush()
                                sys.stdout.buffer.write(line)
                                sys.stdout.buffer.flush()
                            exit_code = await process.wait()
                        except BaseException:
                            if process.returncode is None:
                                process.terminate()
                                await process.wait()
                            raise
                finally:
                    if monitor:
                        monitor.stop()
                    write_json(metadata_path, metadata)
                if exit_code:
                    raise RuntimeError(f"Official one_batch_server exited {exit_code} in {case}")
                result = json.loads((case / native_file).read_text(encoding="utf-8"))
                if repeat == 1:
                    write_json(case / "summary.json", result)
                active["effective_output_tokens"] = (
                    active["observed_output_lengths"][0] if len(active["observed_output_lengths"]) == 1 else None
                )
                if monitor:
                    active["d_concurrency"] = monitor.summarize(
                        active["formal_first_monotonic"], active["formal_last_monotonic"]
                    )
                if repeat == 1:
                    metadata.update(active)
                write_json(metadata_path, metadata)
                if active["completed"] != bs or result["total_output_tokens"] != bs * expected_output:
                    raise RuntimeError(f"Token validation failed in {case}, repetition {repeat}")
        finally:
            await runner.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pd","p-only","d-only"])
    parser.add_argument("--bs", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    parser.add_argument("--repetitions", type=int, default=1)
    default_dir = Path.cwd() / "logs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f_bench_server")
    parser.add_argument("--out-dir", type=Path, default=default_dir)
    parser.add_argument("--model-path", default=os.getenv("MODEL_PATH", "/data/data_shared/DeepSeek-V4.1-Flash-1017"))
    parser.add_argument("--p-only-request-output", type=int, choices=[1, 1024], default=1024)
    for role, port in {"p1": 21501, "p2": 23501, "d": 25501, "router": 27501}.items():
        parser.add_argument(f"--{role}-url", default=f"http://127.0.0.1:{port}")
    args = parser.parse_args()
    if min(args.bs) < 1 or args.repetitions < 1:
        parser.error("--bs and --repetitions must be positive")

    async def run():
        await verify_workers(args)
        for bs in args.bs:
            case = args.out_dir.resolve() / f"{args.mode}_bs{bs}"
            case.mkdir(parents=True)
            if args.mode == "pd":
                from counters import counters
                from urllib.parse import urlsplit
                endpoints = {role.upper():urlsplit(getattr(args, f"{role}_url")).port for role in ("p1","p2","d")}
                await asyncio.to_thread(counters, args.out_dir, str(bs), "before", endpoints)
            await run_case(args, bs, case)
            if args.mode == "pd":
                await asyncio.to_thread(counters, args.out_dir, str(bs), "after", endpoints)

    asyncio.run(run())


if __name__ == "__main__":
    main()
