import asyncio
import json
import time

import aiohttp


async def flush_for_input_length(session, log_path, mode, length, **first_case):
    workers = (("p1", "http://127.0.0.1:21501"), ("p2", "http://127.0.0.1:23501"), ("decode", "http://127.0.0.1:25501"))
    for role, url in workers:
        event = dict(mode=mode, input_tokens=length, trigger="input_length_start",
                     worker=role, url=url, **first_case)
        started = time.monotonic()
        try:
            async with session.post(url + "/flush_cache", params={"timeout": 120},
                                    timeout=aiohttp.ClientTimeout(total=150), allow_redirects=False) as resp:
                event["status"] = resp.status
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status}: {(await resp.text())[:500]}")
        except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError) as exc:
            event["error"] = repr(exc)
            raise RuntimeError(f"Cache flush failed on {role} before {mode} input_tokens={length}: {exc!r}") from exc
        finally:
            event["seconds"] = time.monotonic() - started
            with log_path.open("a", encoding="utf-8") as log:
                print(json.dumps(event), file=log)
    print(f"Cache flushed on P1, P2, D before {mode} input_tokens={length}", flush=True)
