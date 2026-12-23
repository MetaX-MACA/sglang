"""Prime the S1 shared prefix on each prefill worker outside the timed window."""
import asyncio
import json
import os
import uuid
import secrets
from pathlib import Path


async def prime(session, endpoints, prefix, salt, case):
    records = []
    async def post(url, body):
        async with session.post(url.rstrip("/") + "/generate", json=body) as response:
            response.raise_for_status()
            meta = (await response.json())["meta_info"]
            if (meta.get("finish_reason") or {}).get("type") not in ("length", "stop"):
                raise RuntimeError(f"Failed prefix transfer: {meta.get('finish_reason')}")
            return meta

    for url, port in zip(endpoints, (21741, 23741), strict=True):
        for tail in range(6000, 6008):
            body = dict(input_ids=prefix + [tail] * 1024, cache_salt=salt,
                        bootstrap_host=os.getenv("PD_HOST","127.0.0.1"),
                        bootstrap_room=secrets.randbits(59), bootstrap_port=port,
                        rid=uuid.uuid4().hex, disagg_prefill_dp_rank=0,
                        sampling_params=dict(temperature=0, max_new_tokens=1, ignore_eos=True))
            meta, _ = await asyncio.gather(post(url, body), post(os.getenv("D_URL","http://127.0.0.1:25501"), body))
            records.append(dict(worker=url, input=meta['prompt_tokens'], cached=meta['cached_tokens']))
            if tail > 6000 and records[-1]['cached'] == len(prefix):
                break
        else:
            raise RuntimeError(f"Prefix warmup at {url} missed target {len(prefix)}: {records[-1]}")
    (Path(case) / 'prefill-prime.json').write_text(json.dumps(records, indent=2))



async def verify_route(session, send, expected):
    # Historical gateway uses round-robin prefill. Warm the measured route
    # until two complete cycles return the page-aligned target.
    consecutive = 0
    for i in range(16):
        row = await send(session, -101-i, True)
        if not row['success']:
            raise RuntimeError(str(row.get('error')))
        if row['meta'].get('cached_tokens') == expected:
            consecutive += 1
            if consecutive == 4:
                break
        else:
            consecutive = 0
    if consecutive != 4:
        raise RuntimeError(f"Measured route did not retain the {expected}-token prefix")
