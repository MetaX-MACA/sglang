"""Measure D-only fixed requests per attention-DP rank through /generate."""
import argparse
import array
import asyncio
from bisect import bisect_right
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys
import time
import uuid

import aiohttp

from pd_concurrency import ConcurrencyMonitor
PORTS = {"d": 25501}
FAKE_HOST = "2.2.2.2"

DP = 16
INPUT = 64000
OUTPUT = 1024
PREFIX = 57600
SEED = 201

def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')

def prepare(bs, rep):
    prefix = [1000 + (i * 41 + SEED * 17) % 4000 for i in range(PREFIX)]
    salt = uuid.uuid4().hex
    items = []
    for i in range(bs * DP):
        rank = i % DP
        rng = random.Random(SEED * 100000 + i)
        ids = prefix + [rng.randrange(1000, 5000) for _ in range(INPUT-PREFIX)]
        digest = hashlib.sha256(array.array('I', ids).tobytes()).hexdigest()
        room = ((uuid.uuid4().int & ((1 << 59) - 1)) * DP) + rank
        data = dict(input_ids=ids, rid=f'{salt}_{i}', cache_salt=salt, stream=True,
                    bootstrap_host=FAKE_HOST, bootstrap_room=room, routed_dp_rank=rank,
                    return_cached_tokens_details=True,
                    sampling_params=dict(temperature=0, max_new_tokens=OUTPUT, ignore_eos=True))
        items.append((i, rank, digest, json.dumps(data,separators=(',', ':')).encode()))
    return items

async def send(session, url, item, gate):
    index, rank, digest, body = item
    await gate.wait()
    start = time.perf_counter()
    trace = []
    done = False
    meta = {}
    async with session.post(url + '/generate', data=body, headers={'Content-Type':'application/json'}) as res:
        if res.status != 200: raise RuntimeError(f'HTTP {res.status}: {(await res.text())[:300]}')
        async for raw in res.content:
            if not raw.startswith(b'data:'): continue
            t = time.perf_counter()
            line = raw[5:].strip()
            if line == b'[DONE]':
                done = True
                break
            event = json.loads(line)
            if event.get('error'): raise RuntimeError(str(event['error']))
            meta.update(event.get('meta_info') or {})
            count = meta.get('completion_tokens',0)
            if count and (not trace or count > trace[-1][1]):
                trace.append((t,count))
    end = time.perf_counter()
    if not (done and meta['finish_reason']['type']=='length' and meta['prompt_tokens']==INPUT
            and trace[-1][1]==OUTPUT and meta['dp_rank']==rank):
        raise RuntimeError(f'index={index} requested_dp={rank} terminal_meta={meta}')
    return dict(index=index,rank=rank,observed_rank=meta['dp_rank'],input_sha256=digest,
                start=start,end=end,trace=trace,verify=meta['spec_verify_ct'],
                cached_tokens=meta.get('cached_tokens'),completion_tokens=trace[-1][1],
                ttft_ms=1000*(trace[0][0]-start),tpot_ms=1000*(end-trace[0][0])/(OUTPUT-1))

def plateau(rows, samples, bs):
    # All requests have delivered >=128 tokens and none has delivered 896.
    left = max(next(t for t,n in r['trace'] if n>=128) for r in rows)
    right = min(next(t for t,n in r['trace'] if n>=896) for r in rows)
    ranks = {str(i) for i in range(DP)}
    groups = []
    group = []
    for s in (s for s in samples if left <= s['t'] <= right):
        if set(s.get('running_by_dp',{}))==ranks and all(n==bs for n in s['running_by_dp'].values()):
            if group and s['t']-group[-1] > 1: groups.append(group); group=[]
            group.append(s['t'])
        else:
            if group: groups.append(group); group=[]
    if group: groups.append(group)
    if not groups: raise RuntimeError(f'No simultaneous per-rank BS={bs} sample in the decode window')
    group = max(groups, key=lambda g:g[-1]-g[0])
    start,end=group[0],group[-1]
    if len(group)<4 or end-start<1.5: raise RuntimeError('Fixed-BS plateau too short')
    deltas=[]
    for row in rows:
        points=row['trace']
        ts=[t for t,_ in points]
        deltas.append(points[bisect_right(ts,end)-1][1]-points[bisect_right(ts,start)-1][1])
    if min(deltas)<=0: raise RuntimeError('A request made no progress in the fixed window')
    return dict(start=start,end=end,seconds=end-start,samples=len(group),tokens=sum(deltas),
                output_tps=sum(deltas)/(end-start),min_delta=min(deltas),max_delta=max(deltas))

async def run_round(session, url, out, bs, rep):
    directory=out / f'bs{bs}-r{rep}'
    directory.mkdir()
    items=prepare(bs,rep)
    raw=directory/'concurrency.jsonl'
    monitor=ConcurrencyMonitor(url+'/metrics',raw,period=0.25,expected_dp=DP)
    monitor.start()
    try:
        await asyncio.sleep(0.65)
        gate=asyncio.Event()
        tasks=[asyncio.create_task(send(session,url,item,gate)) for item in items]
        await asyncio.sleep(0)
        gate.set()
        result=await asyncio.gather(*tasks,return_exceptions=True)
    finally:
        await asyncio.to_thread(monitor.stop)
    rows=[r for r in result if isinstance(r,dict)]
    errors=[repr(r) for r in result if isinstance(r,BaseException)]
    with (directory/'requests.jsonl').open('w') as f:
        for r in rows: f.write(json.dumps(r,separators=(',',':'))+'\n')
    if errors: raise RuntimeError(f'{len(errors)} failed: {errors[:2]}')
    assert Counter(r['observed_rank'] for r in rows)=={i:bs for i in range(DP)}
    start=min(r['start'] for r in rows);end=max(r['end'] for r in rows)
    samples=[json.loads(s) for s in raw.read_text().splitlines()]
    fixed=plateau(rows,samples,bs)
    concurrency=monitor.summarize(start,end)
    verify=sum(r['verify'] for r in rows)
    if verify <= 0: raise RuntimeError('Missing DSPARK verification count')
    # match-expected is stochastic. Keep the realized value for each round.
    measured=len(rows)*OUTPUT/verify
    if not 1 <= measured <= 4: raise RuntimeError(f'Invalid DSPARK acceptance: {measured}')
    summary=dict(verify=verify,accept_length=measured,bs=bs,global_bs=bs*DP,rep=rep,warmup=rep==0,requests=len(rows),tokens=len(rows)*OUTPUT,
        seconds=end-start,e2e_tps=len(rows)*OUTPUT/(end-start),fixed=fixed,concurrency=concurrency,
        arrival_span_s=max(r['start'] for r in rows)-start,
        ttft_ms=statistics.mean(r['ttft_ms'] for r in rows),tpot_ms=statistics.mean(r['tpot_ms'] for r in rows),
        input_digest=hashlib.sha256(''.join(r['input_sha256'] for r in rows).encode()).hexdigest(),
        rank_counts=dict(sorted(Counter(r['observed_rank'] for r in rows).items())))
    save(directory/'summary.json',summary)
    print(f'bs={bs} rep={rep} requests={len(rows)} fixed_tok/s={fixed["output_tps"]:.1f} e2e_tok/s={summary["e2e_tps"]:.1f}',flush=True)

async def main(args):
    args.out_dir.mkdir()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600),connector=aiohttp.TCPConnector(limit=0, force_close=True),trust_env=False) as session:
        for bs in args.bs:
            async with session.post(args.url+'/flush_cache?timeout=120',json={}) as response:
                if response.status!=200:raise RuntimeError(f'flush failed {response.status}: {await response.text()}')
            for repeat in range(args.repetitions+1):
                await run_round(session,args.url,args.out_dir,bs,repeat)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',default=f"http://127.0.0.1:{PORTS['d']}")
    parser.add_argument('--bs',nargs='+',type=int,choices=[1,2,4,8],default=[1,2,4,8])
    parser.add_argument('--repetitions',type=int,default=3)
    parser.add_argument('--out-dir',type=Path,required=True)
    asyncio.run(main(parser.parse_args()))
