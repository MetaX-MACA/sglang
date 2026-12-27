"""Fixed per-rank D-only benchmark plus one offered-load probe above each hard limit."""
import asyncio
import hashlib
import json
import os
import resource
import secrets
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import aiohttp

out = Path(sys.argv[1])
sys.path.insert(0, str(Path(__file__).resolve().parent / "client"))
import fixed_bs as fixed
from pd_concurrency import ConcurrencyMonitor

fixed.INPUT=100000
fixed.DP = DP = int(os.environ["NATIVE_DP"])
N, OUTPUT = fixed.INPUT, fixed.OUTPUT
url="http://127.0.0.1:25501"
# Low-valued, fixed-width token IDs keep client serialization outside the timed
# window and preserve the exact length. D has its radix cache disabled.
prefix=b'['+b'63,67,71,73,'*(N//4-1)+b'79,83,89,97]'
digest=hashlib.sha256(prefix).hexdigest()
assert len(json.loads(prefix))==N
def save(p,obj): p.write_text(json.dumps(obj,indent=2))

async def trial(s,bs,rep,target_limit):
    path=out/'results'/f'bs{bs}-r{rep}'
    path.mkdir()
    salt=secrets.token_hex(8)
    header={'cache_salt':salt,'stream':True,'bootstrap_host':fixed.FAKE_HOST,
            'sampling_params':{'temperature':0,'max_new_tokens':OUTPUT,'ignore_eos':True}}
    items=[]
    for i in range(DP*bs):
        rank=i%DP
        meta=dict(header,rid=f'{salt}-{i}',bootstrap_room=secrets.randbits(54)*DP+rank,routed_dp_rank=rank)
        body=b'{"input_ids":'+prefix+b','+json.dumps(meta,separators=(',',':')).encode()[1:]
        items.append((i,rank,digest,body))
    raw=path/'concurrency.jsonl'
    mon=ConcurrencyMonitor(url+'/metrics',raw,period=.25,expected_dp=DP)
    mon.start()
    try:
        await asyncio.sleep(.65)
        gate=asyncio.Event()
        jobs=[asyncio.create_task(fixed.send(s,url,item,gate)) for item in items]
        await asyncio.sleep(0)
        gate.set()
        res=await asyncio.gather(*jobs,return_exceptions=True)
    finally: await asyncio.to_thread(mon.stop)
    rows=[r for r in res if isinstance(r,dict)]
    errors=[repr(r)[:500] for r in res if isinstance(r,BaseException)]
    with (path/'requests.jsonl').open('w') as f:
        for r in rows: print(json.dumps(r,separators=(',',':')),file=f)
    obj=dict(bs=bs,rep=rep,probe=bs>target_limit,offered=bs*DP,completed=len(rows),errors=len(errors),error_examples=list(dict.fromkeys(errors))[:3],
             fixed=None,reason='',rank_limit=target_limit)
    if rows:
        start=min(r['start'] for r in rows); end=max(r['end'] for r in rows)
        samples=[json.loads(l) for l in raw.read_text().splitlines()]
        obj.update(concurrency=mon.summarize(start,end),ttft_ms=statistics.mean(r['ttft_ms'] for r in rows),
                   tpot_ms=statistics.mean(r['tpot_ms'] for r in rows),ranks=dict(Counter(r['observed_rank'] for r in rows)),
                   verify_tokens_per_step=sum(r['completion_tokens'] for r in rows)/sum(r['verify'] for r in rows),
                   e2e_tps=len(rows)*OUTPUT/(end-start))
        if len(rows)==bs*DP:
            assert obj['ranks']=={i:bs for i in range(DP)} and all(r['completion_tokens']==OUTPUT for r in rows)
            assert all(0 < r['verify'] <= OUTPUT for r in rows) and abs(obj['verify_tokens_per_step']-3.25)<0.15, obj['verify_tokens_per_step']
        if errors: obj['reason']='request failures'
        elif bs>target_limit: obj['reason']=f'{DP} ranks x running limit {target_limit} < offered {DP*bs}'
        else:
            try: obj['fixed']=fixed.plateau(rows,samples,bs)
            except RuntimeError as ex: obj['reason']=str(ex)
    else: obj['reason']='all requests failed'
    save(path/'summary.json',obj)
    print(bs,rep,'complete',len(rows),'peak',obj.get('concurrency',{}).get('d_running_peak'),
          'fixed',obj['fixed']['output_tps'] if obj['fixed'] else obj['reason'],obj['error_examples'][:1],flush=True)
    return obj

async def main():
    cfg=json.loads((out/'service/decode.server_info.json').read_bytes());cfg=cfg.get('server_args',cfg)
    env=json.loads((out/'service/decode/launch.json').read_bytes())['env']
    assert (cfg['attn_dp_size'],cfg['tp_size'],cfg['ep_size'],cfg['context_length'],cfg['speculative_num_draft_tokens'],
            cfg['speculative_dspark_block_size'],cfg['disaggregation_mode'],cfg['kv_cache_dtype'])==(DP,DP,DP,131072,4,3,'decode','fp8_e4m3')
    assert env['SGLANG_SIMULATE_ACC_LEN']=='3.25' and env['SGLANG_SIMULATE_ACC_METHOD']=='match-expected' and cfg['disable_radix_cache']
    lim=cfg['max_running_requests']//DP
    assert lim == int(os.environ["RANK_CAP"]) and cfg["cuda_graph_max_bs_decode"] == lim
    assert env["MX_ENABLE_DSV41_MEGA_MHC"] == "1" and not cfg["enable_hierarchical_cache"]
    assert cfg["moe_a2a_backend"] == "deepep" and cfg["moe_runner_backend"] == "deep_gemm"
    soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft<3072: resource.setrlimit(resource.RLIMIT_NOFILE,(min(3072,hard) if hard!=resource.RLIM_INFINITY else 3072,hard))
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=420),connector=aiohttp.TCPConnector(limit=0,force_close=True),trust_env=False) as s:
        async with s.post(url+'/flush_cache?timeout=120',json={}) as response:
            response.raise_for_status()
            print('flushed once before first BS', response.status, flush=True)
        for bs in map(int, os.environ["TEST_BS"].split(",")):
            print('START',bs,'per-rank running limit',lim,flush=True)
            for rep in ([1] if bs>lim else range(4)):
                result=await trial(s,bs,rep,lim)
                # Preserve incomplete windows, never select rounds by their speed.
                if "DS41_DONLY_100K_CAP" in os.environ and bs <= lim:
                    for attempt in (1, 2):
                        if result["fixed"] or result["errors"]:
                            break
                        path = out / "results" / f"bs{bs}-r{rep}"
                        path.rename(path.with_name(f"{path.name}-no-window-{attempt}"))
                        print("Retrying missing plateau", bs, rep, attempt, flush=True)
                        result = await trial(s, bs, rep, lim)
                    if not result["fixed"]:
                        raise RuntimeError(f"Invalid BS {bs} round {rep}: {result['reason']}")
                if rep==0 and not result['fixed'] and not result['errors']:
                    break
                if result['errors']:
                    async with s.get(url+'/health',timeout=aiohttp.ClientTimeout(total=8)) as resp: resp.raise_for_status()
                    break

if __name__=='__main__':
    asyncio.run(main())
