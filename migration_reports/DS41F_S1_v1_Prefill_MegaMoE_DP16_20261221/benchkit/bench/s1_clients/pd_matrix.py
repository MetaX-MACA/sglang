"""Fixed-token 90% shared-prefix 2P1D benchmark with D concurrency telemetry."""
import argparse,array,asyncio,hashlib,json,math,os,random,statistics,time,uuid
from pathlib import Path
import urllib.request
import aiohttp
from pd_concurrency import ConcurrencyMonitor
from prime_long import prime, verify_route
from suffix import distinguish_case

RUN=Path(os.environ['RUN_DIR'])
OPENER=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def request(url,route,data=None):
    req=urllib.request.Request(url+route,
        data=None if data is None else json.dumps(data).encode(),headers={'Content-Type':'application/json'})
    with OPENER.open(req,timeout=180) as response:
        raw=response.read()
        try:return json.loads(raw)
        except ValueError:return raw.decode()
def percentile(values,p):
    values=sorted(values);n=(len(values)-1)*p;i=math.floor(n);j=math.ceil(n)
    return values[i]*(j-n)+values[j]*(n-i) if j!=i else values[i]

async def run_case(args,target,rate,stage,manifest):
    case=stage/f'in{target}_out{args.output}_r{rate:g}';case.mkdir(exist_ok=False)
    namespace='pd_matrix_'+case.name+'_'+uuid.uuid4().hex[:12]
    prefix_len=(int(target*args.prefix_pct/100)//256)*256
    prefix=[1000+(i*41+args.seed*17)%4000 for i in range(prefix_len)]
    def inputs(index):
        rng=random.Random(args.seed*100000+index)
        ids = prefix+[rng.randrange(1000,5000) for _ in range(target-prefix_len)]
        return distinguish_case(ids, prefix_len, index, rate, "pd")
    prefill_keys = ('P1_URL', 'P2_URL')
    cfg={'input_target':target,'output_target':args.output,'request_rate':rate,
         'arrival_distribution':'constant interval 1/rate','submitted':args.count,
         'prefix_pct_target':args.prefix_pct,'shared_prefix_tokens':prefix_len,
         'shared_prefix_fraction':prefix_len/target,'seed':args.seed,
         'input_type':'exact native input_ids; token IDs in [1000,4999]',
         'input_hash_encoding':'uint32 native endian, little endian on qualified x86_64 node',
         'cache_salt':namespace,'warmup_requests':len(prefill_keys),'server_manifest':manifest}
    cfg['ttft_definition']='First positive completion_tokens, or visible text fallback with per-request basis; visible TTFT also recorded separately'
    dump(case/'config.json',cfg)
    # The matrix driver flushes every worker once before each input length.
    monitor=ConcurrencyMonitor(os.environ['D_URL']+'/metrics',case/'d_concurrency.jsonl')
    monitor.start();records=[]
    timeout=aiohttp.ClientTimeout(total=args.timeout)
    connector=aiohttp.TCPConnector(limit=args.count+8,limit_per_host=0, force_close=True)
    events=(case/'client_events.jsonl').open('w')
    def event(row):events.write(json.dumps(row,ensure_ascii=False)+'\n');events.flush()
    async def send(session,index,warmup=False,planned=None):
        ids=inputs(index);rid=namespace+('_warm_' if warmup else '_')+str(index)
        payload={'input_ids':ids,'rid':rid,'cache_salt':namespace,'stream':True,
                 'return_cached_tokens_details':True,
                 'sampling_params':{'temperature':0,'max_new_tokens':1 if warmup else args.output,'ignore_eos':True,'seed':args.seed}}
        start=time.perf_counter();first=None;token_first=None;visible_first=None;first_sse=None;first_basis=None;seen_done=False;meta={};last_text=''
        digest=hashlib.sha256(array.array('I',ids).tobytes()).hexdigest()
        event({'event':'start','t':start,'rid':rid,'warmup':warmup,'input_tokens':len(ids),
               'input_sha256':digest,'planned_time':planned})
        try:
            async with session.post(os.environ['ROUTER_URL']+'/generate',json=payload) as response:
                if response.status!=200:raise RuntimeError(f'HTTP {response.status}: '+(await response.text())[:1600])
                async for raw in response.content:
                    received=time.perf_counter()
                    line=raw.decode().strip()
                    if not line.startswith('data:'):continue
                    body=line[5:].strip()
                    if body=='[DONE]':seen_done=True;continue
                    data=json.loads(body)
                    if 'error' in data and data['error'] is not None:raise RuntimeError('SSE error: '+json.dumps(data['error']))
                    meta.update(data.get('meta_info') or {})
                    reason=meta.get('finish_reason')
                    if isinstance(reason,dict) and reason.get('type') in ('abort','error'):raise RuntimeError('Aborted stream: '+json.dumps(reason))
                    if first_sse is None:first_sse=received
                    text=data.get('text') or ''
                    observed=time.perf_counter()
                    if token_first is None and meta.get('completion_tokens',0)>0:token_first=observed
                    if visible_first is None and text:visible_first=observed
                    if first is None and (meta.get('completion_tokens',0)>0 or len(text)>len(last_text)):
                        first=observed;first_basis='completion_tokens' if meta.get('completion_tokens',0)>0 else 'visible_text_fallback'
                    last_text=text
            end=time.perf_counter()
            if not seen_done:raise RuntimeError('Stream ended without [DONE]; P completion barrier is unconfirmed')
            expected=1 if warmup else args.output
            if meta.get('completion_tokens')!=expected:raise RuntimeError(f'Output length mismatch: {meta}')
            if meta.get('prompt_tokens')!=target:raise RuntimeError(f'Input length mismatch: {meta}')
            if first is None:raise RuntimeError('No first output token observed')
            row={'rid':rid,'start':start,'end':end,'ttft_ms':(first-start)*1000,
                 'ttft_basis':first_basis,'token_ttft_ms':None if token_first is None else (token_first-start)*1000,
                 'visible_ttft_ms':None if visible_first is None else (visible_first-start)*1000,
                 'first_sse_ms':None if first_sse is None else (first_sse-start)*1000,
                 'send_lag_ms':None if planned is None else (start-planned)*1000,'sse_done_observed':seen_done,
                 'e2e_ms':(end-start)*1000,'tpot_ms':None if warmup else (end-first)*1000/(args.output-1),
                 'meta':meta,'input_sha256':digest,'success':True,'warmup':warmup}
            event({'event':'end','t':end,**row});return row
        except Exception as e:
            row={'rid':rid,'start':start,'end':time.perf_counter(),'success':False,'warmup':warmup,'error':repr(e)}
            event({'event':'end','t':row['end'],**row});return row
    try:
        async with aiohttp.ClientSession(timeout=timeout,connector=connector,trust_env=False) as session:
            warms=[await send(session,-i-1,True) for i in range(cfg['warmup_requests'])]
            if not all(r['success'] for r in warms):raise RuntimeError(f'Warmup failed: {warms}')
            await prime(session, [os.environ["P1_URL"], os.environ["P2_URL"]], prefix, namespace, case)
            await verify_route(session, send, len(prefix))
            await asyncio.sleep(1)
            # Verify that all DP ranks are observable before measuring.
            probe=await asyncio.to_thread(monitor.sample)
            if probe['observed_dp_count'] != monitor.expected_dp:
                raise RuntimeError(f'Expected {monitor.expected_dp} D ranks, got {probe}')
            begin=time.perf_counter()+0.5;tasks=[]
            for i in range(args.count):
                planned=begin+i/rate
                await asyncio.sleep(max(0,planned-time.perf_counter()))
                tasks.append(asyncio.create_task(send(session,i,planned=planned)))
            records=await asyncio.gather(*tasks)
            await asyncio.sleep(0.6)
    finally:
        monitor.stop();events.close()
    completed=[r for r in records if r['success']]
    if len(completed)!=args.count:
        dump(case/'failed_requests.json',[r for r in records if not r['success']])
        raise RuntimeError(f'{len(completed)}/{args.count} completed; see client_events.jsonl')
    t0=min(r['start'] for r in completed);t1=max(r['end'] for r in completed);duration=t1-t0
    cached=sum(r['meta'].get('cached_tokens',0) for r in completed)
    input_tokens=sum(r['meta']['prompt_tokens'] for r in completed)
    verify=sum(r['meta'].get('spec_verify_ct',0) for r in completed)
    row={**{k:v for k,v in cfg.items() if k!='server_manifest'},'completed':len(completed),'failed_requests':0,
         'total_input_tokens':input_tokens,'total_cached_tokens':cached,'cache_ratio':cached/input_tokens,
         'output_throughput':args.output*len(completed)/duration,'input_throughput':input_tokens/duration,
         'duration':duration,'mean_ttft_ms':statistics.mean(r['ttft_ms'] for r in completed),
         'p99_ttft_ms':percentile([r['ttft_ms'] for r in completed],0.99),
         'mean_tpot_ms':statistics.mean(r['tpot_ms'] for r in completed),
         'mean_e2e_latency_ms':statistics.mean(r['e2e_ms'] for r in completed),
         'measured_accept_length':args.output*len(completed)/verify if verify else None,
         **monitor.summarize(t0,t1)}
    visible=[r['visible_ttft_ms'] for r in completed if r['visible_ttft_ms'] is not None]
    token=[r['token_ttft_ms'] for r in completed if r['token_ttft_ms'] is not None]
    row.update(mean_visible_ttft_ms=statistics.mean(visible) if visible else None,
               visible_ttft_observed_requests=len(visible),mean_token_ttft_ms=statistics.mean(token) if token else None,
               token_ttft_observed_requests=len(token),
               max_send_lag_ms=max(r['send_lag_ms'] for r in completed))
    row['cache_reporting_requests'] = sum(type(r['meta'].get('cached_tokens')) is int for r in completed)
    row['cache_target_met'] = (row['cache_reporting_requests']==len(completed) and 0.88<=row['cache_ratio']<=0.91)
    dump(case/'case_summary.json',row)
    if not row['cache_target_met'] and not args.report_cache_target:raise RuntimeError(f'Actual cache hit fraction outside90% tolerance: {row["cache_ratio"]}')
    print(json.dumps(row,ensure_ascii=False),flush=True);return row

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=int,nargs='+',default=[64000,75000,128000])
    p.add_argument('--rates',type=float,nargs='+',default=[2,4,6]);p.add_argument('--output',type=int,default=1024)
    p.add_argument('--count',type=int,default=384);p.add_argument('--prefix-pct',type=float,default=90)
    p.add_argument('--seed',type=int,default=201);p.add_argument('--timeout',type=int,default=1800)
    p.add_argument('--report-cache-target',action='store_true',help='Retain completed workloads and report whether the measured hit fraction meets the task-9 target.')
    args=p.parse_args()
    if any(v<=0 for v in args.inputs+args.rates) or args.output<2 or args.count<2 or not 0<args.prefix_pct<100:p.error('Invalid workload')
    manifest=json.loads((RUN/'run_manifest.json').read_text());assert manifest['profile']=='pd'
    assert manifest['P_RADIX_CACHE']=='1','90% P prefix reuse requires the P radix cache'
    assert manifest['D_RADIX_CACHE'] in ('0','1'),'D Radix expectation must be explicit'
    model_config=json.loads((Path(os.environ['MODEL_PATH'])/'config.json').read_text())
    vocab=model_config.get('vocab_size',model_config.get('text_config',{}).get('vocab_size',0))
    assert vocab>=5000,'Benchmark token IDs must be valid for this model'
    stage=RUN/'pd_matrix';stage.mkdir(exist_ok=False)
    for role,key in [('prefill','P1_URL'),('prefill2','P2_URL'),('decode','D_URL')]:
        info=request(os.environ[key],'/server_info');dump(stage/f'server_info_{role}.json',info)
        settings=info.get('server_args',info)
        # V4.1 on 2406 resolves bounded replay on both roles, independently of D Radix.
        assert settings['enable_decoder_swa_bounded_replay'] is True, f'Replay setting mismatch for {role}'
        if role!='decode':assert settings['disable_radix_cache'] is False,'P Radix must remain enabled'
        if role=='decode':
            assert settings['attn_dp_size']==16, 'D must expose all 16 DP ranks'
            expected_radix=manifest['D_RADIX_CACHE']=='1'
            assert bool(settings.get('disaggregation_decode_enable_radix_cache',False))==expected_radix,'D Radix differs from manifest'
            assert settings['disable_radix_cache']==(not expected_radix),'D Radix disable flag differs from manifest'
    result={'manifest':manifest,'cases':[],'started_at':time.time()}
    for target in args.inputs:
        for rate in args.rates:
            row=asyncio.run(run_case(args,target,rate,stage,manifest));result['cases'].append(row)
            dump(stage/'summary.json',result)
    result['completed_at']=time.time();dump(stage/'summary.json',result)
if __name__=='__main__':main()
