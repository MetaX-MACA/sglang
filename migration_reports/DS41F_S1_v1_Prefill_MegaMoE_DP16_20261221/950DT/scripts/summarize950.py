"""Replay the steady-state selection from immutable per-rank snapshots and token traces, excluding warmups."""
import csv,math,hashlib,statistics as st,os,re,sys,io,json,tarfile,time
from bisect import bisect_right as bisect
from pathlib import Path
home=Path.cwd().resolve()
assert home.name=='cmp950'
load=lambda p:json.loads(p.read_bytes())
sha=lambda x:hashlib.sha256(x).hexdigest()
def filehash(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
expected=sha(b'['+b'63,67,71,73,'*(25000-1)+b'79,83,89,97]')
def snapshot(folder,dp,bs):
    obj=load(folder/'summary.json')
    assert obj['bs']==bs and obj['offered']==dp*bs
    metrics=folder/'concurrency.jsonl'
    samples=[json.loads(v) for v in metrics.read_bytes().splitlines()]
    ranks=set(map(str,range(dp)))
    full=[x for x in samples if set(x.get('running_by_dp',{}))==ranks]
    assert full
    peak=max(x['running_total'] for x in full)
    top=max(max(x['running_by_dp'].values()) for x in full)
    requests=folder/'requests.jsonl'
    raw=[]
    with requests.open('rb') as f:
        for line in f:
            x=json.loads(line)
            assert x['rank']==x['observed_rank']==x['index']%dp
            assert x['input_sha256']==expected
            t,n=zip(*x['trace'])
            assert n[-1]==1024 and x['completion_tokens']==1024
            assert all(a<b for a,b in zip(n,n[1:])) and all(a<=b for a,b in zip(t,t[1:]))
            raw.append((x['index'],x['observed_rank'],t,n,x['verify'],x['ttft_ms'],x['tpot_ms']))
    assert len(raw)==obj['completed']
    valid=obj.get('fixed') is not None
    w=obj['fixed'] or {}
    label=dict(job=folder.parents[1].name,bs=bs,rep=obj['rep'])
    for obs in samples:
        stamp=obs['t']
        window_sample=bool(w) and w['start']<=stamp<=w['end']
        concurrency.append(dict(**label,t=stamp,in_window=window_sample,observed=obs.get('observed_dp_count'),total=obs.get('running_total'),queue=obs.get('queue_total'),error=obs.get('error'),**{'rank_'+str(j):obs.get('running_by_dp',{}).get(str(j)) for j in range(dp)}))
    for i,rank,t,n,verify,ttft,tpot in raw:
        lo=n[bisect(t,w['start'])-1] if w else None
        hi=n[bisect(t,w['end'])-1] if w else None
        requests_out.append(dict(**label,idx=i,rank=rank,output_tokens=n[-1],verify=verify,ttft_ms=ttft,tpot_ms=tpot,left=lo,right=hi,delta=(hi-lo) if w else None))
    result=dict(bs=bs,rep=obj['rep'],warmup=obj['rep']==0,offered=bs*dp,completed=len(raw),errors=obj['errors'],fixed=valid,peak=peak,peak_per_rank=top,reason=obj['reason'],tau=obj.get('verify_tokens_per_step'),mean_ttft_ms=obj.get('ttft_ms'),mean_tpot_ms=obj.get('tpot_ms'),e2e_tps=obj.get('e2e_tps'),input_sha256=expected,trace_sha256=filehash(requests),concurrency_sha256=filehash(metrics))
    if len(raw)==bs*dp:
        assert not obj['errors'] and sorted(x[0] for x in raw)==list(range(bs*dp))
        assert math.isclose(result['tau'],bs*dp*1024/sum(x[4] for x in raw))
        assert abs(result['tau']-3.25)<0.15
        assert math.isclose(result['mean_ttft_ms'],st.mean(x[5] for x in raw)) and math.isclose(result['mean_tpot_ms'],st.mean(x[6] for x in raw))
    if valid:
        assert len(raw)==bs*dp and top==bs and peak==bs*dp
        win=obj['fixed']
        s,e=win['start'],win['end']
        window=[x for x in samples if s<=x['t']<=e]
        assert len(window)==win['samples'] and len(window)>=4 and e-s>=1.5
        assert all(set(x['running_by_dp'])==ranks and set(x['running_by_dp'].values())=={bs} and x['running_total']==bs*dp for x in window)
        assert max(y['t']-x['t'] for x,y in zip(window,window[1:]))<=1
        nout=0;left=[];right=[]
        for i,rank,t,n,verify,ttft,tpot in raw:
            a,b=n[bisect(t,s)-1],n[bisect(t,e)-1]
            assert 128<=a<b<=895,(a,b)
            nout+=b-a
            left.append(a);right.append(b)
        assert win['tokens']==nout and math.isclose(win['output_tps'],nout/(e-s),rel_tol=1e-11)
        # Each DP rank serves one logical GPU. Two C600U dies share a physical card.
        result.update(window_start=s,window_end=e,samples=len(window),steady_s=e-s,steady_tokens=nout,min_left=min(left),max_right=max(right),system_tps=nout/(e-s),logical_gpu_tps=nout/(e-s)/dp,card_tps=nout/(e-s)/(dp//2),user_tps=nout/(e-s)/dp/bs)
    return result
services=[];rounds=[];points=[]
requests_out=[];concurrency=[]
def one(folder):
    settings=(folder/'settings').read_text().split()
    name,dp,cap,mem,seq=settings
    dp,cap,mem=int(dp),int(cap),float(mem)
    assert 'no process found' in (folder/'gpu-final.log').read_text()
    rc=int((folder/'exit-code').read_text())
    proof=load(folder/'checked.json') if (folder/'checked.json').exists() else {}
    head=dict(job=folder.name,variant=name,dp=dp,rank_cap=cap,mem_fraction=mem)
    log=folder/'service/decode.log'
    info=dict(**head,path=str(folder),exit_code=rc,server_proof=proof,release_sha256=filehash(folder/'gpu-final.log'))
    if log.exists():
        info['decode_sha256']=filehash(log)
        s=log.read_text(errors='ignore')
        info['memory']=[x[:480] for x in s.splitlines() if ' DP0 TP0 ' in x and any(k in x for k in ['Load weight end.', 'DSV4 memory calculation:', 'DSV4 pool sizes:', 'Memory pool end.', 'graph end. bs=', 'max_total_num_tokens='])][:15]
        info['running']={str(bs):s.count(f'#running-req: {bs},') for bs in [8,16,32,64,128]}
        info['health_failures']=s.count("Health check failed. Server")
        info['faults']=[x[:260] for x in s.splitlines() if any(err in x for err in ['RuntimeError:','OutOfMemoryError:', 'failed to create memory handle', 'Scheduler hit an exception', 'AssertionError:'])][-7:]
        info['max_total_num_tokens']=sorted(set(map(int,re.findall(r'max_total_num_tokens=(\d+),',s))))
        if rc:
            lines=s.splitlines()
            mark=next((i for i,ln in enumerate(lines) if re.search(r'(torch.OutOfMemoryError|^RuntimeError:|^AssertionError:|^ValueError:)',ln)),None)
            if mark is not None:info['first_error']=[ln[:400] for ln in lines[max(0,mark-13):mark+1]]
            info['capture_status']=[ln[-240:] for ln in lines if 'Capturing batches (bs=' in ln][:2]
            info['sizing']=[ln[:480] for ln in lines if ' DP0 TP0 ' in ln and 'DSV4 memory calculation:' in ln][:1]
    if rc:info['run_tail']=(folder/'run.log').read_text(errors='ignore')[-1000:]
    services.append(info)
    for bs in map(int,seq.split(',')):
        rec=[]
        for i in range(4):
            f=folder/'results'/f'bs{bs}-r{i}'
            if not (f/'summary.json').is_file():continue
            q=snapshot(f,dp,bs)
            q.update(physical_cards=dp//2,bs_per_rank=bs,requests_per_card=2*bs)
            assert q['rep']==i
            rounds.append(dict(**head,**q))
            rec.append(q)
        formal=[q for q in rec if not q['warmup'] and q['fixed']]
        ok=len(formal)==3 and len(rec)==4 and rec[0]['fixed']
        data=dict(**head,bs=bs,valid=ok,formal_rounds=len(formal),observed_peak=max((z['peak'] for z in rec),default=0),peak_per_rank=max((z['peak_per_rank'] for z in rec),default=0),requests=sum(z['completed'] for z in formal),reason='' if ok else next((z['reason'] for z in rec if z['reason']), 'incomplete or stopped'))
        if ok:
            assert proof and len(proof['ranks'])==dp
            for k in ['system_tps','logical_gpu_tps','card_tps','user_tps','mean_ttft_ms','mean_tpot_ms','tau','e2e_tps']:
                data[k]=st.mean(x[k] for x in formal)
            data['min_card_tps']=min(x['card_tps'] for x in formal)
            data['max_card_tps']=max(x['card_tps'] for x in formal)
            data['min_logical_gpu_tps']=min(x['logical_gpu_tps'] for x in formal)
            data['max_logical_gpu_tps']=max(x['logical_gpu_tps'] for x in formal)
        data.update(physical_cards=dp//2,bs_per_rank=bs,requests_per_card=2*bs)
        points.append(data)
        print(folder.name,bs,len(formal),data['observed_peak'],round(data.get('card_tps',0),3),data['reason'][:84],flush=True)
for raw in (home/'jobs').read_text().splitlines():
    folder=Path(raw.split()[0]).resolve()
    assert folder.parent==home
    if (folder/'exit-code').is_file():one(folder)
files={}
def addcsv(name,rows):
    x=io.StringIO()
    w=csv.DictWriter(x,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n')
    w.writeheader();w.writerows(rows);files[name]=x.getvalue().encode('utf-8-sig')
addcsv('rounds.csv',rounds);addcsv('points.csv',points)
addcsv('requests.csv',requests_out);addcsv('concurrency.csv',concurrency)
files['services.json']=(json.dumps(services,indent=2)+'\n').encode()
if (home/'release.log').exists():files['release.log']=(home/'release.log').read_bytes()
files['checksums.txt']=''.join(sha(b)+'  '+k+'\n' for k,b in sorted(files.items())).encode()
with tarfile.open('run-evidence.tgz','w:gz') as t:
    for k,b in files.items():
        a=tarfile.TarInfo(k);a.size=len(b);t.addfile(a,io.BytesIO(b))
print('checked',len(services),'deployments',len(rounds),'rounds',len(points),'points',sum(x['valid'] for x in points),'valid')
