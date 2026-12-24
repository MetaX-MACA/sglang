"""Compare the 2406 32k matrix with the published 2404 column of the S1 report."""
import csv
import json
from pathlib import Path
from statistics import mean, quantiles
import sys

out=Path(sys.argv[1]).resolve()
def load(p):
    return json.loads(p.read_bytes())
def events(p):
    return [json.loads(l) for l in p.read_text().splitlines()]
def csv_rows(name):
    with (out/name).open(encoding="utf-8-sig") as f: return list(csv.DictReader(f))
def pct(a,b):
    return 100*(b/a-1)
def rate(x):
    return f"{x:+.2f}%"
def f(x,decimals=1):
    return f"{x:,.{decimals}f}"

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'bench'))
groups={}
labels={'pd':'真实 PD','d-only':'D-only','p-only':'P-only'}
for r in csv_rows(here/'history.csv'):
    size,role=r['size'],r['mode']
    point=tuple(int(x) for x in r['point'].split(' / '))
    base={k[:-5]:float(v) for k,v in r.items() if k.endswith('_base') and v}
    title=labels[role]+(' 短文本' if size=='short' else ' 长文本')
    head=['BS' if size=='short' else '输入 / 请求每秒',('逻辑输入' if role=='p-only' else '输出')+' tok/s','吞吐变化','平均 TTFT (s)','P99 TTFT (s)']
    if role!='d-only':head.append('新增输入 tok/s')
    if role!='p-only':head+=['平均 TPOT (ms)','P99 TPOT (ms)','D 并发均值 / 峰值']
    groups.setdefault((size,role),(title,head,[]))[2].append((point,base))
sc={(r['mode'],int(r['bs'])):r for r in csv_rows('short.csv')}
lc={(r['mode'],int(r['input_tokens']),int(r['rate'])):r for r in csv_rows('long.csv')}
numbers=[]; tables=[]
def pair(k,row,dec):
    return f"{f(row[k+'_base'],dec)} → {f(row[k+'_current'],dec)}"
for (size,role),(title,head,rows) in groups.items():
    tables+=['### '+title,'','| '+' | '.join(head)+' |','|'+'|'.join(['---']+['---:']*(len(head)-1))+'|']
    for point,base in rows:
        if size=='short':
            bs=point[0]; csvrow=sc[role,bs]; n=int(csvrow['n'])
            case=out/'short'/role/'results'/f'{role}_bs{bs}'
            pieces=load(case/'metadata.json')['repetitions']
            tpot=[]; new=[]; concurrency=[]
            for rep in pieces:
                ev=events(case/rep['client_events_file'])
                dt=rep['formal_last_monotonic']-rep['formal_first_monotonic']
                if role!='d-only':
                    new.append(sum(e['input_tokens']-(e.get('cached_tokens') or 0) for e in ev)/dt)
                if role!='p-only':
                    tpot.extend((e['end_monotonic']-e['first_token_monotonic'])*1000/(e['output_tokens']-1) for e in ev)
                    concurrency.append(rep['d_concurrency'])
        else:
            length,rps=point;csvrow=lc[role,length,rps];n=int(csvrow['n'])
            case=out/'long'/role/f"in{length}_out{1 if role=='p-only' else 1024}_r{rps}"
            v=load(case/'matrix-result.json')
            ev=[e for e in events(out/'long'/v['raw_dir']/'client_events.jsonl') if e['event']=='end' and not e['warmup']]
            assert len(ev)==n==384
            if role!='d-only': assert int(csvrow['exact_prefix_requests'])==384, (role, point, csvrow)
            new=[float(csvrow['uncached_input_tps'])] if role!='d-only' else []
            tpot=[] if role=='p-only' else [(e['e2e_ms']-e['ttft_ms'])/(e['meta']['completion_tokens']-1) for e in ev]
            concurrency=[v] if role=="pd" else []
            if role=="d-only":
                from pd_concurrency import ConcurrencyMonitor
                rec=v["d_concurrency"]
                monitor=ConcurrencyMonitor("",out/"long"/v["raw_dir"]/rec["raw"])
                concurrency=[monitor.summarize(rec["window_start"],rec["window_end"])]
        cur=dict(tps=float(csvrow['input_tps' if role=='p-only' else 'output_tps']),
                 ttft=float(csvrow['ttft_ms'])/1000,p99ttft=float(csvrow['p99_ttft_ms'])/1000)
        if new:cur['new']=mean(new)
        if tpot:
            cur['tpot']=mean(tpot);cur['p99tpot']=quantiles(tpot,n=100,method='inclusive')[-1]
        if concurrency:
            cur['d_mean']=sum(v['d_running_request_seconds'] for v in concurrency)/sum(v['formal_window_seconds'] for v in concurrency)
            cur['d_peak']=max(v['d_running_peak'] for v in concurrency)
        assert set(base)==set(cur),(size,role,point,base,cur)
        label=' / '.join(map(str,point))
        row=dict(size=size,mode=role,point=label,requests=n)
        for k in base:
            row.update({k+'_base':base[k],k+'_current':cur[k],k+'_delta_pct':pct(base[k],cur[k])})
        numbers.append(row)
        cells=[label,pair('tps',row,1),rate(row['tps_delta_pct']),pair('ttft',row,3),pair('p99ttft',row,3)]
        if new:cells.append(pair('new',row,1))
        if tpot:
            cells+= [pair('tpot',row,2),pair('p99tpot',row,2)]
            cells.append(f"{f(base['d_mean'],2)} / {f(base['d_peak'],0)} → {f(cur['d_mean'],2)} / {f(cur['d_peak'],0)}")
        tables.append('| '+' | '.join(cells)+' |')
    tables.append('')
assert len(numbers)==42 and sum(r['requests'] for r in numbers)==14832
with (out/'S1_COMPARISON.csv').open('w',encoding='utf-8-sig',newline='') as s:
    w=csv.DictWriter(s,lineterminator='\n',fieldnames=list(dict.fromkeys(k for row in numbers for k in row)));w.writeheader();w.writerows(numbers)
summary=['| 模式及吞吐指标 | 短文本变化范围（5 点） | 长文本变化范围（9 点） | 吞吐上升点数 |','|---|---:|---:|---:|']
for role,label in [('pd','真实 PD 输出'),('p-only','P-only 逻辑输入'),('d-only','D-only 输出')]:
    subset=[r for r in numbers if r['mode']==role]
    ranges=[]
    for sz in ('short','long'):
        vals=[r['tps_delta_pct'] for r in subset if r['size']==sz]
        ranges.append(rate(min(vals))+' 至 '+rate(max(vals)))
    summary+=['| '+' | '.join([label,*ranges,f"{sum(r['tps_delta_pct']>0 for r in subset)}/14"])+' |']
fixed=load(out/'fixed/fixed-bs-summary.json')
ref={1:(1848.71,201.50,8.62,13.58),2:(3176.61,292.78,10.02,27.10),
     4:(5135.07,547.36,12.28,54.30),8:(7427.96,743.16,16.92,111.55)}
ft=['## 64K D-only 固定每 rank BS','','每档预热 1 轮后正式测 3 轮，共 720 个正式请求。只启动 D，16 个 rank 对应 8 张 C600U 物理卡，每物理卡的并发数为每 rank BS 的两倍，固定输出 1,024 tokens。稳态区间要求全部请求已输出 128 至 895 tokens，连续至少 4 个采样点且跨度至少 1.5 秒。','',
    '| 每 rank BS | 每轮请求 | 稳态输出 tok/s | 吞吐变化 | 平均 TTFT (ms) | 平均 TPOT (ms) | 并发均值 / 峰值 | 实测接受长度 |',
    '|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in fixed:
    bs=r['bs']
    t,tt,tp,avg=ref[bs]
    ft.append(f"| {bs} | {16*bs} | {t:,.2f} → {r['output_tps']:,.2f} | {rate(pct(t,r['output_tps']))} | {tt:.2f} → {r['ttft_ms']:.2f} | {tp:.2f} → {r['tpot_ms']:.2f} | {avg:.2f} / {16*bs} → {r['full_mean']:.2f} / {r['full_peak']} | {r['accept_length']:.3f} |")
header=['# DS41F 2406 分支 Base 复测','',
    '下表按历史 2404 Base → 2406 实测排列。历史值来自 20261221 报告的 Base 列，服务源码为 f792c1c353。变化率按本次原始测量值除以历史展示值减一计算。','',
    '2406 使用 0215776cc0，主矩阵共 42 点、14,832 个正式请求。短文本输入 1,024，每点 3 轮。长文本每点 384 个请求，每个输入长度开始前 flush 一次，P 路径按 256 对齐检查共享前缀。P-only 报逻辑输入吞吐，PD 和 D-only 报输出吞吐。','',
    '1017 权重，2P1D，P 为 TP8/CP8、共享 Engram、关闭 HiCache，D 为 TP16/EP16/attention-DP16。FP8 KV、W128、Mega-mHC，DSPARK 3+1 模拟接受 3.25。历史 Base 为 DSPARK 5+1、模拟接受 4、P 开启 HiCache。短文本 D 静态显存比例 0.72，最大请求 512，graph BS 32。长文本与固定 BS 依次为 0.85、128、8。','',
    '本轮 P 分块从 16,384 调为 32,768，仅 P 使用 expandable segments 并对 KV 池单独关闭。P、D 均开启 DeepGEMM 和 overlap。W128 排除前三个 MTP 的 P Attention 和 D WKV。容器和启动参数同时变化，无法把吞吐变化单独归因于其中一项。','']
(out/'S1_COMPARISON.md').write_text('\n'.join(header+summary+['','## 主矩阵','']+tables+ft)+'\n')
