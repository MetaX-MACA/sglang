"""Sample the sum of D num_running_reqs across all DP ranks over HTTP."""
import json
from pathlib import Path
import threading,time,urllib.request
from prometheus_client.parser import text_string_to_metric_families

class ConcurrencyMonitor:
    def __init__(self,url,output,period=0.5,expected_dp=16):
        self.url=url;self.output=Path(output);self.period=period;self.expected_dp=expected_dp
        self.stopped=threading.Event();self.ready=threading.Event();self.thread=None
        self.opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def start(self):
        self.thread=threading.Thread(target=self._run,daemon=True);self.thread.start()
        if not self.ready.wait(timeout=20):
            self.stop()
            raise RuntimeError('No complete D baseline sample before benchmark start')
    def stop(self):
        self.stopped.set();self.thread.join(timeout=15)
        if self.thread.is_alive():raise RuntimeError('D metrics sampler did not stop')
    def sample(self):
        with self.opener.open(self.url,timeout=5) as response:text=response.read().decode()
        selected={k:{} for k in ('running','queue','prealloc','transfer')}
        suffixes={'running':'num_running_reqs','queue':'num_queue_reqs',
                  'prealloc':'num_decode_prealloc_queue_reqs','transfer':'num_decode_transfer_queue_reqs'}
        for family in text_string_to_metric_families(text):
            for sample in family.samples:
                for key,suffix in suffixes.items():
                    if sample.name.endswith(suffix) and sample.labels.get('priority','')=='':
                        rank=int(sample.labels.get('dp_rank',sample.labels.get('tp_rank',-1)))
                        if rank in selected[key]:raise RuntimeError(f'Duplicate metric rank {key}/{rank}')
                        selected[key][rank]=float(sample.value)
        return {'t':time.perf_counter(),'wall_time':time.time(),
            **{k+'_by_dp':v for k,v in selected.items()},
            **{k+'_total':sum(v.values()) for k,v in selected.items()},
            'observed_dp_count':len(selected['running'])}
    def _run(self):
        with self.output.open('w') as f:
            while not self.stopped.is_set():
                begin=time.monotonic()
                try:row=self.sample()
                except Exception as e:row={'t':time.perf_counter(),'error':repr(e)}
                f.write(json.dumps(row)+'\n');f.flush()
                if 'error' not in row and row.get('observed_dp_count')==self.expected_dp:self.ready.set()
                self.stopped.wait(max(0,self.period-(time.monotonic()-begin)))
    def summarize(self,start,end):
        all_rows=[json.loads(line) for line in self.output.read_text().splitlines()]
        rows=[r for r in all_rows if 'error' not in r and r['observed_dp_count']==self.expected_dp]
        if not rows or end<=start:raise RuntimeError('Missing D metrics for all DP ranks')
        before=[r for r in rows if r['t']<=start]
        if not before:raise RuntimeError('Missing D baseline sample before the formal window')
        series=[dict(before[-1],t=start)]+[r for r in rows if start<r['t']<end]
        integral=sum((b['t']-a['t'])*a['running_total'] for a,b in zip(series,series[1:]))
        integral+=(end-series[-1]['t'])*series[-1]['running_total']
        return {'d_running_peak':max(r['running_total'] for r in series),
            'd_running_time_mean':integral/(end-start),'d_running_request_seconds':integral,
            'formal_window_seconds':end-start,'d_samples':len(series),
            'd_sample_interval_target':self.period,
            'd_max_sample_gap_seconds':max([b['t']-a['t'] for a,b in zip(series,series[1:])]+[end-series[-1]['t']]),
            'd_sample_errors':sum('error' in r for r in all_rows),
            'd_incomplete_rank_samples':sum('error' not in r and r['observed_dp_count']!=self.expected_dp for r in all_rows),
            'd_queue_peak':max(r['queue_total'] for r in series),
            'd_transfer_peak':max(r['transfer_total'] for r in series),
            'd_prealloc_peak':max(r['prealloc_total'] for r in series)}
