from pathlib import Path
import json
import time
from urllib.request import ProxyHandler,build_opener

def counters(stage,label,edge,endpoints):
    out=stage/'counter-windows';out.mkdir(exist_ok=True)
    result={}
    for role,port in endpoints.items():
        with build_opener(ProxyHandler({})).open(f'http://127.0.0.1:{port}/metrics',timeout=20) as f:
            lines=f.read().decode().splitlines()
        result[role]={'wall_time':time.time(),'rows':[row for row in lines if row.startswith(('sglang:generation_tokens_total{','sglang:prompt_tokens_total{','sglang:num_requests_total{'))]}
    (out/f'{label}-{edge}.json').write_text(json.dumps(result,indent=2)+'\n')


def decode_output(stage, label, size, formal_seconds, output_tokens):
    folder = stage / 'counter-windows'
    counts = []
    for edge in ('before', 'after'):
        rows = json.loads((folder / f'{label}-{edge}.json').read_text())['D']['rows']
        streaming = [row for row in rows if row.startswith('sglang:generation_tokens_total{')
                     and 'engine_type="decode"' in row and 'is_streaming="true"' in row]
        # A fresh process can have no streaming counter before its first request.
        counts.append(sum(int(float(row.rsplit(' ', 1)[1])) for row in streaming))
    warmup = 0
    if size == 'long':
        events, = (stage / 'results' / label).rglob('client_events.jsonl')
        for line in events.open():
            event = json.loads(line)
            if event['event'] == 'end' and event['success'] and event['warmup']:
                warmup += event['meta']['completion_tokens']
    delta = counts[1] - counts[0]
    matches = delta == output_tokens + warmup
    return dict(before=counts[0], after=counts[1], delta=delta, warmup=warmup,
                formal_tokens=output_tokens, formal_seconds=formal_seconds,
                matches_client=matches, tokens_per_second=output_tokens/formal_seconds if matches else None)
