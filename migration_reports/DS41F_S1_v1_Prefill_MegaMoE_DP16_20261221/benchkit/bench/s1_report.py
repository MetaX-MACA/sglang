"""Summarize the S1 matrix using the measured client intervals, excluding warmups."""
import csv
import json
import math
from pathlib import Path
import statistics as st
import sys

out=Path(sys.argv[1]).resolve()
phase = sys.argv[2] if len(sys.argv) > 2 else "all"
assert phase in ("short", "long", "all")
root=Path(__file__).resolve().parents[1]
modes = ("d-only", "pd") if "--skip-p-only" in sys.argv[3:] else ("p-only", "d-only", "pd")
def read(p):
    return json.loads(p.read_bytes())
def events(p):
    with p.open() as f:
        return [json.loads(line) for line in f]
def p99(xs):
    return st.quantiles(xs,n=100,method="inclusive")[-1]
def fmt(x,n=2):
    return "—" if x is None else f"{x:,.{n}f}"
def write_csv(name, rows):
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with (out/name).open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=columns)
        w.writeheader();w.writerows(rows)

short=[]
rounds=[]
long=[]
for mode in modes:
    for bs in [16,32,64,128,256]:
        d=out/"short"/mode/"results"/f"{mode}_bs{bs}"
        if not (d/"metadata.json").exists(): continue
        r=[]; lat=[]; tp=[]; accepted=[]
        for datum in read(d/"metadata.json")["repetitions"]:
            if datum.get("completed")!=bs: continue
            ev=events(d/datum["client_events_file"]); assert len(ev)==bs
            dt=datum["formal_last_monotonic"]-datum["formal_first_monotonic"]
            rr=[(e["first_token_monotonic"]-e["start_monotonic"])*1000 for e in ev]
            tt=[(e["end_monotonic"]-e["first_token_monotonic"])*1000/(e["output_tokens"]-1) for e in ev if e["output_tokens"]>1]
            verify=sum((e.get("spec_verify_ct") or 0) for e in ev)
            output=sum(e["output_tokens"] for e in ev)
            native=json.loads((d/datum["native_file"]).read_text().splitlines()[0])
            native_output = native["total_output_tokens"]/native["latency"] if mode!="p-only" else output/dt
            row=dict(mode=mode,bs=bs,round=datum["repeat"],n=bs,ttft_ms=st.mean(rr),p99_ttft_ms=p99(rr),
                     tpot_ms=st.mean(tt) if tt else None,input_tps=sum(e["input_tokens"] for e in ev)/dt,
                     output_tps=native_output,wall_output_tps=output/dt,official_latency_s=native["latency"],formal_seconds=dt,formal_start_s=datum["formal_first_monotonic"],formal_end_s=datum["formal_last_monotonic"],accept_length=output/verify if verify else None)
            r.append(row);lat.extend(rr);tp.extend(tt)
            if verify: accepted.extend([output,verify])
        if len(r)!=3: continue
        rounds.extend(r)
        short.append(dict(mode=mode,bs=bs,n=3*bs,ttft_ms=st.mean(lat),p99_ttft_ms=p99(lat),
                          tpot_ms=st.mean(tp) if tp else None,input_tps=st.mean(i["input_tps"] for i in r),
                          output_tps=st.mean(i["output_tps"] for i in r),
                          accept_length=sum(accepted[::2])/sum(accepted[1::2]) if accepted else None))
for mode in modes:
    for length in [64000,75000,128000]:
        for rate in [2,4,6]:
            d=out/"long"/mode/f"in{length}_out{1 if mode=='p-only' else 1024}_r{rate}"
            if not (d/"matrix-result.json").exists(): continue
            v=read(d/"matrix-result.json")
            p=d/v["raw_dir"] if Path(v["raw_dir"]).is_absolute() else out/"long"/v["raw_dir"]
            ev=[x for x in events(p/"client_events.jsonl") if x["event"]=="end" and not x["warmup"]]
            assert len(ev)==384 and all(x["success"] for x in ev)
            # Per-request token deltas allow separate cache hit verification on real P paths.
            ratio=v.get("cache_ratio",v.get("reported_cache_ratio")) if mode!="d-only" else None
            ncache=sum(x.get("meta",{}).get("cached_tokens")==length*90//100//256*256 for x in ev) if ratio is not None else None
            z=v.get("ttft_ms") or {}; t=v.get("tpot_ms") or {}
            long.append(dict(mode=mode,input_tokens=length,rate=rate,n=len(ev),ttft_ms=v.get("mean_ttft_ms",z.get("mean")),
                p99_ttft_ms=p99([e["ttft_ms"] for e in ev]),tpot_ms=v.get("mean_tpot_ms",t.get("mean")),
                input_tps=v["input_throughput"],uncached_input_tps=v["input_throughput"]*(1-ratio) if ratio is not None else None,
                output_tps=v["output_throughput"],cache_ratio=ratio,exact_prefix_requests=ncache,
                accept_length=v.get("measured_accept_length")))
if phase in ("short", "all"):
    if len(short) != 5 * len(modes):
        raise SystemExit(f"Expected {5 * len(modes)} short cells, got {len(short)}")
    write_csv("short-rounds.csv", rounds)
    write_csv("short.csv", short)
if phase in ("long", "all"):
    if len(long) != 9 * len(modes):
        raise SystemExit(f"Expected {9 * len(modes)} long cells, got {len(long)}")
    write_csv("long.csv", long)
f = events(out / "flush-cache.jsonl")
assert all(e["status"] == 200 for e in f)
if phase == "all":
    assert len(f) == 12
