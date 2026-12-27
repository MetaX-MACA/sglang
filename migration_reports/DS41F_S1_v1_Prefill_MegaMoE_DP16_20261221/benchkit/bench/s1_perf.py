"""Run the historical short and long S1 matrices on an already-started local 2P1D service."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import aiohttp
from run_bench import flush_for_input_length
from s1_matrix import run_cell
from s1_clients import run as profile


async def main(out):
    root = Path(__file__).resolve().parents[1]
    plan = sys.argv[2]
    assert plan in ("short", "long")
    modes = ("pd", "d-only") if "--skip-p-only" in sys.argv[3:] else ("pd", "p-only", "d-only")
    service = out / ("service-" + plan)
    actual = json.loads((service / "decode/launch.json").read_text())["env"]
    assert actual["SGLANG_SIMULATE_ACC_METHOD"] == "match-expected" and float(actual["SGLANG_SIMULATE_ACC_LEN"]) == 3.25
    state=out/"progress.json"
    status=json.loads(state.read_text()) if state.exists() else {"completed": [], "flushed": []}
    def save():
        status["updated"] = time.strftime("%F %T")
        tmp = state.with_suffix(".tmp")
        tmp.write_text(json.dumps(status,indent=2)); tmp.replace(state)
    def done(key):
        status["completed"].append(key)
        status.pop("running",None)
        save()
    def running(key):
        status["running"]=key
        save()
        print(time.strftime("%T"), key, flush=True)
    env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    env["PYTHONPATH"]=os.pathsep.join((str(root/"bench"),env["PYTHONPATH"]))
    for role,port in profile.PORTS.items():
        env[role.upper()+"_URL"]=f"http://127.0.0.1:{port}"
    manifest=dict(profile="pd", P_RADIX_CACHE="1",D_RADIX_CACHE="0",P_DECODER_REPLAY="1",acceptance=3.25,cache_flush_policy="once_per_input_length")
    async with aiohttp.ClientSession(trust_env=False) as session:
        for length in ((1024,) if plan == "short" else profile.INPUTS):
            if length not in status["flushed"]:
                await flush_for_input_length(session,out/"flush-cache.jsonl","s1",length)
                status["flushed"].append(length); save()
            if length == 1024:
                for mode in modes:
                    for warm,groups in [(True,([128,256] if mode=="d-only" else [16])),(False,[16,32,64,128,256])]:
                        for bs in groups:
                            phase="warmup" if warm else "results"
                            key=f"short/{mode}/{phase}/{bs}"
                            if key in status["completed"]: continue
                            running(key)
                            folder=out/"short"/mode/phase
                            folder.mkdir(parents=True,exist_ok=True)
                            case=folder/f"{mode}_bs{bs}"
                            if case.exists(): case.rename(case.with_name(case.name+"-attempt-"+str(time.time_ns())))
                            cmd=[sys.executable,str(root/"bench/official_server.py"),mode,"--bs",str(bs),"--repetitions",str(1 if warm else 3),"--out-dir",str(folder)]
                            with (folder/f"bs{bs}.log").open("a") as stream:
                                subprocess.run(cmd,env=dict(env,S1_LENGTH_FLUSHED="1024"),stdout=stream,stderr=subprocess.STDOUT,check=True)
                            done(key)
                continue
            for role in modes:
                for rate in profile.RATES:
                    key=f"long/{length}/{role}/{rate}"
                    if key in status["completed"]: continue
                    running(key)
                    name=f"in{length}_out{1 if role=='p-only' else profile.OUTPUT}_r{rate}"
                    case=out/"long"/role/name
                    if case.exists(): case.rename(case.with_name(case.name+"-attempt-"+str(time.time_ns())))
                    data=run_cell(out/"long",env,role,length,rate,profile.COUNT,manifest)
                    (case/"matrix-result.json").write_text(json.dumps(data,indent=2))
                    done(key)
    completed = [k for k in status["completed"] if k.startswith(plan + "/")]
    assert len(set(completed)) == (6 * len(modes) + 1 if plan == "short" else 9 * len(modes))
    print(plan, "completed", flush=True)


if __name__=="__main__":
    asyncio.run(main(Path(sys.argv[1]).resolve()))
