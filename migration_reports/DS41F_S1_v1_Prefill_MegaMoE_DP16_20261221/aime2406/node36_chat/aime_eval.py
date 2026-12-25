"""Evaluate all 30 AIME 2026 problems with the original S1 generator and rule judge.

Use after aime_server.py starts the three services. This client uses only the
local router. No API keys, simulated acceptance, external judges or retries.
"""

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from aime_server import IP, PORTS, http, router_ready

ROOT = Path(__file__).resolve().parents[1]
TOOLS = Path(os.environ.get("AIME_TOOLS", ROOT / "aime_chat")).resolve()
DATA = TOOLS / "eval/data/aime_2026.jsonl"
FINGERPRINT = "904762d0e373e6489d1225ff5e2c4dfc94d2f87d4b06482deff268294b53a024"


def load(path):
    return json.loads(path.read_bytes())


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def check(service, out):
    if not (service / "ready").is_file() or load(service / "ports.json") != PORTS:
        raise ValueError("Use a ready node36 AIME deployment")
    audit = out / "service"
    audit.mkdir()
    devices = []
    configs = {}
    roles = ("p1", "p2", "decode")
    for role in roles:
        launch = load(service / role / "launch.json")
        env, cmd = launch["env"], launch["cmd"]
        if (any(k.startswith("SGLANG_SIMULATE_ACC") for k in env)
                or env["FLASHMLA_DIAGNOSTICS"] != "0" or env["DS41_PREFILL_AUDIT"] != "0"
                or f"--host={IP}" not in cmd or f"--port={PORTS[role]}" not in cmd
                or "--speculative-num-draft-tokens=4" not in cmd):
            raise ValueError(f"Invalid {role} launch")
        assert env["MX_ENABLE_DEEP_GEMM_OPS"]=="1"
        assert "--disable-overlap-schedule" not in cmd
        if role=="decode":
            assert not {"PYTORCH_ALLOC_CONF","PYTORCH_CUDA_ALLOC_CONF","SGLANG_KV_CACHE_NON_EXPANDABLE"}.intersection(env)
        else:
            assert env["PYTORCH_ALLOC_CONF"]=="expandable_segments:True"
            assert env["SGLANG_KV_CACHE_NON_EXPANDABLE"]=="1"
        devices.extend(map(int, env["MACA_VISIBLE_DEVICES"].split(",")))
        config = json.loads(http(PORTS[role], "server_info", timeout=40))
        cfg = config.get("server_args", config)
        expected = dict(
            disable_overlap_schedule=False,
            dp_size=1, context_length=262144, kv_cache_dtype="fp8_e4m3",
            speculative_algorithm="DSPARK", speculative_dspark_block_size=3,
            disaggregation_transfer_backend="mooncake",
        )
        if role == "decode":
            expected.update(tp_size=16, attn_dp_size=16, ep_size=16, disaggregation_mode="decode")
        else:
            expected.update(tp_size=8, attn_dp_size=1, ep_size=1, enable_prefill_cp=True,
                            chunked_prefill_size=32768, disaggregation_mode="prefill")
        for key, value in expected.items():
            if cfg.get(key) != value:
                raise ValueError((role, key, cfg.get(key), value))
        configs[role] = [cfg["model_path"], cfg["version"], launch["runtime"]["version"]]
        dump(audit / f"{role}.environment.json", env)
        dump(audit / f"{role}.server_info.json", config)
    if sorted(devices) != list(range(32)) or len(set(map(tuple, configs.values()))) != 1:
        raise ValueError("Mismatched AIME roles")
    model = configs["decode"][0]
    if Path(model).name != "DeepSeek-V4.1-Flash-1214":
        raise ValueError(model)
    if not router_ready():
        raise RuntimeError("AIME requires two healthy Prefill replicas and one Decode instance")
    print("AIME configurations", configs, flush=True)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("service", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=64)
    parser.add_argument("--round", type=int, choices=(1, 2, 3), default=1,
                        help="Use the S1 sampler's matching round index. Use a new directory per round.")
    parser.add_argument("--wait", type=int, default=0, help="Seconds to wait for the router")
    args = parser.parse_args()
    if args.jobs < 1 or args.wait < 0:
        parser.error("Invalid jobs or wait")
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != FINGERPRINT:
        raise ValueError("Unexpected AIME 2026 dataset")
    service = args.service.resolve()
    end = time.monotonic() + args.wait
    while not (service / "ready").exists() and time.monotonic() < end:
        if (service / "STOP").exists() or (service.parent / "exit.json").exists():
            raise RuntimeError("Service stopped during load")
        time.sleep(3)
    out = args.out.resolve()
    out.mkdir(mode=0o700, parents=True)
    model = check(service, out)
    endpoint = f"http://{IP}:{PORTS['router']}/v1"
    env = dict(os.environ)
    env.pop("BENCH_API_KEY", None)
    env.update(AIME_ENDPOINT=endpoint, EVAL_ROOT=str(out), AIME_ROUND=str(args.round),
               no_proxy=IP + ",localhost", NO_PROXY=IP + ",localhost",
               MACA_VISIBLE_DEVICES="-1", CUDA_VISIBLE_DEVICES="-1")

    def call(name, module, *args):
        cmd = [sys.executable, "-Bu", str(TOOLS / module), *map(str, args)]
        print(time.ctime(), name, flush=True)
        with (out / (name + ".log")).open("xb") as log:
            subprocess.run(cmd, cwd=out, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)

    call("budgets", "rounds.py", "budgets")
    result = out / f"round-{args.round}"
    call("generation", "eval/run_eval.py", "--bench", "aime", "--model-name", model,
         "--data-file", DATA, "--endpoint", endpoint, "--api-max-output", 147456,
         "--n-sample", 1, "--reasoning-effort", "max", "--jobs", args.jobs,
         "--out-dir", result)
    call("score", "eval/score.py", "--out-dir", result, "--judge", "rule")
    call("check", "rounds.py", "check", args.round)
    if args.round == 1:
        call("report", "rounds.py", "report", 1)
    else:
        # The original report command requires preceding rounds in the
        # same directory. Keep isolated deployments in separate directories.
        item = load(result / "verified.json")
        if item["round"] != args.round or item["total"] != 30:
            raise ValueError("Unexpected S1 round coverage")
        dump(out / "scores.json", dict(rounds=[item], correct=item["correct"],
                                       total=item["total"], mean_pass_at_1=item["correct"] / item["total"]))
    stats = load(out / "scores.json")
    rows = [json.loads(line) for line in (result / "raw_rank000.jsonl").read_text().splitlines()]
    lengths = [r["usage"]["completion_tokens"] for r in rows]
    scored = [json.loads(line) for line in (result / "scored.jsonl").read_text().splitlines()]
    stats.update(
        dataset_sha256=FINGERPRINT, model=model,
        completion_tokens=dict(total=sum(lengths), min=min(lengths), max=max(lengths),
                               median=statistics.median(lengths)),
        finish=dict(collections.Counter(r["finish_reason"] for r in rows)),
        incorrect=[r["task_id"] for r in scored if not r["correct"]],
    )
    dump(out / "verified-summary.json", stats)
    print("DONE", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
