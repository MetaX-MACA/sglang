"""Run the historical S1 long-input request-rate matrix on the current 2P1D service."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from s1_clients import run as profile


CLIENTS = Path(__file__).resolve().parent / "s1_clients"
ROLES = ("pd", "p-only", "d-only")


def verify_single(folder, role, length, count):
    data = profile.read_json(folder / "case_summary.json")
    if data["warmup_failed"] or data["succeeded"] != count or data["failed"]:
        raise RuntimeError(f"Incomplete {role} case: {folder}")
    with (folder / "client_events.jsonl").open() as events:
        starts = [row for line in events if (row := json.loads(line))["event"] == "start" and not row["warmup"]]
    starts.sort(key=lambda row: int(row["rid"].rsplit("_", 1)[1]))
    if len(starts) != count or any(row["input_tokens"] != length for row in starts):
        raise RuntimeError(f"Unexpected {role} requests: {folder}")
    digests = [row["input_sha256"] for row in starts]
    data["input_digest"] = hashlib.sha256(json.dumps(digests).encode()).hexdigest()
    if role == "p-only":
        ratio = data["reported_cache_ratio"]
        data["cache_target_met"] = data["reported_cache_requests"] == count and ratio is not None and 0.88 <= ratio <= 0.91
    return data


def run_cell(out, common_env, role, length, rate, count, manifest):
    output = 1 if role == "p-only" else profile.OUTPUT
    name = f"in{length}_out{output}_r{rate}"
    case = out / role / name
    case.mkdir(parents=True)
    env = dict(common_env, RUN_DIR=str(case))
    if role == "pd":
        raw = case / "pd_matrix" / name
        profile.write_json(case / "run_manifest.json", manifest)
        client_args = ["pd_matrix.py", "--inputs", str(length), "--rates", str(rate),
                       "--output", str(output), "--count", str(count), "--prefix-pct", str(profile.PREFIX_PCT),
                       "--seed", str(profile.SEED), "--report-cache-target"]
        profile.capture_metrics(case, "before", env)
    else:
        raw = case / f"{role}_{name}"
        client_args = ["single.py", role, "case", str(length), str(rate), "--run-dir", str(case),
                       "--count", str(count), "--warmup", "2", "--no-flush-cache",
                       "--p1-url", env["P1_URL"], "--p2-url", env["P2_URL"], "--d-url", env["D_URL"]]
    cmd = [sys.executable, str(CLIENTS / client_args[0]), *client_args[1:]]
    log = case / "client.log"
    print(f"Running {role} {length} tokens at {rate} req/s. Log: {log}", flush=True)
    with log.open("x") as stream:
        try:
            subprocess.run(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=2500, check=True)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            raise RuntimeError(f"{role} {name} failed; see {log}") from error
    if role == "pd":
        data = profile.verify(case, name, length, count)
        profile.capture_metrics(case, "after", env)
    else:
        data = verify_single(raw, role, length, count)
        profile.write_json(case / "verified.json", data)
    return dict(data, role=role, input_tokens=length, request_rate=rate, raw_dir=str(raw.relative_to(out)))
