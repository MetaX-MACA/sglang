"""S1 long-input profile, metrics snapshots, and PD result verification."""

import argparse
import hashlib
import json
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener


INPUTS = (64000, 75000, 128000)
RATES = (2, 4, 6)
COUNT = 384
OUTPUT = 1024
PREFIX_PCT = 90
SEED = 201
PORTS = {"router": 27501, "p1": 21501, "p2": 23501, "d": 25501}
OPENER = build_opener(ProxyHandler({}))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def base_url(value):
    try:
        url = urlsplit(value)
        if url.scheme in ("http", "https") and url.hostname and not (
            url.username or url.password or url.query or url.fragment
        ):
            return value.rstrip("/")
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected an HTTP(S) base URL without credentials, query or fragment")


def capture_metrics(case, stage, env):
    for role in ("P1", "P2", "D"):
        url = env[f"{role}_URL"] + "/metrics"
        try:
            with OPENER.open(url, timeout=20) as response:
                metrics = response.read()
        except OSError as error:
            raise RuntimeError(f"Could not read {stage} metrics for {role} at {url}") from error
        (case / f"{stage}-{role}-metrics.txt").write_bytes(metrics)


def verify(case, name, length, count):
    result = case / "pd_matrix" / name
    summary = read_json(result / "case_summary.json")
    starts, ends = [], []
    with (result / "client_events.jsonl").open(encoding="utf-8") as events:
        for line in events:
            event = json.loads(line)
            if not event["warmup"]:
                (ends if event["event"] == "end" else starts).append(event)
    if len(ends) != count or len(starts) != count or any(
        not event["success"] or not event["sse_done_observed"]
        or event["meta"]["prompt_tokens"] != length
        or event["meta"]["completion_tokens"] != OUTPUT
        or not (event["token_ttft_ms"] or 0) > 0
        for event in ends
    ):
        raise RuntimeError("Request events differ from the qualified PD profile")
    if summary["d_samples"] <= 0:
        raise RuntimeError("Expected D concurrency samples")
    starts.sort(key=lambda event: int(event["rid"].rsplit("_", 1)[1]))
    digest_input = json.dumps([event["input_sha256"] for event in starts]).encode()
    summary.update(
        input_digest=hashlib.sha256(digest_input).hexdigest(),
        reported_token_tiers={
            tier: sum((event["meta"].get("cached_tokens_details") or {}).get(tier, 0) for event in ends)
            for tier in ("device", "host", "storage")
        },
        actual_rate_started=(count - 1) / (max(event["start"] for event in ends) - min(event["start"] for event in ends)),
        p99_e2e_ms=sorted(event["e2e_ms"] for event in ends)[int((count - 1) * .99)],
    )
    write_json(case / "verified.json", summary)
    return summary
