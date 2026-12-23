"""Summarize S1 D-only fixed-BS rounds, excluding the warmup."""
import json
import statistics
import sys
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def summarize(root, bs):
    total_bs = bs * 16
    rounds = []
    for rep in range(4):
        directory = root / f"bs{bs}-r{rep}"
        row = read(directory / "summary.json")
        assert row["warmup"] == (rep == 0) and row["rep"] == rep
        assert row["rank_counts"] == {str(i): bs for i in range(16)}
        assert row["requests"] == row["global_bs"] == total_bs
        assert row["tokens"] == total_bs * 1024
        if rep == 0:
            continue
        fixed = row["fixed"]
        samples = [json.loads(line) for line in (directory / "concurrency.jsonl").read_bytes().splitlines()]
        steady = [s for s in samples if fixed["start"] <= s["t"] <= fixed["end"]]
        assert len(steady) == fixed["samples"] and len(steady) >= 4
        for s in steady:
            assert s["running_by_dp"] == {str(i): bs for i in range(16)}
            assert s["running_total"] == total_bs
        assert row["concurrency"]["d_running_peak"] == total_bs
        row["steady_peak"] = max(s["running_total"] for s in steady)
        row["steady_request_seconds"] = sum(a["running_total"] * (b["t"] - a["t"]) for a,b in zip(steady,steady[1:]))
        rounds.append(row)
    assert len({r["input_digest"] for r in rounds}) == 1
    con = [r["concurrency"] for r in rounds]
    seconds = sum(c["formal_window_seconds"] for c in con)
    rates = [r["fixed"]["output_tps"] for r in rounds]
    return dict(bs=bs,accept_length=sum(r["tokens"] for r in rounds)/sum(r["verify"] for r in rounds), requests_per_round=total_bs, requests=total_bs*len(rounds), rates=rates,
                output_tps=statistics.mean(rates), tps_gpu=statistics.mean(rates)/16,
                full_mean=sum(c["d_running_request_seconds"] for c in con)/seconds,
                full_peak=max(c["d_running_peak"] for c in con),
                steady_mean=sum(r["steady_request_seconds"] for r in rounds)/sum(r["fixed"]["seconds"] for r in rounds),
                steady_peak=max(r["steady_peak"] for r in rounds),
                ttft_ms=statistics.mean(r["ttft_ms"] for r in rounds),
                tpot_ms=statistics.mean(r["tpot_ms"] for r in rounds),
                errors=sum(c["d_sample_errors"] for c in con),
                incomplete=sum(c["d_incomplete_rank_samples"] for c in con),
                max_sample_gap_seconds=max(c["d_max_sample_gap_seconds"] for c in con),
                input_digest=rounds[0]["input_digest"])


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rows = [summarize(root, bs) for bs in (1,2,4,8)]
    assert sum(r["requests"] for r in rows) == 720
    (root/"fixed-bs-summary.json").write_text(json.dumps(rows, indent=2)+"\n")
