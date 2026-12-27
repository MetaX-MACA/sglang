"""Compare verified Score4 + Top-K measurements with the matching 2406 Base workloads."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from p_only import ROUNDS, cases, prefix_size

BASE = (
    Path(__file__).resolve().parents[1]
    / "DS41F_S1_v1_Prefill_MegaMoE_DP16_20261221"
    / "base"
)
MODES = ("pd", "p-only", "d-only")


def workloads(phase, modes=MODES):
    """Yield mode, point, formal request count and throughput metric in report order."""
    if phase == "fixed":
        for bs in (1, 2, 4, 8):
            yield "d-only", str(bs), 16 * bs * 3, "steady_output_tok_s"
        return
    for mode in modes:
        if mode == "p-only":
            for length, slots, count in cases(phase):
                point = f"C{slots}" if phase == "short" else f"{length} / C{slots}"
                yield mode, point, ROUNDS * count, "logical_input_tok_s"
            continue
        metric = "output_tok_s"
        if phase == "short":
            for bs in (16, 32, 64, 128, 256):
                yield mode, str(bs), 3 * bs, metric
        else:
            for length in (64000, 75000, 128000):
                for rate in (2, 4, 6):
                    yield mode, f"{length} / {rate}", 384, metric


def require_indexer(out, phase):
    service = out / f"service-{phase}"
    env = json.loads((service / "decode/launch.json").read_bytes())["env"]
    counts = json.loads((service / "kernels.json").read_bytes())["decode"]
    if (
        env.get("SGLANG_PLUGINS") != "ds41_c600u_indexer"
        or env.get("DS41_S1_INT8_SCORE") != "1"
        or env.get("DS41_S1_INDEX_TOPK") != "1"
        or env.get("SGLANG_DSV4_INDEX_CACHE_TYPE") != "int8"
        or env.get("SGLANG_TOPK_V2_MODE") != "1"
        or any(
            counts.get(k) != 16
            for k in (
                "ranks",
                "ep16",
                "mxmesh",
                "score4_library",
                "score4_dispatch",
                "topk_paged",
                "topk_bf16",
            )
        )
    ):
        raise ValueError(f"{phase}: expected Score4 and Top-K on all 16 Decode ranks")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def tps_key(mode):
    return "input_tps" if mode == "p-only" else "output_tps"


def short_rates(out):
    rates = {}
    for row in rows(out / "short-rounds.csv"):
        if row["mode"] == "p-only":
            continue
        key = row["mode"], row["bs"]
        group = rates.setdefault(key, {})
        rep = int(row["round"])
        if rep in group or int(row["n"]) != int(row["bs"]):
            raise ValueError(f"Invalid short round {key} / {rep}")
        group[rep] = float(row[tps_key(row["mode"])])
    for key, group in rates.items():
        if sorted(group) != [1, 2, 3]:
            raise ValueError(f"Missing short round {key}")
    return {key: [r[1], r[2], r[3]] for key, r in rates.items()}


def measurements(out, phase):
    if phase == "fixed":
        data = json.loads((out / "fixed-bs-summary.json").read_text())
        for row in data:
            if row["errors"] or row["incomplete"] or len(row["rates"]) != 3:
                raise ValueError(f"Invalid fixed-BS measurement for BS {row['bs']}")
            yield "d-only", str(row["bs"]), row["requests"], row
    else:
        by_case = short_rates(out) if phase == "short" else {}
        for row in rows(out / f"{phase}.csv"):
            if row["mode"] == "p-only":
                continue
            if phase == "short":
                row["rates"] = by_case.pop((row["mode"], row["bs"]))
            point = (
                row["bs"]
                if phase == "short"
                else f"{row['input_tokens']} / {row['rate']}"
            )
            yield row["mode"], point, int(row["n"]), row
        if by_case:
            raise ValueError(f"Unexpected short rounds: {list(by_case)}")


def validated(out, phase):
    index = {}
    for mode, point, n, row in measurements(out, phase):
        if (mode, point) in index:
            raise ValueError(f"Duplicate {phase} cell {mode} {point} in {out}")
        index[mode, point] = n, row
    result = {}
    for mode, point, expected, _ in workloads(phase, ("pd", "d-only")):
        key = phase, mode, point
        n, row = index.pop((mode, point), (None, None))
        if n != expected:
            raise ValueError(f"Unexpected sample count {key} in {out}: {n}")
        tps = float(row[tps_key(mode)])
        rates = row.get("rates", [])
        if rates and (
            not all(math.isfinite(v) and v > 0 for v in rates)
            or not math.isclose(tps, statistics.mean(rates))
        ):
            raise ValueError(f"Throughput differs from round mean {key} in {out}")
        if not math.isfinite(tps) or tps <= 0:
            raise ValueError(f"Invalid throughput {key} in {out}")
        result[mode, point] = row
    if index:
        raise ValueError(f"Unmatched {phase} workloads in {out}: {list(index)}")
    return result


def pd_window(path, metrics, expected, *, short):
    """Summarize client overlap and sampled Decode activity over the same window."""
    with path.open() as stream:
        events = [json.loads(line) for line in stream]
    if short:
        spans = [(e["start_monotonic"], e["end_monotonic"]) for e in events]
    else:
        spans = [
            (e["start"], e["end"])
            for e in events
            if e["event"] == "end" and not e["warmup"] and e["success"]
        ]
    if len(spans) != expected or any(not start < end for start, end in spans):
        raise ValueError(f"Invalid PD request intervals in {path}")

    # Half-open intervals: process completions before starts at the same time.
    changes = [(start, 1) for start, _ in spans] + [(end, -1) for _, end in spans]
    active = peak = 0
    for _, delta in sorted(changes):
        active += delta
        peak = max(peak, active)
    if (
        metrics["d_sample_errors"]
        or metrics["d_incomplete_rank_samples"]
        or not metrics["d_samples"]
    ):
        raise ValueError(f"Incomplete Decode samples for {path}")
    return dict(
        requests=expected,
        formal_seconds=metrics["formal_window_seconds"],
        client_request_seconds=sum(end - start for start, end in spans),
        client_peak=peak,
        d_request_seconds=metrics["d_running_request_seconds"],
        d_peak=int(metrics["d_running_peak"]),
    )


def pd_windows(out, phase, point):
    if phase == "short":
        case = out / "short/pd/results" / f"pd_bs{point}"
        reps = json.loads((case / "metadata.json").read_bytes())["repetitions"]
        reps.sort(key=lambda rep: rep["repeat"])
        if [rep["repeat"] for rep in reps] != [1, 2, 3]:
            raise ValueError(f"Invalid PD rounds in {case}")
        for rep in reps:
            yield pd_window(
                case / rep["client_events_file"],
                rep["d_concurrency"],
                int(point),
                short=True,
            )
    else:
        length, rate = point.split(" / ")
        case = out / "long/pd" / f"in{length}_out1024_r{rate}"
        metrics = json.loads((case / "matrix-result.json").read_bytes())
        yield pd_window(
            out / "long" / metrics["raw_dir"] / "client_events.jsonl",
            metrics,
            384,
            short=False,
        )


def pd_concurrency(windows, expected):
    """Weight round means by formal duration and keep the largest observed peak."""
    windows = list(windows)
    if sum(int(w["requests"]) for w in windows) != expected:
        raise ValueError(f"Expected PD windows covering {expected} requests")
    seconds = sum(float(w["formal_seconds"]) for w in windows)
    result = {}
    for side in ("client", "d"):
        total = sum(float(w[f"{side}_request_seconds"]) for w in windows)
        peak = max(int(w[f"{side}_peak"]) for w in windows)
        if not (seconds > 0 and 0 <= total <= seconds * peak and 0 < peak <= expected):
            raise ValueError(f"Invalid {side} concurrency for {expected} requests")
        result[f"{side}_mean"] = round(total / seconds, 5)
        result[f"{side}_peak"] = peak
    return result


def prefill_rows(data, phase):
    """Use total tokens / elapsed time, retaining the round rates for inspection."""
    result = {}
    for row, (length, slots, count) in zip(data, cases(phase), strict=True):
        point = f"C{slots}" if phase == "short" else f"{length} / C{slots}"
        rounds = row["rounds"]
        if (
            (row["length"], row["concurrency"], row["n"])
            != (length, slots, ROUNDS * count)
            or row["cached_tokens"] != prefix_size(length)
            or len(row["input_digest"]) != 64
            or len(rounds) != ROUNDS
            or any(
                r["peak"] != slots
                or not (0 < r["request_seconds"] <= r["seconds"] * slots)
                for r in rounds
            )
        ):
            raise ValueError(f"Invalid P-only rounds for {point}")
        seconds = sum(r["seconds"] for r in rounds)
        mean = sum(r["request_seconds"] for r in rounds) / seconds
        tps = length * row["n"] / seconds
        if not math.isclose(tps * row["ttft_ms"] / 1000, length * mean):
            raise ValueError(f"P-only TTFT and in-flight time disagree for {point}")
        result["p-only", point] = dict(
            input_tps=tps,
            ttft_ms=row["ttft_ms"],
            p99_ttft_ms=row["p99_ttft_ms"],
            rates=[length * count / r["seconds"] for r in rounds],
            input_digest=row["input_digest"],
            cache_ratio=row["cached_tokens"] / length,
            client_mean=round(mean, 5),
            client_peak=slots,
            uncached_tps=round((length - row["cached_tokens"]) * row["n"] / seconds, 2),
        )
    return result


def prefill_pair(out, phase, base_out):
    if base_out is None:
        reference = json.loads(Path(__file__).with_name("p-only.json").read_bytes())[
            "base"
        ][phase]
    else:
        runtime = json.loads(
            (base_out / "service-long/decode/launch.json").read_bytes()
        )["runtime"]
        if (
            runtime.get("fused")
            or runtime["version"] != "0215776cc0ae03e258f342a5e5b6e17706de0bc9"
        ):
            raise ValueError("Expected the 2406 P-only Base deployment")
        reference = json.loads((base_out / "p-only" / f"{phase}.json").read_bytes())
    base = prefill_rows(reference, phase)
    live = prefill_rows(
        json.loads((out / "p-only" / f"{phase}.json").read_bytes()), phase
    )
    for key in live:
        if live[key]["input_digest"] != base[key]["input_digest"]:
            raise ValueError(f"Different P-only input streams for {key}")
    return base, live


def change(current, base):
    return round(100 * (current / base - 1), 2)


def compare(out, phases, *, only_prefill=False, prefill_out=None, base_out=None):
    results = []
    base_windows = {}
    if not only_prefill and ("short" in phases or "long" in phases):
        for row in rows(Path(__file__).with_name("base-pd-concurrency.csv")):
            key = row["size"], row["point"]
            group = base_windows.setdefault(key, [])
            if int(row["round"]) != len(group) + 1:
                raise ValueError(f"Unexpected Base PD round for {key}")
            group.append(row)
    if only_prefill or prefill_out:
        require_indexer(prefill_out or out, "long")
    for phase in phases:
        live, archive = {}, {}
        if not only_prefill:
            require_indexer(out, phase)
            live = validated(out / "fixed" if phase == "fixed" else out, phase)
            archive = validated(BASE, phase)
        if phase != "fixed":
            baseline, measured = prefill_pair(prefill_out or out, phase, base_out)
            archive.update(baseline)
            live.update(measured)
        for mode, point, n, metric in workloads(
            phase, ("p-only",) if only_prefill else MODES
        ):
            current, base = live[mode, point], archive[mode, point]
            tps = float(current[tps_key(mode)])
            baseline = float(base[tps_key(mode)])
            result = dict(
                size=phase,
                mode=mode,
                point=point,
                requests=n,
                metric=metric,
                base_tps=round(baseline, 2),
                current_tps=round(tps, 2),
                vs_base_pct=change(tps, baseline),
            )
            for k in (
                "ttft_ms",
                "p99_ttft_ms",
                "tpot_ms",
                "accept_length",
                "cache_ratio",
            ):
                for prefix, row in (("base_", base), ("", current)):
                    value = row.get(k)
                    result[prefix + k] = (
                        round(float(value), 5) if value not in (None, "") else ""
                    )
                if k.endswith("_ms"):
                    result[k[:-3] + "_vs_base_pct"] = (
                        change(float(current[k]), float(base[k]))
                        if result[k] != "" and result["base_" + k]
                        else ""
                    )
            for prefix, row in (("base_", base), ("", current)):
                for i in range(3):
                    result[f"{prefix}round_{i + 1}_tps"] = (
                        round(row["rates"][i], 2) if row.get("rates") else ""
                    )
            if mode == "pd":
                base.update(pd_concurrency(base_windows[phase, point], n))
                current.update(pd_concurrency(pd_windows(out, phase, point), n))
            for name in ("client_mean", "client_peak", "d_mean", "d_peak"):
                result["base_" + name] = base.get(name, "")
                result[name] = current.get(name, "")
            for prefix, row in (("base_", base), ("", current)):
                result[prefix + "uncached_input_tps"] = row.get("uncached_tps", "")
            results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("phase", choices=("short", "long", "fixed", "all", "p-only"))
    parser.add_argument("--p-only-out", type=Path, help="Separate fused P-only run")
    parser.add_argument("--p-only-base", type=Path, help="Fresh 2406 Base P-only run")
    args = parser.parse_args()
    phases = ["short", "long", "fixed"] if args.phase == "all" else [args.phase]
    if args.phase == "p-only":
        phases = ["short", "long"]
    results = compare(
        args.out,
        phases,
        only_prefill=args.phase == "p-only",
        prefill_out=args.p_only_out,
        base_out=args.p_only_base,
    )
    dest = args.out / f"comparison-{args.phase}.csv"
    with dest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(results[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(results)
    print(f"Summarized {len(results)} cells in {dest}")


if __name__ == "__main__":
    main()
