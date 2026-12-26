"""Compare verified Score4 + Top-K measurements with the archived 2406 Base run."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

BASE = (
    Path(__file__).resolve().parents[1]
    / "DS41F_S1_v1_Prefill_MegaMoE_DP16_20261221"
    / "base"
)
MODES = ("pd", "p-only", "d-only")


def workloads(phase):
    """Yield mode, point, formal request count and throughput metric in report order."""
    if phase == "fixed":
        for bs in (1, 2, 4, 8):
            yield "d-only", str(bs), 16 * bs * 3, "steady_output_tok_s"
        return
    for mode in MODES:
        metric = "logical_input_tok_s" if mode == "p-only" else "output_tok_s"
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
    for mode, point, expected, _ in workloads(phase):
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


def change(current, base):
    return round(100 * (current / base - 1), 2)


def compare(out, phases):
    results = []
    for phase in phases:
        require_indexer(out, phase)
        # The published Base summaries are flat. Live fixed-BS output has its own directory.
        live = validated(out / "fixed" if phase == "fixed" else out, phase)
        archive = validated(BASE, phase)
        for mode, point, n, metric in workloads(phase):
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
            results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("phase", choices=("short", "long", "fixed", "all"))
    args = parser.parse_args()
    phases = ["short", "long", "fixed"] if args.phase == "all" else [args.phase]
    results = compare(args.out, phases)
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
