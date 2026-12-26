"""Pair completed cells with the 2406 historical measurements by workload."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

REFERENCE = (
    Path(__file__).resolve().parent.parent
    / "DS41F_S1_v1_Prefill_MegaMoE_DP16_20261221"
    / "DS41F-2406.csv"
)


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
        data = json.loads((out / "fixed/fixed-bs-summary.json").read_text())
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


def compare(out, phases):
    index = {}
    for phase in phases:
        for mode, point, n, row in measurements(out, phase):
            key = phase, mode, point
            if key in index:
                raise ValueError(f"Duplicate cell {key}")
            index[key] = n, row
    results = []
    for ref in rows(REFERENCE):
        if ref["size"] not in phases:
            continue
        key = ref["size"], ref["mode"], ref["point"]
        n, m = index.pop(key)
        if n != int(ref["requests"]):
            raise ValueError(f"Unexpected sample count {key}: {n}")
        tps = float(m[tps_key(ref["mode"])])
        rates = m.get("rates", [])
        if rates and (
            not all(math.isfinite(v) and v > 0 for v in rates)
            or not math.isclose(tps, statistics.mean(rates))
        ):
            raise ValueError(f"Throughput differs from round mean {key}")
        if not math.isfinite(tps) or tps <= 0:
            raise ValueError(f"Invalid throughput {key}")
        base, old = float(ref["tps_base2406"]), float(ref["tps_fusion"])
        result = {k: ref[k] for k in ("size", "mode", "point", "requests", "metric")}
        result.update(
            base_tps=round(base, 2),
            previous_fused_tps=round(old, 2),
            current_tps=round(tps, 2),
            vs_base_pct=round(100 * (tps / base - 1), 2),
            vs_previous_pct=round(100 * (tps / old - 1), 2),
        )
        for k in ("ttft_ms", "p99_ttft_ms", "tpot_ms", "accept_length", "cache_ratio"):
            result[k] = round(float(m[k]), 5) if m.get(k) not in ("", None) else ""
        for prefix, version in (("base", "base2406"), ("previous_fused", "fusion")):
            for metric, column, scale in (
                ("ttft_ms", "ttft_s", 1000),
                ("p99_ttft_ms", "p99ttft_s", 1000),
                ("tpot_ms", "tpot_ms", 1),
            ):
                value = ref[f"{column}_{version}"]
                result[f"{prefix}_{metric}"] = (
                    round(float(value) * scale, 5) if value else ""
                )
        for i in range(3):
            result[f"round_{i + 1}_tps"] = round(rates[i], 2) if rates else ""
        results.append(result)
    if index or not results:
        raise ValueError(f"Unmatched workloads: {list(index)}")
    return results


def add_indexer_control(results, path, phases):
    """Pair the same MACA branch with its previously recorded native Indexer."""

    def key(row):
        return tuple(row[k] for k in ("size", "mode", "point", "requests", "metric"))

    native = {}
    for row in rows(path):
        if row["size"] in phases:
            if key(row) in native:
                raise ValueError(f"Duplicate native Indexer cell {key(row)}")
            native[key(row)] = row
    for row in results:
        control = native.pop(key(row))
        baseline = float(control["current_tps"])
        if not math.isfinite(baseline) or baseline <= 0:
            raise ValueError(f"Invalid native Indexer throughput {key(row)}")
        row["native_indexer_tps"] = baseline
        row["vs_native_indexer_pct"] = round(
            100 * (row["current_tps"] / baseline - 1), 2
        )
        for col in (
            "ttft_ms",
            "p99_ttft_ms",
            "tpot_ms",
            "accept_length",
            "round_1_tps",
            "round_2_tps",
            "round_3_tps",
        ):
            row["native_indexer_" + col] = control[col]
    if native:
        raise ValueError(f"Unmatched native Indexer cells: {list(native)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("phase", choices=("short", "long", "fixed", "all"))
    parser.add_argument(
        "--native-indexer", type=Path, help="Previous native Indexer comparison CSV"
    )
    args = parser.parse_args()
    phases = ["short", "long", "fixed"] if args.phase == "all" else [args.phase]
    results = compare(args.out, phases)
    if args.native_indexer:
        add_indexer_control(results, args.native_indexer, phases)
    dest = args.out / f"comparison-{args.phase}.csv"
    with dest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(results[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(results)
    print(f"Compared {len(results)} cells in {dest}")


if __name__ == "__main__":
    main()
