"""Pair completed cells with the 2406 historical measurements by workload."""

import argparse
import csv
import json
import math
from pathlib import Path

REFERENCE = (
    Path(__file__).resolve().parent.parent
    / "DS41F_S1_v1_Prefill_MegaMoE_DP16_20261221"
    / "DS41F-2406.csv"
)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def measurements(out, phase):
    if phase == "fixed":
        data = json.loads((out / "fixed/fixed-bs-summary.json").read_text())
        for row in data:
            if row["errors"] or row["incomplete"] or len(row["rates"]) != 3:
                raise ValueError(f"Invalid fixed-BS measurement for BS {row['bs']}")
            yield "d-only", str(row["bs"]), row["requests"], row
    else:
        for row in rows(out / f"{phase}.csv"):
            point = (
                row["bs"]
                if phase == "short"
                else f"{row['input_tokens']} / {row['rate']}"
            )
            yield row["mode"], point, int(row["n"]), row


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
        tps = float(m["input_tps" if ref["mode"] == "p-only" else "output_tps"])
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
        results.append(result)
    if index or not results:
        raise ValueError(f"Unmatched workloads: {list(index)}")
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
    print(f"Compared {len(results)} cells in {dest}")


if __name__ == "__main__":
    main()
