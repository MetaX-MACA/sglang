"""Check fixed 100K Decode plateaus and compare DP16 with the 950DT figure."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from compare import change, require_indexer, rows

REFERENCE = (
    Path(__file__).resolve().parents[1]
    / "DS41F_S1_v1_Prefill_MegaMoE_DP16_20261221/950DT/DP16/reference.csv"
)
DP = 16
CARDS = DP // 2


def checked_round(path, bs, rep):
    data = json.loads(path.read_bytes())
    plateau = data["fixed"]
    if (
        data["errors"]
        or (data["bs"], data["rep"], data["completed"]) != (bs, rep, bs * DP)
        or data["ranks"] != {str(rank): bs for rank in range(DP)}
        or data["concurrency"]["d_running_peak"] != bs * DP
        or not plateau
        or plateau["seconds"] < 1.5
        or plateau["samples"] < 4
        or plateau["min_delta"] <= 0
        or not math.isclose(
            plateau["output_tps"], plateau["tokens"] / plateau["seconds"]
        )
        or abs(data["verify_tokens_per_step"] - 3.25) > 0.15
    ):
        raise ValueError(f"Incomplete 100K measurement: {path}")
    return dict(
        bs_per_rank=bs,
        rep=rep,
        requests=bs * DP,
        warmup=rep == 0,
        samples=plateau["samples"],
        seconds=plateau["seconds"],
        output_tokens=plateau["tokens"],
        min_delta=plateau["min_delta"],
        system_tps=plateau["output_tps"],
        e2e_tps=data["e2e_tps"],
        ttft_ms=data["ttft_ms"],
        tpot_ms=data["tpot_ms"],
        accept_length=data["verify_tokens_per_step"],
    )


def write_csv(path, data):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def check_service(run, side, cap, single_graph=False):
    service = run / "service-fixed"
    if "no process found" not in (run / "gpu-final-fixed.log").read_text():
        raise ValueError(f"Missing GPU release for {run}")
    if (run / "fixed.rc").read_text().strip() != "0":
        if cap == 128 and not (service / "ready").exists():
            log = (service / "decode.log").read_text(errors="replace").lower()
            if "capture cuda graph failed: cuda out of memory" in log:
                return "graph_capture_oom"
            if (
                "start of pd disaggregation warmup" in log
                and "torch.outofmemoryerror: cuda out of memory" in log
            ):
                return "warmup_oom"
        raise ValueError(f"Unsuccessful deployment: {run}")
    info = json.loads((service / "decode.server_info.json").read_bytes())
    args = info.get("server_args", info)
    expected = dict(
        tp_size=DP,
        ep_size=DP,
        attn_dp_size=DP,
        context_length=131072,
        max_running_requests=cap * DP,
        cuda_graph_max_bs_decode=cap,
        cuda_graph_bs_decode=[128] if single_graph else None,
        mem_fraction_static=0.791 if single_graph else (0.65 if cap == 64 else 0.80),
        kv_cache_dtype="fp8_e4m3",
    )
    if any(args.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Unexpected 100K Decode settings: {run}")
    if side == "fused":
        require_indexer(run, "fixed")
    else:
        proof = json.loads((run / "checked.json").read_bytes())
        ranks = proof["ranks"]
        if (
            proof["variant"] != "base"
            or proof["rev"] != "0215776cc0ae03e258f342a5e5b6e17706de0bc9"
            or set(ranks) != {str(i) for i in range(DP)}
            or any(not r["mxmesh"] or r["ep16"] for r in ranks.values())
        ):
            raise ValueError(f"Unverified 2406 Base deployment: {run}")
    return "ok"


def summarize(out):
    ref = {int(r["per_rank_bs"]): r for r in rows(REFERENCE)}
    rounds, results = [], []
    cases = [(bs, False) for bs in (8, 16, 32, 64, 128)]
    if any((out / f"{s}-128-reserve").exists() for s in ("base", "fused")):
        cases.append((128, True))
    for bs, single_graph in cases:
        cap = max(64, bs)
        suffix = "-reserve" if single_graph else ""
        profile = "128_only" if single_graph else "default"
        reference = ref[bs]
        card = float(reference["throughput_tok_s_device"])
        user = float(reference["speed_tok_s_user"])
        row = dict(
            graph_profile=profile,
            mem_fraction_static=0.791
            if single_graph
            else (0.65 if cap == 64 else 0.80),
            bs_per_rank=bs,
            requests_per_card=bs * 2,
            concurrency=DP * bs,
            ref_card_tps=card,
            ref_user_tps=user,
            ref_source=reference["source"],
        )
        rates = {}
        for side in ("base", "fused"):
            run = out / f"{side}-{cap}{suffix}"
            # A missing common window can require a new service for the entire BS.
            repeat = out / f"{side}-{bs}{suffix}-repeat"
            if repeat.is_dir():
                if all(
                    json.loads(
                        (run / "results" / f"bs{bs}-r{i}" / "summary.json").read_bytes()
                    )["fixed"]
                    for i in range(4)
                ):
                    raise ValueError(f"Unexpected replacement for a complete BS {bs}")
                run = repeat
            status = check_service(run, side, cap, single_graph)
            row[side + "_status"] = status
            if status != "ok":
                for k in (
                    "system_tps",
                    "card_tps",
                    "user_tps",
                    "card_pct_950dt",
                    "user_pct_950dt",
                    "accept_length",
                ):
                    row[side + "_" + k] = ""
                continue
            samples = [
                checked_round(
                    run / "results" / f"bs{bs}-r{rep}" / "summary.json", bs, rep
                )
                for rep in range(4)
            ]
            rounds.extend(
                dict(variant=side, graph_profile=profile, **v) for v in samples
            )
            tps = statistics.mean(v["system_tps"] for v in samples[1:])
            rates[side] = tps
            row[side + "_system_tps"] = round(tps, 2)
            row[side + "_card_tps"] = round(tps / CARDS, 2)
            row[side + "_user_tps"] = round(tps / (bs * DP), 2)
            row[side + "_card_pct_950dt"] = round(100 * tps / CARDS / card, 2)
            row[side + "_user_pct_950dt"] = round(100 * tps / (bs * DP) / user, 2)
            row[side + "_accept_length"] = round(
                statistics.mean(v["accept_length"] for v in samples[1:]), 5
            )
        row["fused_vs_base_pct"] = (
            change(rates["fused"], rates["base"]) if len(rates) == 2 else ""
        )
        # Two DP ranks share one C600U card. A 950DT card hosts one rank.
        same_card = ref[2 * bs]
        row["ref_same_load_card_tps"] = float(same_card["throughput_tok_s_device"])
        row["ref_same_load_user_tps"] = float(same_card["speed_tok_s_user"])
        for side in ("base", "fused"):
            for metric, divisor in (("card", CARDS), ("user", DP * bs)):
                reference_tps = row[f"ref_same_load_{metric}_tps"]
                row[f"{side}_same_load_{metric}_pct_950dt"] = (
                    round(100 * rates[side] / divisor / reference_tps, 2)
                    if side in rates
                    else ""
                )
        results.append(row)
    write_csv(out / "donly-100k-rounds.csv", rounds)
    write_csv(out / "donly-100k.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    summarize(parser.parse_args().out)
