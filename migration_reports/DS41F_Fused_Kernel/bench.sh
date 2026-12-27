#!/usr/bin/env bash
# Each phase owns a fresh service. P-only uses fixed concurrency on both P replicas.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
kit=$here/../DS41F_S1_v1_Prefill_MegaMoE_DP16_20261221/benchkit
source "$kit/activate.sh"
runtime=$(realpath -e "${1:?usage: bench.sh RUNTIME OUT [all|short|long|fixed|p-only|p-only-base]}")
out=$(realpath -m "${2:?result directory}")
plan=${3:-all}
case "$plan" in
    all) phases=(short long fixed) ;;
    short|long|fixed) phases=("$plan") ;;
    p-only|p-only-base)
        phase=long
        if [[ "$plan" == p-only-base ]]; then phase=$plan; fi
        bash "$here/deploy.sh" "$runtime" "$out" "$phase" \
            python3 -Bu "$here/p_only.py" "$out"
        if [[ "$plan" == p-only ]]; then
            python3 "$here/compare.py" "$out" p-only
        fi
        exit 0 ;;
    *) exit 2 ;;
esac
for phase in "${phases[@]}"; do
    if [[ $phase == fixed ]]; then
        bash "$here/deploy.sh" "$runtime" "$out" fixed python3 -Bu \
            "$kit/donly_client/fixed_bs.py" --url http://127.0.0.1:25501 --out-dir "$out/fixed"
        python3 "$kit/donly_client/summarize_fixed_bs.py" "$out/fixed"
    else
        bash "$here/deploy.sh" "$runtime" "$out" "$phase" bash -eu -c '
            python3 -Bu "$1/bench/s1_perf.py" "$3" "$4" --skip-p-only
            python3 -Bu "$2/p_only.py" "$3" "$4"
        ' bench "$kit" "$here" "$out" "$phase"
    fi
done
if [[ $plan != fixed ]]; then
    python3 "$kit/bench/s1_report.py" "$out" "$plan" --skip-p-only
fi
python3 "$here/compare.py" "$out" "$plan"
