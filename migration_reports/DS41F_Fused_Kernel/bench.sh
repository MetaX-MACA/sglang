#!/usr/bin/env bash
# Run the original 2406 clients on one isolated service per phase.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ref=$here/../DS41F_S1_v1_Prefill_MegaMoE_DP16_20261221
kit=$ref/benchkit
source "$kit/activate.sh"
runtime=$(realpath -e "${1:?usage: bench.sh RUNTIME OUT [all|short|long|fixed]}")
out=$(realpath -m "${2:?result directory}")
case "${3:-all}" in
    all) phases=(short long fixed) ;;
    short|long|fixed) phases=("$3") ;;
    *) exit 2 ;;
esac
for phase in "${phases[@]}"; do
    if [[ $phase == fixed ]]; then
        bash "$here/deploy.sh" "$runtime" "$out" fixed python3 -Bu \
            "$kit/donly_client/fixed_bs.py" --url http://127.0.0.1:25501 --out-dir "$out/fixed"
        python3 "$kit/donly_client/summarize_fixed_bs.py" "$out/fixed"
    else
        bash "$here/deploy.sh" "$runtime" "$out" "$phase" \
            python3 -Bu "$kit/bench/s1_perf.py" "$out" "$phase"
    fi
done
if [[ ${3:-all} != fixed ]]; then
    python3 "$kit/bench/s1_report.py" "$out" "${3:-all}"
fi
python3 "$here/compare.py" "$out" "${3:-all}"
