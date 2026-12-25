#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ref=$here/../DS41F_S1_v1_Prefill_MegaMoE_DP16_20261221
runtime=$(realpath -e "${1:?usage: aime.sh RUNTIME OUT}")
out=$(realpath -m "${2:?new result directory}")
export AIME_TOOLS=${AIME_TOOLS:-/workspace/test_1223/ab23/aime_chat}
for item in rounds.py eval/run_eval.py eval/score.py eval/data/aime_2026.jsonl; do
    if [[ ! -r "$AIME_TOOLS/$item" ]]; then
        echo "Missing AIME resource: $AIME_TOOLS/$item" >&2
        exit 1
    fi
done
export DSPARK_NATURAL=1 AIME_ROUNDS=1
unset BENCH_API_KEY
bash "$here/deploy.sh" "$runtime" "$out" aime python3 -Bu \
    "$ref/aime2406/node36_chat/aime_eval.py" "$out/service-aime" "$out/score" --jobs 64 --round 1
