#!/usr/bin/env bash
# Offline numerical checks, outside PD measurement intervals.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
ref=$here/../DS41F_S1_v1_Prefill_MegaMoE_DP16_20261221
source "$ref/benchkit/activate.sh"
runtime=$(realpath -e "${1:?usage: check_gpu.sh RUNTIME OUT [single|ep16|all]}")
out=$(realpath -m "${2:?result directory}")
which_tests=${3:-all}
case "$which_tests" in single|ep16|all) ;; *) exit 2 ;; esac
kit=$repo/benchmark/disaggregation/c600u_s1_v1_31
tests=$repo/test/c600u_ep16
mkdir -p "$out"
exec 8<"${DS41_HOST_LOCK:-/workspace/test_1214/AIME23_seed66_crossenv_20261216_lRsu6x/physical-server.lock}"
flock -n 8
mx-smi --show-all-process > "$out/before.log"
grep -q 'no process found' "$out/before.log"
export MODEL_PATH=${PERF_MODEL:-$MODEL_PATH}
export PYTHONPATH="$runtime/plugin:$runtime/python:$runtime/extra"
export TRITON_CACHE_DIR="$out/triton" SGLANG_JIT_CACHE_DIR="$out/jit"
export MACA_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0
if [[ $which_tests != ep16 ]]; then
    (
        source "$repo/python/ds41_c600u_prefill_plugin/enable-prefill.sh"
        python3 -B "$repo/python/ds41_c600u_prefill_plugin/verify-hooks.py" scheduler
    )
    python3 -Bu "$kit/check_prefill_attention.py"
    (
        export SGLANG_PLUGINS=ds41_c600u_indexer SGLANG_DSV4_INDEX_CACHE_TYPE=int8
        export SGLANG_TOPK_V2_MODE=1
        DS41_S1_INT8_SCORE=1 DS41_S1_INDEX_TOPK=0 python3 -Bu "$kit/check_int8_score.py"
        DS41_S1_INT8_SCORE=0 DS41_S1_INDEX_TOPK=1 python3 -Bu "$kit/check_index_topk.py"
    )
    if [[ -d $runtime/extra/ds41_c600u_isa ]]; then
        DS41_C600U_DECODE_MLA=1 python3 -Bu "$kit/check_decode_attention.py" --all-sizes
    fi
fi
if [[ $which_tests != single ]]; then
    mkdir "$out/grid"
    BASE_PHASE=short python3 -B "$ref/benchkit/serve.py" "$runtime" d "$out/decode" \
        --worker decode --dry-run > "$out/plan.json"
    python3 - "$out" "$tests" <<'PY'
import json
import os
from pathlib import Path
import sys

out, tests = map(Path, sys.argv[1:])
os.environ.update(json.loads((out / "plan.json").read_text())["env"])
os.execv(sys.executable, [
    sys.executable, "-Bu", "-m", "torch.distributed.run", "--standalone",
    "--nproc-per-node=16", str(tests / "check_decode.py"),
    os.environ["MODEL_PATH"], str(out / "grid"), "--dspark-block-size", "3",
])
PY
    echo 0 > "$out/grid/grid.rc"
    python3 -Bu "$tests/reference_boundary.py" "$out/grid" 20 --threads 4
fi
mx-smi --show-all-process > "$out/after.log"
grep -q 'no process found' "$out/after.log"
