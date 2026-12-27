#!/usr/bin/env bash
# Hold the host lock until every worker spawned by this deployment has exited.
set -Eeuo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
kit=$here/../DS41F_S1_v1_Prefill_MegaMoE_DP16_20261221/benchkit
runtime=$(realpath -e "${1:?usage: deploy.sh RUNTIME OUT PHASE [client command ...]}")
out=$(realpath -m "${2:?output directory}")
phase=${3:?aime, short, long, fixed, p-only-base, 100k or 100k-base}
shift 3
source "$kit/activate.sh"
base=0
unset DS41_DONLY_100K_CAP
case "$phase" in
    p-only-base) base=1; phase=long ;;
    100k|100k-base)
        if [[ $phase == 100k-base ]]; then base=1; fi
        [[ ${RANK_CAP:-} == 64 || ${RANK_CAP:-} == 128 ]] || exit 2
        export DS41_DONLY_100K_CAP="$RANK_CAP"
        phase=fixed ;;
esac
case "$phase" in
    aime) export MODEL_PATH=${AIME_MODEL:-/data_share/data_shared/DeepSeek-V4.1-Flash-1214} ;;
    short|long|fixed) export MODEL_PATH=${PERF_MODEL:-$MODEL_PATH} ;;
    *) exit 2 ;;
esac
unset DS41_C600U_EP16 DS41_PREFILL_MX_RELAY DS41_S1_INT8_SCORE DS41_S1_INDEX_TOPK
# Set plugin flags on the Decode worker only. Keep Prefill and the router isolated.
export DS41_BENCH_INDEXER=score4_topk
export BASE_PHASE="$phase" PYTHONPATH="$runtime/python:$runtime/extra"
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
ulimit -n 65536
mkdir -p "$out"
service="$out/service-$phase"
if [[ -e $service ]]; then echo "Already exists: $service" >&2; exit 2; fi
if (( base )); then
    python3 -c 'import json,sys
meta = json.load(open(sys.argv[1]))
if meta.get("fused") or meta["version"] != "0215776cc0ae03e258f342a5e5b6e17706de0bc9":
    sys.exit("Expected the 2406 Base runtime")' "$runtime/runtime.json"
else
    python3 -c 'import json,sys; assert json.load(open(sys.argv[1]))["fused"]' "$runtime/runtime.json"
fi
exec 8<"${DS41_HOST_LOCK:-/workspace/test_1214/AIME23_seed66_crossenv_20261216_lRsu6x/physical-server.lock}"
flock -n 8
mx-smi --show-all-process > "$out/gpu-before-$phase.log"
grep -q 'no process found' "$out/gpu-before-$phase.log"
python3 -Bu "$kit/manager.py" "$runtime" "$service" >"$out/$phase.log" 2>&1 &
manager=$!
cleanup() {
    rc=$?
    trap - EXIT
    trap '' INT HUP TERM
    set +e
    if [[ -d $service ]]; then touch "$service/STOP"; else kill -TERM "$manager" 2>/dev/null; fi
    wait "$manager" || rc=1
    for i in {1..60}; do
        mx-smi --show-all-process >"$out/gpu-final-$phase.log"
        grep -q 'no process found' "$out/gpu-final-$phase.log" && break
        sleep 3
    done
    grep -q 'no process found' "$out/gpu-final-$phase.log" || rc=1
    echo "$rc" >"$out/$phase.rc"
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' INT HUP TERM
echo "$manager" >"$out/$phase.pid"
until [[ -f "$service/ready" ]]; do
    if ! kill -0 "$manager" 2>/dev/null || (( SECONDS > 5000 )); then
        tail -20 "$out/$phase.log" >&2
        exit 1
    fi
    sleep 3
done
if [[ $phase != aime ]]; then python3 "$kit/check_config.py" "$service"; fi
echo "Ready: $service"
if (( $# )); then
    "$@"
    if (( ! base )); then
        python3 "$here/check_kernels.py" "$runtime" "$service" "$phase"
    fi
else
    echo "Press Ctrl-C or create $service/STOP to stop this deployment."
    while [[ ! -f $service/STOP ]]; do
        kill -0 "$manager" || exit 1
        sleep 2
    done
fi
