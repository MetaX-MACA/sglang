#!/usr/bin/env bash
# Node36. Run short and long on separate D configurations. Use an absolute output path.
set -Eeuo pipefail
cd "$(dirname "$0")"
source ./activate.sh
umask 077
ulimit -n 65536
runtime=$(realpath -e "${1:?runtime snapshot}")
out=$(realpath "${2:?result directory}")
plan=${3:-all}
case "$plan" in all|short|long|fixed|remaining) ;; *) exit 2 ;; esac
mkdir -p "$out"
exec 8</workspace/test_1214/AIME23_seed66_crossenv_20261216_lRsu6x/physical-server.lock
flock -n 8
test "$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["version"])' "$runtime/runtime.json")" = 0215776cc0ae03e258f342a5e5b6e17706de0bc9
export PYTHONPATH="$runtime/python:$runtime/extra" PYTHONUNBUFFERED=1
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
manager=
shutdown_service() {
    if [[ -z "$manager" ]]; then return 0; fi
    local rc=0
    if [[ -d "$service" ]]; then touch "$service/STOP"; fi
    wait "$manager" || rc=1
    manager=
    for i in {1..60}; do
        mx-smi --show-all-process > "$out/gpu-final-$BASE_PHASE.log"
        grep -q 'no process found' "$out/gpu-final-$BASE_PHASE.log" && break
        sleep 3
    done
    grep -q 'no process found' "$out/gpu-final-$BASE_PHASE.log" || rc=1
    return "$rc"
}
cleanup() {
    rc=$?
    trap - EXIT INT TERM
    shutdown_service || rc=1
    echo "$rc" > "$out/exit-code"
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
for BASE_PHASE in short long fixed; do
    case "$plan:$BASE_PHASE" in all:*|remaining:long|remaining:fixed|"$BASE_PHASE:$BASE_PHASE") ;; *) continue ;; esac
    export BASE_PHASE
    service="$out/service-$BASE_PHASE"
    if [[ -e "$service" ]]; then echo "Choose a new service directory" >&2; exit 2; fi
    mx-smi --show-all-process > "$out/gpu-before-$BASE_PHASE.log"
    grep -q 'no process found' "$out/gpu-before-$BASE_PHASE.log"
    date
    python3 -Bu manager.py "$runtime" "$service" > "$out/$BASE_PHASE.log" 2>&1 &
    manager=$!
    echo "$manager" > "$out/$BASE_PHASE.pid"
    deadline=$((SECONDS + 5000))
    until [[ -f "$service/ready" ]]; do
        if ! kill -0 "$manager" 2>/dev/null || ((SECONDS > deadline)); then tail -18 "$out/$BASE_PHASE.log"; exit 1; fi
        sleep 4
    done
    python3 -B check_config.py "$service"
    if [[ "$BASE_PHASE" == fixed ]]; then
        python3 -B donly_client/fixed_bs.py --url http://127.0.0.1:25501 --out-dir "$out/fixed"
    else
        python3 -B bench/s1_perf.py "$out" "$BASE_PHASE"
    fi
    shutdown_service
done
if [[ "$plan" == all || "$plan" == fixed || "$plan" == remaining ]]; then
    python3 -B donly_client/summarize_fixed_bs.py "$out/fixed"
    if [[ -e "$out/progress.json" ]]; then
        python3 -B bench/s1_report.py "$out"
        python3 -B compare.py "$out"
    fi
fi
date
