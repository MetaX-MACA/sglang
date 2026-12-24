#!/bin/bash
set -Eeuo pipefail
umask 077
cd "$(dirname "$0")"
source ./activate.sh
root=$(realpath ../..)
export VARIANT=$1 NATIVE_DP=$2 RANK_CAP=$3 D_MEM=$4 TEST_BS=$5 BASE_PHASE=fixed
[[ "$VARIANT" == base && ( "$NATIVE_DP" == 8 || "$NATIVE_DP" == 16 ) ]] || exit 2
runtime=$(realpath "$root/runtime")
ulimit -n 65536
export PYTHONPATH="$runtime/python:$runtime/extra" PYTHONUNBUFFERED=1 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
out=$(mktemp -d "$(realpath ..)/$VARIANT$NATIVE_DP-c$RANK_CAP-XXXXXX")
service=$out/service
mkdir "$out/results"
echo "$out" >../latest
echo "$out $*" >>../jobs
echo "$*" >"$out/settings"
exec >"$out/run.log" 2>&1
date
exec 8</workspace/test_1214/AIME23_seed66_crossenv_20261216_lRsu6x/physical-server.lock
flock -n 8
mx-smi --show-all-process >"$out/gpu-before.log"
grep -q 'no process found' "$out/gpu-before.log"
manager=
cleanup(){
    rc=$?
    trap - EXIT HUP INT TERM
    set +e
    if [[ -n $manager ]];then
        if [[ -d "$service" ]]; then touch "$service/STOP"; fi
        wait "$manager"
    fi
    for i in {1..60};do
        mx-smi --show-all-process >"$out/gpu-final.log"
        grep -q 'no process found' "$out/gpu-final.log" && break
        sleep 3
    done
    grep -q 'no process found' "$out/gpu-final.log" || rc=1
    date
    echo "$rc" >"$out/exit-code"
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' HUP TERM INT
python3 -Bu manager.py "$runtime" "$service" 8<&- >"$out/manager.log" 2>&1 &
manager=$!
echo "$manager" >"$out/pid"
until [[ -s "$service/ready" ]];do
    kill -0 "$manager" 2>/dev/null || { tail -8 "$out/manager.log"; exit 1; }
    (( SECONDS < 4800 )) || exit 1
    sleep 3
done
python3 -Bu check.py "$out"
mx-smi --show-all-process >"$out/gpu-running.log"
python3 -Bu bench.py "$out"
