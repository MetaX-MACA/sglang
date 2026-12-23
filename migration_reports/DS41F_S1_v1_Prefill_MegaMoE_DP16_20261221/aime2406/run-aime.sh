#!/usr/bin/env bash
# C600U-36 / 2406. One AIME 2026 round via /v1/chat/completions with reasoning_effort="max".
set -Eeuo pipefail
cd "$(dirname "$0")"
base=$PWD
source "$base/node36_chat/activate.sh"
export DSPARK_NATURAL=1 AIME_ROUNDS=1
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
unset BENCH_API_KEY
umask 077
ulimit -n 65536
exec 8</workspace/test_1214/AIME23_seed66_crossenv_20261216_lRsu6x/physical-server.lock
flock -n 8
test "$(python3 -c 'import json;print(json.load(open("runtime/runtime.json"))["version"])')" = "$(cat source-commit)"
test -r runtime/manifest.json
out=$(mktemp -d "$base/results/aime-XXXXXX")
printf '%s\n' "$out" >latest-chat-max
echo "Results $out"
mx-smi --show-all-process >"$out/gpu-before.log"
grep -q "no process found" "$out/gpu-before.log"
python3 -Bu node36_chat/aime_server.py runtime "$out/pd" >"$out/server.log" 2>&1 &
manager=$!
echo "$manager" >"$out/manager.pid"
cleanup(){
  rc=$?
  trap - EXIT INT HUP TERM
  set +e
  if [[ -d "$out/pd" ]]; then touch "$out/pd/STOP"; fi
  wait "$manager" || rc=1
  for i in {1..45}; do
    mx-smi --show-all-process >"$out/gpu-final.log"
    grep -q 'no process found' "$out/gpu-final.log" && break
    sleep 2
  done
  grep -q 'no process found' "$out/gpu-final.log" || rc=1
  echo "$rc" >"$out/exit-code"
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' INT TERM HUP
until [[ -s "$out/pd/ready" ]]; do
  if ! kill -0 "$manager" 2>/dev/null || ((SECONDS>5000)); then tail -24 "$out/server.log"; exit 1; fi
  sleep 3
done
python3 -Bu node36_chat/aime_eval.py "$out/pd" "$out/score" --jobs 64 --round 1
