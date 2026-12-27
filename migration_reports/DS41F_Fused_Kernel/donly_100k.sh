#!/usr/bin/env bash
# Reproduce the 950DT reference workload on C600U DP16, one deployment at a time.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ref=$here/../DS41F_S1_v1_Prefill_MegaMoE_DP16_20261221
client=$ref/950DT/scripts/kit
base=$(realpath -e "${1:?usage: donly_100k.sh BASE_RUNTIME FUSED_RUNTIME OUT}")
fused=$(realpath -e "${2:?fused runtime}")
root=$(realpath -m "${3:?result directory}")
source "$ref/benchkit/activate.sh"
export NATIVE_DP=16
for profile in 64 128 128-reserve; do
    cap=${profile%%-*}
    export RANK_CAP=$cap
    unset DS41_DONLY_SINGLE_GRAPH
    if [[ $cap == 64 ]]; then
        export TEST_BS=8,16,32,64 D_MEM=0.65
    elif [[ $profile == 128 ]]; then
        export TEST_BS=128 D_MEM=0.80
    else
        # Preserve the reference result. Retry both variants with extra graph space.
        [[ -f $root/base-128/oom || -f $root/fused-128/oom ]] || continue
        export TEST_BS=128 D_MEM=0.791 DS41_DONLY_SINGLE_GRAPH=1
    fi
    for variant in base fused; do
        export VARIANT=$variant
        runtime=$fused
        phase=100k
        if [[ $variant == base ]]; then runtime=$base; phase=100k-base; fi
        out=$root/$variant-$profile
        echo "$(date) $out"
        mkdir -p "$root"
        mkdir -m 700 "$out" "$out/results"
        ln -s service-fixed "$out/service"
        if ! bash "$here/deploy.sh" "$runtime" "$out" "$phase" bash -eu -c '
            if [[ $VARIANT == base ]]; then
                python3 -Bu "$1/check.py" "$2"
            fi
            export PYTHONPATH="$3/donly_client:$PYTHONPATH"
            python3 -Bu "$1/bench.py" "$2"
        ' bench "$client" "$out" "$ref/benchkit" >"$out/run.log" 2>&1; then
            if [[ $cap == 128 && ! -f $out/service-fixed/ready ]] &&
                grep -Eqi "(Capture cuda graph failed|torch.OutOfMemoryError): CUDA out of memory" "$out/service-fixed/decode.log" &&
                grep -q "no process found" "$out/gpu-final-fixed.log"; then
                echo "Startup OOM for $variant at BS 128" | tee "$out/oom"
                continue
            fi
            tail -15 "$out/run.log" >&2
            exit 1
        fi
    done
done
python3 -B "$here/compare_100k.py" "$root"
