#!/bin/bash
set -eu
cd "$(dirname "$0")"
runprofile(){
    rc=0
    bash run.sh "$@" || rc=$?
    last=$(cat ../latest)
    echo "$last $rc" >>../status
    grep -q 'no process found' "$last/gpu-final.log"
}
runprofile base 16 64 0.65 8,16,32,64
runprofile base 8 32 0.80 8,16,32
runprofile base 8 64 0.80 64
