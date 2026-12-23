#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source ./activate.sh
root=$(realpath "${1:?pass a new runtime directory}")
mkdir -p "$root"
repo=${BASE_REPO:-$(git rev-parse --show-toplevel)}
ref=0215776cc0ae03e258f342a5e5b6e17706de0bc9
git -C "$repo" cat-file -e "$ref^{commit}"
stage="$root/runtime-${ref:0:10}"
mkdir "$stage"
git -C "$repo" archive "$ref" python/sglang | tar -x -C "$stage"
mkdir -p "$stage/extra" "$stage/cache"
gcc -O3 -fPIC -shared -I/opt/conda/include/python3.10 "$repo/benchmark/disaggregation/k4_s1_framework/sgl_i64_23.c" -o "$stage/extra/_sgl_i64_23.abi3.so"
for sub in srt/rust_extensions srt/mem_cache/rust_tree_core; do
    mkdir -p "$stage/python/sglang/$sub"
    cp /opt/conda/lib/python3.10/site-packages/sglang/"$sub"/*.so "$stage/python/sglang/$sub/"
done
cd "$stage"
python3 - "$ref" <<'PY'
import sys,json,hashlib
from pathlib import Path
from importlib.metadata import version
packages={k:version(k) for k in ['sglang','torch','sglang-kernel','deep_gemm','triton']}
print(packages)
Path('runtime.json').write_text(json.dumps(dict(version=sys.argv[1],role='both',image_packages=packages),indent=2))
paths=['runtime.json', 'extra/_sgl_i64_23.abi3.so']
paths += [str(p) for p in Path('python/sglang').rglob('*') if p.is_file()]
Path('manifest.json').write_text(json.dumps({str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths},indent=2))
PY
ln -s "$stage" "$root/runtime"
