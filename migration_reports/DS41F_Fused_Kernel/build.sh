#!/usr/bin/env bash
# Build an isolated runtime from the checked-out commit in the MACA 3.11 image.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
source "$here/../DS41F_S1_v1_Prefill_MegaMoE_DP16_20261221/benchkit/activate.sh"
work=$(realpath -m "${1:?usage: build.sh /absolute/new-work-directory}")
stage=$work/runtime
mkdir -p "$work"
mkdir "$stage"
ref=$(git -C "$repo" rev-parse HEAD)
pkg=python/ds41_c600u_prefill_plugin
ops=benchmark/disaggregation/c600u_s1_v1_31
ep=python/sglang/srt/layers/moe/c600u_ep16
export CUDA_VISIBLE_DEVICES=-1 MACA_VISIBLE_DEVICES=-1 PIP_DISABLE_PIP_VERSION_CHECK=1
export DS41_EP16_MX_RELAY=0 DS41_PREFILL_MX_RELAY=0
git -C "$repo" archive "$ref" python/sglang "$pkg" "$ops" \
    benchmark/disaggregation/k4_s1_framework/sgl_i64_23.c | tar -x -C "$stage"
cd "$stage"
mkdir extra cache
export SGLANG_JIT_ROOT="$stage/python/sglang/kernels/jit"
for sub in srt/rust_extensions srt/mem_cache/rust_tree_core; do
    mkdir -p "python/sglang/$sub"
    cp /opt/conda/lib/python3.10/site-packages/sglang/"$sub"/*.so "python/sglang/$sub/"
done
python3 "$ops/build_ids.py" extra
test -s extra/_sgl_i64_23.abi3.so
if [[ -n ${DECODE_ISA_ARCHIVE:-} ]]; then
    python3 "$ops/prepare_isa.py" extra --archive "$DECODE_ISA_ARCHIVE"
fi
(cd "$pkg" && sha256sum --quiet -c plugin.sha256)
python3 "$ep/build.py"
python3 "$pkg/build-wheel.py" --build-int8-score --out "$work/wheel"
python3 -m pip install --no-index --no-deps --no-compile --target plugin "$work"/wheel/*.whl
python3 - "$ref" <<'PY'
import hashlib
import json
from importlib.metadata import distributions, version
from pathlib import Path
import sys

ep = Path("python/sglang/srt/layers/moe/c600u_ep16/_build")
assert len(list(ep.glob("*/*.so"))) == 10
plugins = {e.name for d in distributions(path=["plugin"]) for e in d.entry_points
           if e.group == "sglang.srt.plugins"}
assert plugins == {"ds41_c600u_prefill", "ds41_c600u_indexer"}
packages = {k: version(k) for k in ("sglang", "torch", "sglang-kernel", "deep_gemm", "triton")}
meta = dict(version=sys.argv[1], role="both", fused=True, image_packages=packages)
Path("runtime.json").write_text(json.dumps(meta, indent=2))
files = [Path("runtime.json")]
for directory in ("python/sglang", "extra", "plugin"):
    files.extend(p for p in Path(directory).rglob("*") if p.is_file())
manifest = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
Path("manifest.json").write_text(json.dumps(manifest, indent=2))
print(f"Built {len(files)} runtime files for {meta['version']} in {Path.cwd()}")
PY
