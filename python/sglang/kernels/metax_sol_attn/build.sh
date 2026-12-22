#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PYTHON_BIN=${PYTHON_BIN:-python}
MACA_PATH=${MACA_PATH:-/opt/maca}
MXCC=${MXCC:-"$MACA_PATH/mxgpu_llvm/bin/mxcc"}
OUTPUT=${SOL_BUILD_ROOT:-"$ROOT/../../../../.build/metax_sol_attn"}
RUNTIME="$ROOT/../../multimodal_gen/runtime/layers/attention/metax_sol"

# CUCC_TARGETS is expanded into repeated --offload-arch flags on a single
# mxcc invocation (one multi-arch fat .so), the same way the other
# extensions consume it; MACA_ARCH is the fallback when it is unset. The
# kernels rely on xcore1500+ i8 MMA intrinsics, so older targets (xcore1000)
# are skipped with a notice.
if [ -n "${CUCC_TARGETS:-}" ]; then
  IFS=',' read -ra _requested <<< "$CUCC_TARGETS"
else
  _requested=("${MACA_ARCH:-xcore1600}")
fi
ARCHES=()
for arch in "${_requested[@]}"; do
  arch=$(echo "$arch" | xargs)
  [ -n "$arch" ] || continue
  case "$arch" in
    xcore[0-9]*)
      if [ "$((10#${arch#xcore}))" -lt 1500 ] 2>/dev/null; then
        echo "metax_sol_attn: skip '$arch' (kernels need xcore1500+ i8 MMA)" >&2
        continue
      fi
      ;;
  esac
  ARCHES+=("$arch")
done
[ ${#ARCHES[@]} -gt 0 ] || { echo "metax_sol_attn: no supported target requested; nothing to build" >&2; exit 0; }
ARCH_FLAGS=()
for arch in "${ARCHES[@]}"; do ARCH_FLAGS+=(--offload-arch="$arch"); done
ARCH_DESC=$(IFS=,; echo "${ARCHES[*]}")

mkdir -p "$OUTPUT" "$RUNTIME/quantization"
[[ -x "$MXCC" ]] || { echo "mxcc not executable: $MXCC" >&2; exit 1; }
INCLUDE=$($PYTHON_BIN -c 'import sysconfig; print(sysconfig.get_path("include"))')
TORCH_INCLUDES=()
while IFS= read -r item; do TORCH_INCLUDES+=("-I$item"); done < <(
  "$PYTHON_BIN" -c 'from torch.utils.cpp_extension import include_paths; print("\n".join(include_paths()))'
)
[[ ${#TORCH_INCLUDES[@]} -gt 0 ]] || { echo 'PyTorch include directories missing' >&2; exit 1; }
# Keep incomplete builds out of the runtime package.
STAGING="$OUTPUT/staging"
mkdir -p "$STAGING/quantization"
COMPILED_MODULES=()
for module in selected_exact anchor_proxy select_proxy online quantization; do
  case "$module" in
    anchor_proxy) source=native_anchor_proxy.maca; name=anchor_proxy.so ;;
    select_proxy) source=native_select_proxy.maca; name=select_proxy.so ;;
    *) source=native_kernel.maca; name=sol_attn_fp8.so ;;
  esac
  destination="$OUTPUT/$module"
  mkdir -p "$destination"
  echo "Compiling SOL $module from source for $ARCH_DESC"
  "$MXCC" -O3 -mllvm -metaxgpu-force-no-nan -x maca "${ARCH_FLAGS[@]}" \
    -shared -fPIC "$ROOT/csrc/$module/$source" -o "$destination/$name" \
    --maca-path="$MACA_PATH" -I"$INCLUDE" "${TORCH_INCLUDES[@]}" \
    >"$destination/build.log" 2>&1 || { cat "$destination/build.log" >&2; exit 1; }
  case "$module" in
    online) target="$STAGING/online.so" ;;
    quantization) target="$STAGING/quantization/sol_attn_fp8.so" ;;
    *) target="$STAGING/$name" ;;
  esac
  install -m 755 "$destination/$name" "$target"
  COMPILED_MODULES+=("$target")
done
"$PYTHON_BIN" - "$ROOT" "$OUTPUT" "$STAGING" "$RUNTIME" "$ARCH_DESC" "${COMPILED_MODULES[@]}" <<'PY'
import datetime,hashlib,importlib.util,json,sys
from pathlib import Path
root,out,staging,runtime=map(Path,sys.argv[1:5])
files={}
for p in sorted(map(Path,sys.argv[6:])):
    name=p.stem
    if name=='online': name='sol_attn_fp8'
    relative=str(p.relative_to(staging))
    scope='sglang_sol_build_'+relative.replace('/','_').replace('.','_')
    spec=importlib.util.spec_from_file_location(scope+'.'+name,p)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    files[relative]={'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
        'exports':[n for n in dir(module) if n.startswith('run')]}
record={'built_at':datetime.datetime.now().isoformat(),'architecture':sys.argv[5],
    'python':sys.version,'recompiled_from_source':True,'runtime_directory':str(runtime.resolve()),'modules':files,
    'sources':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'csrc').rglob('*')) if p.is_file()}}
(out/'build_manifest.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2))
PY
for module in "${COMPILED_MODULES[@]}"; do
  install -m 755 "$module" "$RUNTIME/${module#"$STAGING/"}"
done
