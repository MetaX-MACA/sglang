#!/usr/bin/env bash
set -euo pipefail
out=$(realpath -e "${1:?provide a temporary build output directory}")
cd "$(dirname "$0")/ds41_c600u_prefill/moe"
[[ "$out" != "$PWD" ]]
H=$(realpath -e "${2:?provide a temporary compiler directory}")
[[ "$H" != "$PWD" && "$H" != "$out" ]]
export CUDA_VISIBLE_DEVICES='' MACA_VISIBLE_DEVICES='' MACA_PATH=/opt/maca
export PATH=/opt/maca/tools/cu-bridge/bin:/opt/maca/mxgpu_llvm/bin:/opt/maca/bin:$PATH
export LD_LIBRARY_PATH=/opt/maca/tools/cu-bridge/lib:/opt/maca/lib:/opt/maca/lib64:${LD_LIBRARY_PATH:-}
jit="${SGLANG_JIT_ROOT:-}"
if [[ -z "$jit" ]]; then
  jit=$(python -c "import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec('sglang').origin).parent/'kernels/jit')")
fi
test -d "$jit/csrc"
tvm=$(python -c "import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec('tvm_ffi').origin).parent)")

# Reproduce the tested device library with the same source basename.
cp publish.cu read.cu quant.cu quant512.cu "$H/"
cp deliver.cu "$H/join.cu"
cd "$H"
relay_flags=()
case "${DS41_PREFILL_MX_RELAY:-0}" in
  0) ;;
  1) relay_flags=(-DDS41_PREFILL_MX_RELAY=1) ;;
  *) echo "DS41_PREFILL_MX_RELAY must be 0 or 1" >&2; exit 2 ;;
esac
mxcc "${relay_flags[@]}" -x maca -O3 -std=c++17 -fPIC -shared -offload-arch=xcore1600 -I/opt/maca/include -I/opt/maca/include/mcr publish.cu read.cu -L/opt/maca/lib -lmcruntime -o "$H/visibility.so"
for name in quant quant512 join;do
 /opt/maca/tools/cu-bridge/bin/nvcc --offload-arch=xcore1600 -Xcompiler -fPIC -gencode=arch=compute_87,code=sm_87 -include sgl_kernel/maca_compat.h -DSGL_CUDA_ARCH=870 -std=c++20 -O3 --expt-relaxed-constexpr -use_fast_math -I"$tvm/include" -I"$jit/include" -I"$jit/csrc" -c "$name.cu" -o "$H/$name.o"
 c++ "$H/$name.o" -shared -L"$tvm/lib" -ltvm_ffi -L/opt/maca/lib -L/opt/maca/lib64 -lruntime_cu -o "$H/$name.so"
done
install -m 755 "$H/quant512.so" "$out/libquant512.so"
install -m 755 "$H/join.so" "$out/libdeliver.so"
install -m 755 "$H/visibility.so" "$H/quant.so" "$out/"
