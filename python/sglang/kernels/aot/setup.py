# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# Copyright 2025 SGLang Team. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import ast
import os
import platform
import runpy
import sys
from pathlib import Path

from setuptools import find_packages, setup

try:
    import torch

    torch_version = torch.__version__
except ImportError:
    torch_version = "unknown"

root = Path(__file__).parent.resolve()
version = runpy.run_path(str(root / "python/sgl_kernel/version.py"))["__version__"]
platform_helpers = runpy.run_path(str(root / "python/sgl_kernel/platform.py"))
is_maca = platform_helpers["is_maca"]
use_mcoplib = platform_helpers["use_mcoplib"]
version += f"+maca{os.environ.get('MACA_AI_VERSION', '0.0.0.0')}"
version += f".torch{torch_version.split('+')[0]}"
setup_kwargs = dict(
    name="sglang-kernel",
    version=version,
    packages=find_packages(where="python"),
    package_dir={"": "python"},
)

# Keep mcoplib's operators, but build HiCache from this tree: older vendor
# binaries pass CPU virtual addresses to kernels for registered host memory.
if use_mcoplib(is_maca(torch_version) or torch_version == "unknown"):
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    # The Python wrappers are the source of truth for locally exported APIs.
    wrappers = ast.parse((root / "python/sgl_kernel/kvcacheio.py").read_text())
    exports = sorted({
        node.func.attr
        for node in ast.walk(wrappers)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "_hicache_ops"
    })
    bindings_dir = root / "build/hicache_bindings"
    bindings_dir.mkdir(parents=True, exist_ok=True)
    bindings = "".join(f'  m.def("{name}", &{name});\n' for name in exports)
    bindings_file = bindings_dir / "maca_exports.inc"
    if not bindings_file.exists() or bindings_file.read_text() != bindings:
        bindings_file.write_text(bindings)

    # The sgl-kernel install is the only native build step on a MACA host,
    # so it also builds the metax_sol_attn extensions (see the shared hook).
    _metax_sol_hook = root.parent / "metax_sol_attn" / "build_hook.py"
    if _metax_sol_hook.is_file():
        import importlib.util

        _spec = importlib.util.spec_from_file_location(
            "metax_sol_build_hook", _metax_sol_hook
        )
        _hook = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_hook)
        _hook.ensure_built()
    setup(
        **setup_kwargs,
        ext_modules=[CUDAExtension(
            name="sgl_kernel._hicache_ops",
            sources=["csrc/kvcacheio/maca_bindings.cu"],
            include_dirs=[str(root / "include"), str(root.parent / "jit/include"),
                          str(bindings_dir)],
            extra_compile_args={
                "cxx": ["-O3", "-fvisibility=hidden"],
                "nvcc": ["-O3", "-DUSE_MACA=1", "-include",
                         "sgl_kernel/maca_compat.h", "-Xcompiler", "-fvisibility=hidden"],
            },
            extra_link_args=["-Wl,-Bsymbolic"],
        )],
        cmdclass={"build_ext": BuildExtension},
    )
    sys.exit(0)

import flashinfer
import torch
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

maca_path = Path(os.getenv("MACA_PATH", "/opt/maca")).resolve()
flashinfer_path = Path(flashinfer.__file__).parent.resolve()

if "bdist_wheel" in sys.argv and "--plat-name" not in sys.argv:
    sys.argv.extend(["--plat-name", f"manylinux2014_{platform.machine()}"])


def _get_cuda_version():
    if torch.version.cuda:
        return tuple(map(int, torch.version.cuda.split(".")))
    return (0, 0)


def _get_device_sm():
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        return major * 10 + minor
    return 0


operator_namespace = "sgl_kernel"

include_dirs = [
    root / "include",
    root / "csrc",
    root.parent / "jit" / "include",
    maca_path / "include",
    flashinfer_path / "data" / "include",
    flashinfer_path / "data" / "include" / "gemm",
    flashinfer_path / "data" / "csrc",
    "cublas",
]


nvcc_flags = [
    "-DUSE_MACA=1",
    # "-DNDEBUG",
    # f"-DOPERATOR_NAMESPACE={operator_namespace}",
    "-O3",
    "-Xcompiler",
    "-fPIC",
    "-gencode=arch=compute_75,code=sm_75",
    "-gencode=arch=compute_80,code=sm_80",
    "-gencode=arch=compute_89,code=sm_89",
    "-gencode=arch=compute_90,code=sm_90",
    "-std=c++17",
    "-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1",
    "-DCUTLASS_VERSIONS_GENERATED",
    "-DCUTE_USE_PACKED_TUPLE=1",
    "-DCUTLASS_TEST_LEVEL=0",
    "-DCUTLASS_TEST_ENABLE_CACHED_RESULTS=1",
    "-DCUTLASS_DEBUG_TRACE_LEVEL=0",
    "--ptxas-options=-v",
    "--expt-relaxed-constexpr",
    # "--expt-extended-lambda"
    # "--threads=32"
    # "-Xcompiler=-Wconversion",
    # "-Xcompiler=-fno-strict-aliasing",
    "-DFLASHINFER_ENABLE_BF16",
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF2_OPERATORS__",
]
nvcc_flags_fp8 = [
    "-DFLASHINFER_ENABLE_FP8",
    "-DFLASHINFER_ENABLE_FP8_E4M3",
    "-DFLASHINFER_ENABLE_FP8_E5M2",
]

sources = [
    "csrc/allreduce/custom_all_reduce.cu",
    "csrc/attention/merge_attn_states.cu",
    "csrc/elementwise/dsv4_norm_rope.cu",
    "csrc/elementwise/activation.cu",
    "csrc/elementwise/fused_add_rms_norm_kernel.cu",
    "csrc/elementwise/pos_enc.cu",
    "csrc/moe/moe_align_kernel.cu",
    "csrc/moe/moe_topk_softmax_kernels.cu",
    "csrc/moe/prepare_moe_input.cu",
    "csrc/grammar/apply_token_bitmask_inplace_cuda.cu",
    "csrc/kvcacheio/transfer.cu",
    "csrc/common_extension.cc",
    "csrc/mamba/causal_conv1d.cu",
    "csrc/elementwise/topk.cu",
    "csrc/elementwise/concat_mla.cu",
    "csrc/elementwise/copy.cu",
    "csrc/moe/moe_sum.cu",
    "csrc/moe/moe_sum_reduce.cu",
    "csrc/memory/weak_ref_tensor.cpp",
    "csrc/moe/fused_qknorm_rope_kernel.cu",
    "csrc/moe/moe_topk_sigmoid_kernels.cu",
]

enable_bf16 = os.getenv("SGL_KERNEL_ENABLE_BF16", "1") == "1"
enable_fp8 = os.getenv("SGL_KERNEL_ENABLE_FP8", "0") == "1"
enable_fp4 = os.getenv("SGL_KERNEL_ENABLE_FP4", "0") == "1"
enable_sm90a = os.getenv("SGL_KERNEL_ENABLE_SM90A", "0") == "1"
enable_sm100a = os.getenv("SGL_KERNEL_ENABLE_SM100A", "0") == "1"
cuda_version = _get_cuda_version()
sm_version = _get_device_sm()

if torch.cuda.is_available():
    if cuda_version >= (12, 0) and sm_version >= 90:
        nvcc_flags.append("-gencode=arch=compute_90a,code=sm_90a")
    if cuda_version >= (12, 8) and sm_version >= 100:
        nvcc_flags.append("-gencode=arch=compute_100,code=sm_100")
        nvcc_flags.append("-gencode=arch=compute_100a,code=sm_100a")
    else:
        nvcc_flags.append("-use_fast_math")
    if sm_version >= 90:
        nvcc_flags.extend(nvcc_flags_fp8)
    if sm_version >= 80:
        nvcc_flags.append("-DFLASHINFER_ENABLE_BF16")
else:
    # compilation environment without GPU
    if enable_sm100a:
        nvcc_flags.append("-gencode=arch=compute_100a,code=sm_100a")
    if enable_sm90a:
        nvcc_flags.append("-gencode=arch=compute_90a,code=sm_90a")
    if enable_fp4:
        nvcc_flags.append("-DENABLE_NVFP4=1")
    if enable_fp8:
        nvcc_flags.extend(nvcc_flags_fp8)
    if enable_bf16:
        nvcc_flags.append("-DFLASHINFER_ENABLE_BF16")

for flag in [
    "-D__CUDA_NO_HALF_OPERATORS__",
    "-D__CUDA_NO_HALF_CONVERSIONS__",
    "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-D__CUDA_NO_HALF2_OPERATORS__",
]:
    try:
        torch.utils.cpp_extension.COMMON_NVCC_FLAGS.remove(flag)
    except ValueError:
        pass

cxx_flags = ["-O3", "-DUSE_MACA=1"]
libraries = ["c10", "torch", "torch_python"]
extra_link_args = [
    "-Wl,-rpath,$ORIGIN/../../torch/lib",
    "-L/usr/lib/x86_64-linux-gnu",
    f"-L{maca_path}/lib",
]

ext_modules = [
    CUDAExtension(
        name="sgl_kernel.common_ops",
        sources=sources,
        include_dirs=include_dirs,
        extra_compile_args={
            "nvcc": nvcc_flags,
            "cxx": cxx_flags,
        },
        libraries=libraries,
        extra_link_args=extra_link_args,
        py_limited_api=False,
    ),
]

setup(
    **setup_kwargs,
    ext_modules=ext_modules,
    cmdclass={
        "build_ext": BuildExtension.with_options(use_ninja=True),
    },
    options={"bdist_wheel": {"py_limited_api": "cp39"}},
)
