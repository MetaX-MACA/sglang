"""MACA build of upstream Humming's C++ launcher; no alternate matmul path."""
import hashlib
from pathlib import Path

from filelock import FileLock


def prepare_launcher(package, cache):
    root = Path(package)/'csrc/launcher'
    files = {p.name:p.read_text() for p in root.iterdir() if p.suffix in ('.h','.cpp')}
    elf=files['elf.h']
    old='(sym.st_info & 0xF) == 2 && (sym.st_other & 0x10) != 0'
    assert old in elf
    elf=elf.replace(old,'((sym.st_info & 0xF) == 2 || (sym.st_info & 0xF) == 10) && sym.st_shndx != 0')
    # NVIDIA cubin uses section-relative values; MACA ELF uses virtual addresses.
    elf=elf.replace('shdr.sh_offset + sym.st_value','shdr.sh_offset + sym.st_value - shdr.sh_addr')
    files['elf.h']=elf
    files['tma.h']='''#pragma once
#include "./torch_api.h"
struct alignas(64) HummingMacaTensorMap { uint64_t opaque[16]; };
#define CUtensorMap HummingMacaTensorMap
inline CUtensorMap make_tma_desc(std::optional<Tensor> tensor,
    std::vector<uint32_t> dims,uint32_t swizzle=0,const char* name="tensor") {
  ASSERT_CHECK(!tensor.has_value() || dims.empty(), "TMA is disabled on the MACA Humming backend");
  return {};
}
'''
    source=files['launcher.cpp']
    start=source.index('  CUlaunchConfig config = {};')
    end=source.index('  return c;', start)
    source=source[:start]+'''  ASSERT_CHECK(kernel_data.multi_cast_size_a == 1 && kernel_data.multi_cast_size_b == 1,
               "Cluster launch is disabled on the MACA Humming backend");
  CUfunction &func = kernel_data.func;
  check_curesult(cuFuncSetAttribute(func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                  kernel_data.smem_size), "cuFuncSetAttribute");
  check_curesult(cuLaunchKernel(func, num_ctas, 1, 1, kernel_data.num_threads, 1, 1,
                             kernel_data.smem_size, get_current_cuda_stream(dev),
                             kernel_args, nullptr), "cuLaunchKernel");

'''+source[end:]
    files['launcher.cpp']=source
    digest=hashlib.sha256(''.join(k+v for k,v in sorted(files.items())).encode()).hexdigest()[:16]
    dest=Path(cache)/'maca-launcher'/digest
    dest.mkdir(parents=True,exist_ok=True)
    with FileLock(str(dest) + ".lock"):
        for name, content in files.items():
            target = dest / name
            if not target.exists() or target.read_text() != content:
                temporary = target.with_suffix(target.suffix + ".tmp")
                temporary.write_text(content)
                temporary.replace(target)
    return dest


def install_launcher(root):
    import humming
    import humming.ops as ops
    import humming.ops.utils as utils
    from humming.utils.jit import get_humming_cache_dir
    import torch.utils.cpp_extension

    def initialize():
        if utils._launcher_inited:
            return
        build=prepare_launcher(Path(humming.__file__).parent,get_humming_cache_dir())
        bridge=Path(root)/'tools/cu-bridge'
        torch.utils.cpp_extension.load(
            name='humming_launcher_maca', sources=[str(build/'launcher.cpp')],
            extra_include_paths=[str(bridge/'include'), str(bridge/'include/cccl')],
            extra_ldflags=[f'-L{bridge}/lib', f'-L{root}/lib', '-lcuda', '-lmcruntime',
                           '-lc10_cuda','-ltorch_cuda'],
            extra_cflags=['-O2','-DUSE_TORCH_STABLE_API=0'],
            build_directory=str(build), is_python_module=False, verbose=True)
        utils._launcher_inited=True

    utils.init_humming_launcher=initialize
    ops.init_humming_launcher=initialize
