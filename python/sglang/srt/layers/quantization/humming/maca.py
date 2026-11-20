"""Experimental compiler bridge for validating upstream Humming on MACA.

This is opt-in: CUDA Driver ABI resolution must use the SDK's cu-bridge library
before Python starts. It does not change the reported device architecture or
substitute a different GEMM implementation.
"""
import hashlib
import importlib
import os
from pathlib import Path
import struct
import subprocess


def get_maca_kernel_candidates(path):
    """Read defined ELF functions without NVIDIA's st_other kernel marker.

    These are candidates, not proof of an exported GPU entry point. Humming
    still matches its requested kernel name and calls cuModuleGetFunction.
    MACA code objects can use STT_FUNC or processor-specific kernel type 10.
    """
    data = Path(path).read_bytes()
    if len(data) < 64 or data[:6] != b"\x7fELF\x02\x01":
        raise ValueError(f"Expected a little-endian ELF64 MACA module: {path}")
    section_offset = struct.unpack_from("<Q", data, 40)[0]
    section_size, count = struct.unpack_from("<HH", data, 58)
    if section_size < 64 or section_offset + count * section_size > len(data):
        raise ValueError("Invalid ELF section table")
    sections = [struct.unpack_from("<IIQQQQIIQQ", data,
                                  section_offset + i * section_size)
                for i in range(count)]
    names = []
    for section in sections:
        if section[1] not in (2, 11):  # SHT_SYMTAB, SHT_DYNSYM
            continue
        offset, size, link, stride = section[4], section[5], section[6], section[9]
        if stride < 24 or size % stride or offset + size > len(data) or link >= count:
            raise ValueError("Invalid ELF symbol table")
        strings = sections[link]
        start, length = strings[4], strings[5]
        if strings[1] != 3 or start + length > len(data):
            raise ValueError("Invalid ELF symbol strings")
        for pos in range(offset, offset + size, stride):
            name, info, _, defined, _, _ = struct.unpack_from("<IBBHQQ", data, pos)
            if info & 15 not in (2, 10) or defined == 0 or name == 0:
                continue
            if name >= length:
                raise ValueError("ELF symbol name is outside string table")
            end = data.index(b"\0", start + name, start + length)
            value = data[start + name:end].decode("utf-8")
            if value not in names:
                names.append(value)
    return names


class MacaDriver:
    """Humming-local Driver proxy; never replace cuda.bindings globally."""

    def __init__(self, driver):
        self.driver = driver

    def __getattr__(self, name):
        return getattr(self.driver, name)

    def cuLaunchKernelEx(self, config, function, arguments, extra):
        if config.numAttrs:
            raise NotImplementedError("MACA launch attributes need an explicit port")
        result = self.driver.cuLaunchKernel(
            function, config.gridDimX, config.gridDimY, config.gridDimZ,
            config.blockDimX, config.blockDimY, config.blockDimZ,
            config.sharedMemBytes, config.hStream, arguments, extra,
        )
        if result[0] != self.driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"Humming MACA cuLaunchKernel failed: {result[0]}")
        return result


def prepare_repack_include(include_dir, cache_dir):
    """Narrow repack's includes without changing its indexing or arithmetic."""
    from filelock import FileLock

    relative = Path("humming/kernel/process.cuh")
    source = (Path(include_dir) / relative).read_text()
    old = "#include <humming/utils/all.cuh>"
    if source.count(old) != 1:
        raise RuntimeError("Unrecognized upstream Humming repack header")
    # Repack only needs base macros and integer helpers. The broad all.cuh
    # pulls in SM90 TMA instructions even though this kernel never uses them.
    patched = source.replace(old, "#include <cassert>\n#include <humming/utils/base.cuh>")
    digest = hashlib.sha256(patched.encode()).hexdigest()[:16]
    overlay = Path(cache_dir) / "maca-include" / digest
    target = overlay / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(overlay) + ".lock"):
        if not target.exists():
            target.write_text(patched)
    return overlay


def install_maca_compiler():
    import humming
    import torch
    from humming.jit.compiler import NVCCCompiler
    from humming.jit.runtime import KernelRuntime
    import humming.jit.runtime as runtime
    from humming.utils.jit import get_humming_cache_dir
    import cuda.bindings.driver as driver

    if getattr(runtime, '_maca_bridge_signature', None):
        return runtime._maca_bridge_signature
    if humming.__version__ != '0.1.12':
        raise RuntimeError('Experimental MACA bridge is validated against Humming 0.1.12 only')
    if not torch.cuda.is_available() or "MetaX" not in torch.cuda.get_device_name():
        raise RuntimeError("The Humming MACA bridge requires a MetaX device")
    root = Path(os.environ.get("MACA_PATH", "/opt/maca"))
    compiler = root / "tools/cu-bridge/bin/cucc"
    if not compiler.is_file():
        raise RuntimeError(f"MACA CUDA-compatible compiler missing: {compiler}")
    os.environ["MACA_PATH"] = str(root)
    overlay = prepare_repack_include(NVCCCompiler.humming_include_dir(),
                                     get_humming_cache_dir())
    from . import headers
    main_overlay = headers.prepare_headers(NVCCCompiler.humming_include_dir(),
                                            get_humming_cache_dir())

    class MACACompiler(NVCCCompiler):
        @staticmethod
        def include_dirs():
            return [str(main_overlay), str(overlay), *NVCCCompiler.include_dirs()]

        @classmethod
        def compile(cls, code, *args, **kwargs):
            return super().compile(headers.patch_mma_code(code), *args, **kwargs)

        @classmethod
        def _get_env(cls):
            return {"binaries": {"nvcc": str(compiler)}}

        @classmethod
        def signature(cls):
            version = subprocess.check_output(
                [str(compiler), "--version"], text=True, timeout=30
            ).strip()
            # Keep MACA-generated binaries separate from NVIDIA cache entries;
            # cucc reports an mxcc version, not an NVIDIA nvcc release string.
            adapter_hash = hashlib.sha256(b''.join(
                path.read_bytes() for path in sorted(Path(__file__).parent.iterdir())
                if path.suffix in (".py", ".cuh"))).hexdigest()
            return f"maca-cucc+{version}+{adapter_hash}"

    KernelRuntime._get_compiler = staticmethod(lambda: MACACompiler)
    runtime.get_cubin_kernel_names = get_maca_kernel_candidates
    proxy = MacaDriver(driver)
    for name in ("process_mxfp4", "repack_weight"):
        importlib.import_module("humming.kernel." + name).cbd = proxy
    from humming.kernel.humming import HummingKernel
    from humming import dtypes
    def check_c600u_dtype(self):
        if self.a_dtype != dtypes.float8e4m3:
            raise NotImplementedError('The experimental MACA Humming port supports W4A8/FP8 only')
        # C600U reports CUDA compatibility 8.7 but implements FP8. This gate
        # enables compiler validation of that path, not a claim of kernel support.
        if torch.cuda.get_device_name() not in ("MetaX C600-U", "MetaX C600-UL"):
            raise NotImplementedError("FP8 Humming validation is limited to C600U")
        assert self.b_dtype == dtypes.float4e2m1
        assert self.c_dtype == dtypes.bfloat16
        assert not self.use_f16_accum
        assert self.use_fused_e8m0_scale

    HummingKernel.check_dtype = check_c600u_dtype
    original_check_config = HummingKernel.check_config

    def check_maca_config(self):
        original_check_config(self)
        assert self.num_threads % 64 == 0, 'MMA adapter requires complete wave64 groups'
        if self.use_cp_async:
            assert self.num_stages == 2, 'Direct-copy experiment only validates two stages'
        assert not self.use_stream_k, "MACA Humming requires non-Stream-K scheduling"
        assert not any((self.use_tma,
                        self.use_mbarrier, self.use_warp_spec))
        assert self.multi_cast_size_a == self.multi_cast_size_b == 1

    HummingKernel.check_config = check_maca_config
    from .launcher import install_launcher

    install_launcher(root)
    runtime._maca_bridge_signature = MACACompiler.signature()
    return runtime._maca_bridge_signature


def get_maca_tuning_configs():
    """Select M16 for small routed batches and M32 for larger prefills."""
    prefill = {
        "block_shape": (32, 64, 128), "warp_shape": (32, 16, 128),
        "num_stages": 2, "num_ctas_per_sm": 32,
        "use_tma": False, "use_stream_k": False, "use_cp_async": True,
        "use_mbarrier": False, "use_warp_spec": False,
    }
    small = {**prefill, "block_shape": (16, 64, 128), "warp_shape": (16, 16, 128)}
    return [(0, 1152, small), (1152, 2**31 - 1, prefill)]
