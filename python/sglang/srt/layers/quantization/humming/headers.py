"""Generate C600U-compatible headers for Humming 0.1.12."""
import hashlib
import os
from pathlib import Path
import re


def patch_mma_code(code):
    if 'class MmaOpClass {' not in code:
        return code
    start, end = code.index('class MmaOpClass {'), code.index('class LayerConfig {')
    section = code[start:end]
    if 'mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32' in section:
        function = 'humming_maca_m16n8k32_f8'
        block = re.search(r'BLOCK_SHAPE_N = (\d+);', code)
        warp = re.search(r'WARP_SHAPE_N = (\d+);', code)
        if not block or not warp:
            raise RuntimeError('Cannot verify adjacent N warp layout')
        nwarps = int(block[1]) // int(warp[1])
        if nwarps >= 2 and nwarps % 2 == 0:
            function = 'humming_maca_m16n8k32_f8_pair_n'
    elif 'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32' in section:
        function = 'humming_maca_m16n8k16_bf16'
    else:
        raise NotImplementedError('Unported Humming MMA atom')
    section, count = re.subn(r'asm volatile\(.*?\);', function+'(a,b,c,d);', section, flags=re.S)
    if count != 1:
        raise RuntimeError('Humming generated MMA structure changed')
    return '#include <humming_maca_types.cuh>\n#include <humming_maca_mma.cuh>\n' + code[:start]+section+code[end:]


def patch_wmma_native_accum(source):
    """Keep native C fragments only where upstream per-K scale work is a no-op."""
    replacements = {
        '  Ctx &ctx;': '  using BlockShape = typename Ctx::BlockShape;\n  static constexpr bool kMacaNativeAccum = ElementA::kBits == 8 &&\n      kUseFusedE8m0Scale && Ctx::kInputScaleGroupSize == 0 &&\n      BlockShape::N / WarpShape::N >= 2 &&\n      (BlockShape::N / WarpShape::N) % 2 == 0;\n  Ctx &ctx;',
        '          MmaOpClass::fma(regs_a[buffer_id][m][k], regs_b[buffer_id][j][k], regs_c[0][m][j], regs_c[0][m][j]);\n          arith.may_apply_as_and_bs_on_mma_c(regs_c_as_ptr(), m, j, k, iter_id);': '          if constexpr (kMacaNativeAccum) {\n            humming_maca_pair_native_accum(regs_a[buffer_id][m][k], regs_b[buffer_id][j][k],\n                reinterpret_cast<float*>(regs_c[0][m][j]), reinterpret_cast<float*>(regs_c[0][m][j]));\n          } else {\n            MmaOpClass::fma(regs_a[buffer_id][m][k], regs_b[buffer_id][j][k], regs_c[0][m][j], regs_c[0][m][j]);\n            arith.may_apply_as_and_bs_on_mma_c(regs_c_as_ptr(), m, j, k, iter_id);\n          }',
        '    uint32_t index = 0;': '    if constexpr (kMacaNativeAccum) {\n      PRAGMA_UNROLL\n      for (uint32_t m = 0; m < WarpShape::M / MmaShape::M; ++m) {\n        PRAGMA_UNROLL\n        for (uint32_t j = 0; j < WarpShape::N / MmaShape::N; ++j) {\n          humming_maca_native_to_cuda(reinterpret_cast<float*>(regs_c[0][m][j]));\n        }\n      }\n    }\n    uint32_t index = 0;'
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise RuntimeError('Humming WMMA native-accumulator patch target changed')
        source = source.replace(old, new)
    source = source.replace('humming_maca_pair_native_accum(', 'humming_maca_pair_native_a_accum(')
    source = source.replace('Ctx::kInputScaleGroupSize == 0 &&', 'Ctx::kInputScaleGroupSize == 0 && MmaShape::M == 16 && WarpShape::M % 16 == 0 &&')
    return '#include <humming_maca_mma.cuh>\n' + source


def patch_native_a_loader(source):
    anchor = '    const uint32_t lane_id = ctx.lane_id();'
    if source.count(anchor) != 1:
        raise RuntimeError('Humming A loader patch target changed')
    direct = r"""
    if constexpr (!Ctx::kUseMxmma && !Ctx::kUseWgmma &&
                  ElementA::kBits == 8 && Ctx::kUseFusedE8m0Scale &&
                  Ctx::kInputScaleGroupSize == 0 && MmaShape::M == 16 &&
                  WarpShape::M % 16 == 0 && BlockShape::N / WarpShape::N >= 2 &&
                  (BlockShape::N / WarpShape::N) % 2 == 0) {
      unsigned lane = threadIdx.x % 64;
      unsigned smem_uint = offsetof(SharedStorage, stages) +
          stage_id * sizeof(typename SharedStorage::StageStorage);
      unsigned smem_base = smem_uint / 128 % (BlockShape::K * ElementA::kBits == 512 ? 4 : 8);
      PRAGMA_UNROLL
      for (unsigned m = 0; m < WarpShape::M / 16; ++m) {
        PRAGMA_UNROLL
        for (unsigned reg = 0; reg < 2; ++reg) {
          unsigned k = (lane / 16) * 8 + reg * 4;
          unsigned row = ctx.m_warp_offset() + m * 16 + lane % 16;
          unsigned col = iter_id * 2 + ctx.k_warp_id() * (Ctx::kWarpIters * 2) + k / 16;
          if constexpr (BlockShape::K * ElementA::kBits > 1024) {
            row = BlockShape::M * (col / 8) + row;
            col = (col % 8) ^ ((row + smem_base) % 8);
          } else if constexpr (BlockShape::K * ElementA::kBits == 1024) {
            col ^= (row + smem_base) % 8;
          } else if constexpr (BlockShape::K * ElementA::kBits == 512) {
            col += row % 2 * 4;
            row /= 2;
            col ^= (row + smem_base) % 4;
          }
          regs_ptr[m * 4 + reg] = reinterpret_cast<const unsigned*>(smem_ptr + row * 8 + col)[(k % 16) / 4];
        }
      }
      return;
    }
"""
    return source.replace(anchor, direct + anchor)


def declarations(source):
    # These upstream headers contain only free void functions (no class bodies).
    declarations = re.findall(
        r"(?:template\s*<[^>]+>\s*)?CUDA_INLINE\s+void\s+\w+\s*\([^)]*\)\s*(?=\{)", source)
    if not declarations:
        raise RuntimeError("Upstream unsupported-intrinsic header changed")
    return '#pragma once\n#include <humming/utils/base.cuh>\n' + '\n'.join(
        x.replace('CUDA_INLINE', '__device__') +
        ' __attribute__((error("Unsupported Humming MACA pipeline feature")));'
        for x in declarations)


def prepare_headers(include_dir, cache_dir):
    root = Path(include_dir)
    files = {}
    for relative in ('utils/ptx/tma.cuh', 'utils/ptx/wgmma.cuh'):
        files[relative] = declarations((root/'humming'/relative).read_text())
    files['utils/ptx/barrier.cuh'] = r'''
#pragma once
#include <humming/utils/base.cuh>
template <uint32_t S, uint32_t T, uint32_t B=1>
CUDA_INLINE uint32_t sync_part_threads() {
  static_assert(S == T, "Partial CTA barriers are not yet ported");
  __syncthreads(); return 0;
}
template <bool Cluster> CUDA_INLINE void mbarrier_init_sync() {
  static_assert(!Cluster, "Cluster barriers are unsupported"); __syncthreads();
}
template <uint32_t S=0, uint32_t T=0> __device__ void barrier_acquire(int*,int)
  __attribute__((error("Stream-K is not yet ported")));
template <uint32_t S=0, uint32_t T=0> __device__ void barrier_acquire2(int*,int)
  __attribute__((error("Stream-K is not yet ported")));
template <uint32_t S=0, uint32_t T=0> __device__ void barrier_release(int*,bool=false)
  __attribute__((error("Stream-K is not yet ported")));
template <uint32_t S=0, uint32_t T=0> __device__ void barrier_release2(int*,int32_t)
  __attribute__((error("Stream-K is not yet ported")));
__device__ void mbarrier_wait(void*,bool,const char*="Humming mbarrier timeout")
  __attribute__((error("Async barriers are not yet ported")));
template <bool Cluster=false> __device__ void mbarrier_arrive(void*)
  __attribute__((error("Async barriers are not yet ported")));
'''.replace('const char*=', 'const char* =')
    legacy = (root/'humming/utils/ptx/legacy_load.cuh').read_text()
    middle = legacy[legacy.index('template <bool use_cp_async, uint32_t num_int4s'):legacy.index('CUDA_INLINE void cp_async_commit_group')]
    files['utils/ptx/legacy_load.cuh'] = Path(__file__).with_name('humming_maca_copy.cuh').read_text() + '\n' + middle
    files['utils/ptx/shared.cuh'] = r'''
#pragma once
#include <humming/utils/base.cuh>
// Preserve each logical 32-lane ldmatrix fragment on a physical wave64.
template<int Count> CUDA_INLINE void ld_shared(const int4* ptr,int4* regs) {
  static_assert(Count==1 || Count==2 || Count==4);
  unsigned* out=reinterpret_cast<unsigned*>(regs);
  unsigned lane=threadIdx.x%32;
  #pragma unroll
  for(unsigned i=0;i<Count;++i) {
    auto address=__shfl_sync(~0ULL,reinterpret_cast<unsigned long long>(ptr),i*8+lane/4,32);
    out[i]=reinterpret_cast<const unsigned*>(address)[lane%4];
  }
}
template<int Count> CUDA_INLINE void st_shared(const int4* ptr,int4* regs) {
  static_assert(Count==1 || Count==2 || Count==4);
  unsigned* in=reinterpret_cast<unsigned*>(regs);
  unsigned lane=threadIdx.x%32;
  #pragma unroll
  for(unsigned i=0;i<Count;++i) {
    auto address=__shfl_sync(~0ULL,reinterpret_cast<unsigned long long>(ptr),i*8+lane/4,32);
    reinterpret_cast<unsigned*>(address)[lane%4]=in[i];
  }
}
'''
    files['utils/ptx/math.cuh'] = r'''
#pragma once
#include <humming/utils/base.cuh>
template<uint32_t LUT> CUDA_INLINE uint32_t lop3(uint32_t a,uint32_t b,uint32_t c) {
  uint32_t out=0;
  #pragma unroll
  for(unsigned i=0;i<8;++i) if((LUT>>i)&1)
    out |= ((i&4)?a:~a) & ((i&2)?b:~b) & ((i&1)?c:~c);
  return out;
}
CUDA_INLINE uint32_t lop3_and_or(uint32_t a,uint32_t b,uint32_t c) {return (a&b)|c;}
CUDA_INLINE uint32_t lop3_and_xor(uint32_t a,uint32_t b,uint32_t c) {return (a&b)^c;}
'''
    files['utils/ptx/warp.cuh'] = r'''
#pragma once
#include <humming/utils/base.cuh>
CUDA_INLINE uint32_t warp_reduce_add(uint32_t value) {
  #pragma unroll
  for(unsigned delta=16;delta;delta/=2) value+=__shfl_xor_sync(~0ULL,value,delta,32);
  return value;
}
'''
    # Keep upstream template implementations, with explicit logical-warp shuffle
    # width and full physical-wave participation where no 32-lane subset exists.
    relative = 'epilogue/smem_writer.cuh'
    source = (root/'humming'/relative).read_text()
    files[relative] = source.replace('__shfl_xor_sync(0xffffffff, val, 4)',
                                     '__shfl_xor_sync(~0ULL, val, 4, 32)')
    relative = 'memory/g2s_pipeline.cuh'
    # cuda_runtime already brings the SDK barrier helpers. Including its separate
    # legacy primitives header again causes duplicate definitions in MACA 3.10.
    files[relative] = (root/'humming'/relative).read_text().replace(
        '#include <cuda_awbarrier_primitives.h>', '')
    relative = 'datatype/base_conversion.cuh'
    source = (root/'humming'/relative).read_text()
    for old,new in [('__nv_fp8_e8m0','uint8_t'),('__nv_fp8x2_e8m0','uint16_t'),
                    ('__nv_fp8x4_e8m0','uint32_t')]:
        source=source.replace(old,new)
    files[relative]=source
    relative = 'kernel/humming.cuh'
    # With TMA disabled these are plain pointer values, not address-taken tensor
    # descriptors; grid-constant parameter storage is unnecessary for this ABI.
    files[relative] = (root/'humming'/relative).read_text().replace('__grid_constant__ ', '')
    files['mma/wmma.cuh'] = patch_wmma_native_accum((root/'humming/mma/wmma.cuh').read_text())
    files['memory/s2r_loader/loader_a.cuh'] = patch_native_a_loader((root/'humming/memory/s2r_loader/loader_a.cuh').read_text())
    from . import native_b

    native_b.patch_sources(files, root)
    atom = Path(__file__).with_name('humming_maca_mma.cuh').read_text()
    digest = hashlib.sha256((atom+''.join(k+v for k,v in sorted(files.items()))).encode()).hexdigest()[:16]
    overlay = Path(cache_dir)/'maca-main-include'/digest
    from filelock import FileLock

    outputs = {str(Path("humming") / name): source for name, source in files.items()}
    outputs["humming_maca_mma.cuh"] = atom
    outputs["humming_maca_types.cuh"] = """#pragma once
#include <cuda_runtime.h>
#include <cstdint>
// Used only to parse discarded TMA templates; TMA is rejected on MACA.
struct alignas(64) HummingMacaTensorMap { uint64_t opaque[16]; };
#define CUtensorMap HummingMacaTensorMap
"""
    overlay.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(overlay) + ".lock"):
        for relative, source in outputs.items():
            target = overlay / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.read_text() == source:
                continue
            temporary = target.with_name(target.name + f".{os.getpid()}.tmp")
            temporary.write_text(source)
            temporary.replace(target)
    return overlay
