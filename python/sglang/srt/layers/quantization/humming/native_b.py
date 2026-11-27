"""Default-off native B loads for the validated WarpN16 FP4/E8M0 path."""


CONDITION = """ElementA::kBits == 8 && Ctx::kUseFusedE8m0Scale &&
                  Ctx::kInputScaleGroupSize == 0 && Ctx::kWeightScaleGroupSize == 32 &&
                  WarpShape::N == 16 && WarpShape::M % 16 == 0 &&
                  BlockShape::N / WarpShape::N >= 2 &&
                  (BlockShape::N / WarpShape::N) % 2 == 0 &&
                  !Ctx::kUseWgmma && !Ctx::kUseMxmma && !Ctx::kUsePackedKLayout"""


def patch_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError('Native B patch target changed: '+old[:100])
    return source.replace(old,new)


def patch_sources(files, root):
    relative='memory/s2r_loader/loader_b.cuh'
    source=(root/'humming'/relative).read_text()
    anchor='    if constexpr (Ctx::kUsePackedKLayout) return load_packed_k(smem_ptr, regs_ptr, iter_id);'
    insert=r"""
    if constexpr (CONDITION && ElementB::kBits == 4) {
      unsigned lane=threadIdx.x%64, row=lane%16, group=lane/16;
      unsigned base=32*(ctx.n_warp_id()/2);
      if constexpr (K_WARPS > 1)
        base += TRUE_N_WARPS*32*Ctx::kWarpIters*ctx.k_warp_id();
      const unsigned* raw=reinterpret_cast<const unsigned*>(smem_ptr+kSmemStride*iter_id);
      using Shape = typename Ctx::ProblemShape;
      if constexpr (Shape::N == 576 && Shape::K == 5120 && BlockShape::M == 16) {
        PRAGMA_UNROLL
        for(unsigned reg=0;reg<2;++reg) {
          unsigned k=group*8+reg*4;
          unsigned source_lane=(row%8)*4+(k%16)/4;
          const unsigned* ptr=raw+(base+source_lane)*4+(row/8)*2;
          uint2 pair=*reinterpret_cast<const uint2*>(ptr);
          regs_ptr[reg]=pair.x;
          regs_ptr[2+reg]=pair.y;
        }
      } else {
        PRAGMA_UNROLL
        for(unsigned j=0;j<2;++j) {
          PRAGMA_UNROLL
          for(unsigned reg=0;reg<2;++reg) {
            unsigned k=group*8+reg*4;
            unsigned source_lane=(row%8)*4+(k%16)/4;
            regs_ptr[j*2+reg]=raw[(base+source_lane)*4+(row/8)*2+j];
          }
        }
      }
      return;
    }
""".replace('CONDITION',CONDITION)
    files[relative]=patch_once(source,anchor,anchor+insert)
    relative='memory/s2r_loader/loader_bs.cuh'
    source=(root/'humming'/relative).read_text()
    anchor="""  void load_layout1(const int4 *smem_ptr, uint32_t *regs_ptr, int32_t iter_id) {
    uint32_t lane_id = ctx.lane_id();
    uint32_t n_warp_id = ctx.n_warp_id();"""
    insert=r"""
    if constexpr (CONDITION) {
      unsigned row=threadIdx.x%16;
      lane_id=(row%8)*4;
      n_warp_id=(n_warp_id/2)*2+row/8;
    }
""".replace('CONDITION',CONDITION)
    files[relative]=patch_once(source,anchor,anchor+insert)
    relative='mma/wmma.cuh'
    source=files[relative]
    anchor='  Ctx &ctx;'
    declaration='  static constexpr bool kMacaNativeB = kMacaNativeAccum && ElementB::kBits == 4 && '+CONDITION+';\n'
    source=patch_once(source,anchor,declaration+anchor)
    anchor='  void transform_b(uint32_t buffer_id, uint32_t iter_id) {'
    insert=r"""
    if constexpr (kMacaNativeB) {
      const unsigned* qb=regs_qb[buffer_id];
      const unsigned char* scales=reinterpret_cast<const unsigned char*>(arith.bs[buffer_id]);
      unsigned* native=reinterpret_cast<unsigned*>(regs_b[buffer_id]);
      bool high=(threadIdx.x%64)/16>=2;
      PRAGMA_UNROLL
      for(unsigned j=0;j<2;++j) {
        humming_maca_convert_b_pair(qb + 2*j, scales[j], high, native + 2*j);
      }
      return;
    }
"""
    source=patch_once(source,anchor,anchor+insert)
    source=patch_once(source,'humming_maca_pair_native_a_accum(regs_a[buffer_id][m][k], regs_b[buffer_id][j][k],',
                     'humming_maca_b_dispatch<kMacaNativeB>(regs_a[buffer_id][m][k], regs_b[buffer_id][j][k],')
    helper=r"""
#include <humming_maca_mma.cuh>
template<bool Native> CUDA_INLINE void humming_maca_b_dispatch(
    const unsigned* a,const unsigned* b,const float* c,float* d) {
  if constexpr (Native) humming_maca_native_ab_accum(a,b,c,d);
  else humming_maca_pair_native_a_accum(a,b,c,d);
}
// Mode-2 repack interleaves sign bits separately from FP4 magnitudes.
// Feed eight *positive* E2M1 nibbles to one packed conversion, then
// restore the original sign of each byte in native B fragment order.
CUDA_INLINE void humming_maca_convert_b_pair(const unsigned* qb, unsigned scale,
                                             bool high, unsigned* out) {
  const unsigned shift = high ? 16 : 0;
  const unsigned first = (qb[0] >> shift) & 0x7777u;
  const unsigned second = (qb[1] >> shift) & 0x7777u;
  // The reference LUT emits E2M1 * 2^(scale-6) in E4M3.
  // E8M0 unity is 127. Duplicate the exponent in both scale bytes.
  const unsigned short microscale = (scale + 121u) * 0x0101u;
  const unsigned long long fp8 =
      __builtin_mxc_cvt_pk8_f4tof8_scale_lo(first | (second << 16), microscale);
  out[0] = static_cast<unsigned>(fp8) | ((high ? qb[0] : qb[0] << 4) & 0x80808080u);
  out[1] = static_cast<unsigned>(fp8 >> 32) | ((high ? qb[1] : qb[1] << 4) & 0x80808080u);
}
"""
    # CUDA_INLINE is defined by upstream utils; place helpers after its include.
    source=patch_once(source,'#include <humming/utils/all.cuh>', '#include <humming/utils/all.cuh>\n'+helper)
    files[relative]=source
