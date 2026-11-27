#pragma once
#include <cuda_runtime.h>

// Experimental compatibility atom for Humming's m16n8k32 FP8 fragment.
// All 64 lanes must call together. Each physical wave evaluates two independent
// CUDA-style 32-lane fragments. This prioritizes correctness over throughput.
// PTX fragment contract: docs.nvidia.com/cuda/parallel-thread-execution/
// Native atom/layout: MACA SDK mctlass/arch/maca_mma.h and cute MMA traits.

template <typename T>
__device__ __forceinline__ T humming_maca_gather4(
    const T* registers, unsigned index, unsigned source) {
    T v0 = __shfl_sync(~0ULL, registers[0], source, 64);
    T v1 = __shfl_sync(~0ULL, registers[1], source, 64);
    T v2 = __shfl_sync(~0ULL, registers[2], source, 64);
    T v3 = __shfl_sync(~0ULL, registers[3], source, 64);
    return index == 0 ? v0 : index == 1 ? v1 : index == 2 ? v2 : v3;
}

template <bool FP8>
__device__ __forceinline__ void humming_maca_m16n8(
    const unsigned* a, const unsigned* b, const float* c, float* d) {
    const unsigned physical_lane = threadIdx.x % 64;
    const unsigned cuda_lane = physical_lane % 32;
    const unsigned native_row = physical_lane % 16;
    const unsigned native_group = physical_lane / 16;
    using V2 = __NATIVE_VECTOR__(2, unsigned);
    using V4 = __NATIVE_VECTOR__(4, float);

    #pragma unroll
    for (unsigned half = 0; half < 2; ++half) {
        V2 av, bv;
        #pragma unroll
        for (unsigned reg = 0; reg < 2; ++reg) {
            unsigned k = native_group * 8 + reg * 4;
            unsigned a_source = half * 32 + (native_row % 8) * 4 + (k % 16) / 4;
            unsigned a_index = native_row / 8 + (k / 16) * 2;
            av[reg] = humming_maca_gather4(a, a_index, a_source);
            unsigned b_source = half * 32 + (native_row % 8) * 4 + (k % 16) / 4;
            unsigned b0 = __shfl_sync(~0ULL, b[0], b_source, 64);
            unsigned b1 = __shfl_sync(~0ULL, b[1], b_source, 64);
            bv[reg] = native_row < 8 ? (k < 16 ? b0 : b1) : 0;
        }
        V4 cv;
        #pragma unroll
        for (unsigned reg = 0; reg < 4; ++reg) {
            unsigned col = native_group * 4 + reg;
            unsigned source = half * 32 + (native_row % 8) * 4 + (col % 8) / 2;
            unsigned index = (native_row / 8) * 2 + col % 2;
            float value = humming_maca_gather4(c, index, source);
            cv[reg] = col < 8 ? value : 0.f;
        }
        // Native output uses the orientation verified by the standalone probe.
        V4 result;
        if constexpr (FP8) result = __builtin_mxc_mma_16x16x32f8(bv, av, cv);
        else result = __builtin_mxc_mma_16x16x16bf16(bv, av, cv);
        float values[4] = {result[0], result[1], result[2], result[3]};
        #pragma unroll
        for (unsigned reg = 0; reg < 4; ++reg) {
            unsigned row = cuda_lane / 4 + (reg / 2) * 8;
            unsigned col = (cuda_lane % 4) * 2 + reg % 2;
            float value = humming_maca_gather4(values, col % 4, row + (col / 4) * 16);
            if (physical_lane / 32 == half) d[reg] = value;
        }
    }
}

// Only for adjacent logical N warps: their A fragments are identical.
// Pack their separate eight-column B/C tiles into one native 16-column atom.
__device__ __forceinline__ void humming_maca_m16n8k32_f8_pair_n(
    const unsigned* a, const unsigned* b, const float* c, float* d) {
    unsigned lane = threadIdx.x % 64;
    unsigned row = lane % 16, group = lane / 16;
    using V2 = __NATIVE_VECTOR__(2, unsigned);
    using V4 = __NATIVE_VECTOR__(4, float);
    V2 av, bv;
    #pragma unroll
    for (unsigned reg = 0; reg < 2; ++reg) {
        unsigned k = group * 8 + reg * 4;
        unsigned source = (row % 8) * 4 + (k % 16) / 4;
        av[reg] = humming_maca_gather4(a, row / 8 + (k / 16) * 2, source);
        unsigned bsource = (row / 8) * 32 + source;
        unsigned b0 = __shfl_sync(~0ULL, b[0], bsource, 64);
        unsigned b1 = __shfl_sync(~0ULL, b[1], bsource, 64);
        bv[reg] = k < 16 ? b0 : b1;
    }
    V4 cv;
    #pragma unroll
    for (unsigned reg = 0; reg < 4; ++reg) {
        unsigned col = group * 4 + reg;
        unsigned source = (col / 8) * 32 + (row % 8) * 4 + (col % 8) / 2;
        cv[reg] = humming_maca_gather4(c, (row / 8) * 2 + col % 2, source);
    }
    V4 result = __builtin_mxc_mma_16x16x32f8(bv, av, cv);
    float values[4] = {result[0], result[1], result[2], result[3]};
    #pragma unroll
    for (unsigned reg = 0; reg < 4; ++reg) {
        unsigned outrow = (lane % 32) / 4 + (reg / 2) * 8;
        unsigned col = (lane / 32) * 8 + (lane % 4) * 2 + reg % 2;
        d[reg] = humming_maca_gather4(values, col % 4, outrow + (col / 4) * 16);
    }
}

__device__ __forceinline__ void humming_maca_m16n8k32_f8(
    const unsigned* a, const unsigned* b, const float* c, float* d) {
    humming_maca_m16n8<true>(a,b,c,d);
}
__device__ __forceinline__ void humming_maca_m16n8k16_bf16(
    const unsigned* a, const unsigned* b, const float* c, float* d) {
    humming_maca_m16n8<false>(a,b,c,d);
}

// Native accumulator layout persists across K steps; convert once at epilogue.
__device__ __forceinline__ void humming_maca_pair_native_accum(
    const unsigned* a, const unsigned* b, const float* c, float* d) {
    unsigned lane = threadIdx.x % 64;
    unsigned row = lane % 16, group = lane / 16;
    using V2 = __NATIVE_VECTOR__(2, unsigned);
    using V4 = __NATIVE_VECTOR__(4, float);
    V2 av, bv;
    #pragma unroll
    for (unsigned reg = 0; reg < 2; ++reg) {
        unsigned k = group * 8 + reg * 4;
        unsigned source = (row % 8) * 4 + (k % 16) / 4;
        av[reg] = humming_maca_gather4(a, row / 8 + (k / 16) * 2, source);
        unsigned bsource = (row / 8) * 32 + source;
        unsigned b0 = __shfl_sync(~0ULL, b[0], bsource, 64);
        unsigned b1 = __shfl_sync(~0ULL, b[1], bsource, 64);
        bv[reg] = k < 16 ? b0 : b1;
    }
    V4 cv = {c[0], c[1], c[2], c[3]};
    V4 result = __builtin_mxc_mma_16x16x32f8(bv, av, cv);
    #pragma unroll
    for (unsigned reg = 0; reg < 4; ++reg) d[reg] = result[reg];
}
__device__ __forceinline__ void humming_maca_pair_native_a_accum(
    const unsigned* a, const unsigned* b, const float* c, float* d) {
    unsigned lane = threadIdx.x % 64;
    unsigned row = lane % 16, group = lane / 16;
    using V2 = __NATIVE_VECTOR__(2, unsigned);
    using V4 = __NATIVE_VECTOR__(4, float);
    V2 av, bv;
    #pragma unroll
    for (unsigned reg = 0; reg < 2; ++reg) {
        unsigned k = group * 8 + reg * 4;
        unsigned source = (row % 8) * 4 + (k % 16) / 4;
        av[reg] = a[reg];
        unsigned bsource = (row / 8) * 32 + source;
        unsigned b0 = __shfl_sync(~0ULL, b[0], bsource, 64);
        unsigned b1 = __shfl_sync(~0ULL, b[1], bsource, 64);
        bv[reg] = k < 16 ? b0 : b1;
    }
    V4 cv = {c[0], c[1], c[2], c[3]};
    V4 result = __builtin_mxc_mma_16x16x32f8(bv, av, cv);
    #pragma unroll
    for (unsigned reg = 0; reg < 4; ++reg) d[reg] = result[reg];
}
__device__ __forceinline__ void humming_maca_native_to_cuda(float* accum) {
    unsigned lane = threadIdx.x % 64;
    float values[4] = {accum[0], accum[1], accum[2], accum[3]};
    #pragma unroll
    for (unsigned reg = 0; reg < 4; ++reg) {
        unsigned row = (lane % 32) / 4 + (reg / 2) * 8;
        unsigned col = (lane / 32) * 8 + (lane % 4) * 2 + reg % 2;
        unsigned source = row + (col / 4) * 16;
        float lo = __shfl_sync(~0ULL, values[reg % 2], source, 64);
        float hi = __shfl_sync(~0ULL, values[reg % 2 + 2], source, 64);
        accum[reg] = col % 4 < 2 ? lo : hi;
    }
}

// Reuse one native B fragment across all M atoms for this (j,k).
__device__ __forceinline__ void humming_maca_native_ab_accum(
    const unsigned* a,const unsigned* b,const float* c,float* d) {
    using V2=__NATIVE_VECTOR__(2,unsigned);
    using V4=__NATIVE_VECTOR__(4,float);
    V2 av={a[0],a[1]}, bv={b[0],b[1]};
    V4 cv={c[0],c[1],c[2],c[3]};
    V4 result=__builtin_mxc_mma_16x16x32f8(bv,av,cv);
    #pragma unroll
    for(unsigned i=0;i<4;++i) d[i]=result[i];
}
