#pragma once
#include <mcr/mc_runtime.h>
#include <cstdint>

namespace megamoe {
// Device tile for the weight-load and MMA roles in upstream DeepGEMM
// 5081f851 sm100_fp8_fp4_mega_moe.cuh. The enclosing kernel owns the
// scheduler, input readiness, output publication and ring lifetime.
using Vector128 = __NATIVE_VECTOR__(4, uint32_t);
using Words = __NATIVE_VECTOR__(2, uint32_t);
using Accumulator = __NATIVE_VECTOR__(4, float);
using BfloatValues = __NATIVE_VECTOR__(4, __bf16);
union WeightFragment {
    BfloatValues values;
    Words words;
};

union PackedBf16 {
    BfloatValues bf16;
    uint64_t bits;
};

constexpr int kWaveSize = 64;
constexpr int kTileM = 16;
constexpr int kWaveTileN = 16;
constexpr int kTileN = 64;
constexpr int kStageK = 128;
constexpr int kTileThreads = kWaveSize * (kTileN / kWaveTileN);

// The direct BSM instruction broadcasts the destination of the first lane
// and addresses consecutive 16-byte vectors within a wave. Keep the A and B
// destinations linear in threadIdx.x; row padding would break this mapping.
struct alignas(16) Fp4WeightStage {
    uint8_t packed[kTileN][kStageK / 2];
    uint8_t exponent[kTileN][kStageK / 32];
};

using Fp4ActivationStage = uint16_t[kTileM][kStageK];

struct alignas(16) Fp4TileStorage {
    Fp4ActivationStage activation;
    Fp4WeightStage weight;
};

__device__ __forceinline__ void copy_b128_to_lds(
    void* destination, uintptr_t address, bool valid) {
    // Use the same zero-fill predicate and async mode as the SDK load idiom.
    __builtin_mxc_ldg_b128_bsm_predicator(
        destination, reinterpret_cast<void*>(address), 0,
        true, true, false, true, unsigned(valid), 1u, MACA_ICMP_EQ);
}

struct Fp4TileSource {
    uintptr_t activation;
    uintptr_t weight;
    const uint8_t* scale;
    size_t scale_k_stride;
    int k;
    bool valid_a;
    bool valid_b;
};

__device__ __forceinline__ void prefetch_fp4_activation(
    Fp4ActivationStage& stage, const Fp4TileSource& source, int base_k) {
    const int row = threadIdx.x / (kStageK / 8);
    const int offset = (threadIdx.x % (kStageK / 8)) * 8;
    copy_b128_to_lds(&stage[row][offset],
                     source.activation + base_k * sizeof(uint16_t),
                     source.valid_a && base_k + offset < source.k);
}

__device__ __forceinline__ uint8_t prefetch_fp4_weight(
    Fp4WeightStage& stage, const Fp4TileSource& source, int base_k) {
    const int row = threadIdx.x / (kStageK / 32);
    const int local_group = threadIdx.x % (kStageK / 32);
    const int group = base_k / 32 + local_group;
    const bool valid = source.valid_b && group < source.k / 32;
    copy_b128_to_lds(&stage.packed[row][local_group * 16], source.weight + base_k / 2, valid);
    return valid ? source.scale[group * source.scale_k_stride] : 127;
}

__device__ __forceinline__ uint8_t prefetch_fp4_stage(
    Fp4TileStorage& stage, const Fp4TileSource& source, int base_k) {
    prefetch_fp4_activation(stage.activation, source, base_k);
    return prefetch_fp4_weight(stage.weight, source, base_k);
}

__device__ __forceinline__ void store_fp4_exponent(Fp4WeightStage& stage, uint8_t exponent) {
    const int tid = threadIdx.x;
    stage.exponent[tid / (kStageK / 32)][tid % (kStageK / 32)] = exponent;
}

__device__ __forceinline__ void finish_fp4_stage(Fp4TileStorage& stage, uint8_t exponent) {
    store_fp4_exponent(stage.weight, exponent);
    __builtin_mxc_arrive_gvmcnt(0);
    __syncthreads();
}

__device__ __forceinline__ Words decode_fp4_fragment(
    const Fp4WeightStage& stage, int row, int column, uint16_t exponent) {
    uint16_t packed;
    __builtin_memcpy(&packed, &stage.packed[row][column / 2], sizeof(packed));
    WeightFragment result;
    result.values = __builtin_mxc_cvt_pk4_f4tobf16_scale_lo(packed, exponent);
    return result.words;
}

__device__ __forceinline__ Accumulator mma_fp4_stage(
    const Fp4TileStorage& stage, Accumulator accum) {
    const int lane = threadIdx.x % kWaveSize;
    const int wave = threadIdx.x / kWaveSize;
    const int a_row = lane % kTileM;
    const int b_row = wave * kWaveTileN + lane % kWaveTileN;
    const int lane_k = (lane / kTileM) * 4;
    #pragma unroll
    for (int group = 0; group < kStageK / 32; ++group) {
        const uint16_t exponent = stage.weight.exponent[b_row][group];
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int column = group * 32 + half * 16 + lane_k;
            Words a;
            __builtin_memcpy(&a, &stage.activation[a_row][column], sizeof(a));
            const Words b = decode_fp4_fragment(stage.weight, b_row, column, exponent);
            accum = __builtin_mxc_mma_16x16x16bf16(b, a, accum);
        }
    }
    return accum;
}

// All 256 threads must enter together. A is row-major BF16 and B is
// [N,K/2] packed E2M1. Scales have logical shape [K/32,N] and byte strides.
// A and B bases and strides are aligned to 16 bytes; K is a multiple of 32.
struct ReadyStage {
    __device__ __forceinline__ bool operator()(int) const { return true; }
};

template <typename Wait = ReadyStage>
__device__ __forceinline__ Accumulator fp4_gemm_tile(
    Fp4TileStorage (&stages)[2],
    const uint16_t* activation, const uint8_t* weight, const uint8_t* scale,
    int valid_m, int n, int k, int tile_m, int tile_n,
    size_t scale_k_stride, size_t scale_n_stride, const Wait& wait = {}) {
    const int tid = threadIdx.x;
    const int a_row = tile_m * kTileM + tid / (kStageK / 8);
    const int b_row = tile_n * kTileN + tid / (kStageK / 32);
    const int a_k = (tid % (kStageK / 8)) * 8;
    const int b_group = tid % (kStageK / 32);
    const bool valid_b = b_row < n;
    const Fp4TileSource source = {
        reinterpret_cast<uintptr_t>(activation)
            + (static_cast<size_t>(a_row) * k + a_k) * sizeof(uint16_t),
        reinterpret_cast<uintptr_t>(weight)
            + static_cast<size_t>(b_row) * (k / 2) + b_group * 16,
        scale + (valid_b ? b_row * scale_n_stride : 0),
        scale_k_stride, k, a_row < valid_m, valid_b,
    };

    Accumulator accum = {0, 0, 0, 0};
    int current = 0;
    if (!wait(0))
        return accum;
    finish_fp4_stage(stages[0], prefetch_fp4_stage(stages[0], source, 0));

    // Prefetch into the other stage. At the next barrier, all waves have
    // both finished reading the current stage and published the next one.
    #pragma unroll 1
    for (int base_k = kStageK; base_k < k; base_k += kStageK) {
        if (!wait(base_k))
            return accum;
        auto& next = stages[current ^ 1];
        const uint8_t exponent = prefetch_fp4_stage(next, source, base_k);
        accum = mma_fp4_stage(stages[current], accum);
        finish_fp4_stage(next, exponent);
        current ^= 1;
    }
    accum = mma_fp4_stage(stages[current], accum);
    __syncthreads();
    return accum;
}

__device__ __forceinline__ void store_bf16_tile(
    __bf16* output, Accumulator accum, int valid_m, int n, int tile_m, int tile_n) {
    const int lane = threadIdx.x % kWaveSize;
    const int wave = threadIdx.x / kWaveSize;
    const int row = tile_m * kTileM + lane % kTileM;
    #pragma unroll
    for (int item = 0; item < 4; ++item) {
        const int column = tile_n * kTileN + wave * kWaveTileN + (lane / kTileM) * 4 + item;
        if (row < valid_m && column < n)
            output[static_cast<size_t>(row) * n + column] = static_cast<__bf16>(accum[item]);
    }
}
template <bool High>
__device__ __forceinline__ Words decode_fp4_k8(uint32_t bits, uint16_t exponent) {
    WeightFragment value;
    // The instruction reads a 16-bit packed operand. The hi mnemonic
    // does not select the upper half of a 32-bit weight register.
    const uint16_t packed = High ? static_cast<uint16_t>(bits >> 16) : static_cast<uint16_t>(bits);
    value.values = __builtin_mxc_cvt_pk4_f4tobf16_scale_lo(packed, exponent);
    return value.words;
}
} // namespace megamoe
