#pragma once

#include "c600u_fp4_gemm.cuh"
#include "c600u_megamoe_problem.cuh"

// Compile-time load, layout and tracing policies retain the selected
// specialization. Readiness callbacks and storage remain caller-owned.
#ifndef MEGAMOE_PACKED_K32
#define MEGAMOE_PACKED_K32 0
#endif

#ifndef MEGAMOE_A_LDS_XOR
#define MEGAMOE_A_LDS_XOR 0
#endif

#ifndef MEGAMOE_B_LDS_XOR
#define MEGAMOE_B_LDS_XOR 0
#endif

#ifndef MEGAMOE_EARLY_SCALES
#define MEGAMOE_EARLY_SCALES 0
#endif

#ifndef MEGAMOE_STAGE_MAJOR_WEIGHTS
#define MEGAMOE_STAGE_MAJOR_WEIGHTS 0
#endif

#ifndef MEGAMOE_GATEUP_PAIR
#define MEGAMOE_GATEUP_PAIR 0
#endif

#ifndef MEGAMOE_L2_N128
#define MEGAMOE_L2_N128 0
#endif

#ifndef MEGAMOE_DEDUP_REMOTE_PULL
#define MEGAMOE_DEDUP_REMOTE_PULL 0
#endif

#ifndef MEGAMOE_TRACE_PHASES
#define MEGAMOE_TRACE_PHASES 0
#endif

#ifndef MEGAMOE_PROJECTION_TRACE
#define MEGAMOE_PROJECTION_TRACE MEGAMOE_TRACE_PHASES
#endif

namespace megamoe {

template <int N>
__device__ __forceinline__ size_t weight_stage_offset(int base_k) {
    if constexpr (MEGAMOE_STAGE_MAJOR_WEIGHTS)
        return size_t(base_k / kStageK) * N * (kStageK / 2);
    return base_k / 2;
}

__device__ __forceinline__ int weight_lds_group(int row, int group) {
#if MEGAMOE_B_LDS_XOR
    // The low row bit already changes the bank set for a 64-byte
    // packed row. XOR the next two row bits into the 16-byte chunk.
    return group ^ ((row >> 1) & 3);
#else
    return group;
#endif
}

__device__ __forceinline__ int activation_lds_k(int row, int k) {
#if MEGAMOE_A_LDS_XOR
    return k ^ ((row & 7) * 8);
#else
    return k;
#endif
}

#if MEGAMOE_GATEUP_PAIR || MEGAMOE_L2_N128
struct PairAccum {
    Accumulator first;
    Accumulator second;
};

struct StageScales {
    uint8_t first;
    uint8_t second;
};

#if MEGAMOE_PACKED_COLUMN_SCALES
template<int Separation>
__device__ __forceinline__ StageScales packed_pair_scales(
    const Projection& weight, int expert, int begin, int lane_row, size_t group_offset) {
    constexpr bool gate = Separation == kIntermediate;
    static_assert(gate || Separation == kTileN);
    constexpr int columns = (gate ? 2 : 4) * kTileN;
    const int panel = (begin % columns) / kTileN;
    const auto* ptr = weight.scale + size_t(expert) * weight.expert_stride + group_offset
        + (begin / columns) * (4 * kTileN) + 4 * lane_row;
    const uint32_t word = *reinterpret_cast<const uint32_t*>(ptr);
    return {uint8_t(word >> (8 * panel)), uint8_t(word >> (8 * (panel + (gate ? 2 : 1))))};
}
#endif
#if MEGAMOE_PACKED_K32
template <bool VectorActivation = false>
__device__ __forceinline__ Vector128 load_activation_k8(
    const Fp4ActivationStage& activation, int row, int column) {
    Vector128 fragment;
    const auto* src = &activation[row][activation_lds_k(row, column)];
    if constexpr (VectorActivation) {
        // Each caller supplies a 16-byte aligned stage and a swizzled K8 offset.
        static_assert(kStageK % 8 == 0 && alignof(Fp4TileStorage) >= 16);
        __builtin_memcpy(&fragment, __builtin_assume_aligned(src, 16), sizeof(fragment));
    } else {
        __builtin_memcpy(&fragment, src, sizeof(fragment));
    }
    return fragment;
}

__device__ __forceinline__ uint32_t load_fp4_k8(
    const Fp4WeightStage& weight, int row, int column) {
    const int physical_column = weight_lds_group(row, column / 32) * 32 + column % 32;
    uint32_t bits;
    __builtin_memcpy(&bits, &weight.packed[row][physical_column / 2], sizeof(bits));
    return bits;
}
#endif

// All four lane-owned K32 groups occupy one aligned B128 chunk.
__device__ __forceinline__ Vector128 load_fp4_lane_weights(
    const Fp4WeightStage& weight, int row, int lane_k8) {
    const int chunk = weight_lds_group(row, lane_k8);
    const auto* bytes = &weight.packed[row][chunk * 16];
    Vector128 packed;
    __builtin_memcpy(&packed, __builtin_assume_aligned(bytes, 16), 16);
    return packed;
}

template <bool VectorWeight = false, bool VectorActivation = false>
__device__ __forceinline__ PairAccum mma_pair_stage(
    const Fp4TileStorage& stage, const Fp4WeightStage& second, PairAccum accum) {
    const int lane = threadIdx.x % kWaveSize;
    const int a_row = lane % kTileM;
    const int b_row = (threadIdx.x / kWaveSize) * kWaveTileN + lane % kWaveTileN;
#if MEGAMOE_PACKED_K32
    const int lane_k = (lane / kTileM) * 8;
    Vector128 packed_first, packed_second;
    if constexpr (VectorWeight) {
        static_assert(kStageK == 128);
        packed_first = load_fp4_lane_weights(stage.weight, b_row, lane / kTileM);
        packed_second = load_fp4_lane_weights(second, b_row, lane / kTileM);
    }
    // Reorder the two K16 MMA steps inside a single UE8M0 group. Each
    // lane then consumes contiguous K8, served by b128 A and b32 B LDS reads.
    #pragma unroll
    for (int group = 0; group < kStageK / 32; ++group) {
        const int column = group * 32 + lane_k;
        const Vector128 a = load_activation_k8<VectorActivation>(stage.activation, a_row, column);
        const Words a0 = {a[0], a[1]};
        const Words a1 = {a[2], a[3]};
        const uint32_t packed0 = VectorWeight ? packed_first[group] : load_fp4_k8(stage.weight, b_row, column);
        const uint32_t packed1 = VectorWeight ? packed_second[group] : load_fp4_k8(second, b_row, column);
        const uint16_t sf0 = stage.weight.exponent[b_row][group];
        const uint16_t sf1 = second.exponent[b_row][group];
        accum.first = __builtin_mxc_mma_16x16x16bf16(decode_fp4_k8<false>(packed0, sf0), a0, accum.first);
        accum.second = __builtin_mxc_mma_16x16x16bf16(decode_fp4_k8<false>(packed1, sf1), a0, accum.second);
        accum.first = __builtin_mxc_mma_16x16x16bf16(decode_fp4_k8<true>(packed0, sf0), a1, accum.first);
        accum.second = __builtin_mxc_mma_16x16x16bf16(decode_fp4_k8<true>(packed1, sf1), a1, accum.second);
    }
#else
    const int lane_k = (lane / kTileM) * 4;
    #pragma unroll
    for (int group = 0; group < kStageK / 32; ++group) {
        const uint16_t first_scale = stage.weight.exponent[b_row][group];
        const uint16_t second_scale = second.exponent[b_row][group];
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int column = group * 32 + half * 16 + lane_k;
            Words a;
            __builtin_memcpy(&a, &stage.activation[a_row][column], sizeof(a));
            const Words b0 = decode_fp4_fragment(stage.weight, b_row, column, first_scale);
            const Words b1 = decode_fp4_fragment(second, b_row, column, second_scale);
            accum.first = __builtin_mxc_mma_16x16x16bf16(b0, a, accum.first);
            accum.second = __builtin_mxc_mma_16x16x16bf16(b1, a, accum.second);
        }
    }
#endif
    return accum;
}

struct ProjectionTiming {
    uint64_t ready = 0, supply = 0, mma = 0;

    __device__ __forceinline__ static uint64_t begin(const ProjectionTiming* timing) {
#if MEGAMOE_PROJECTION_TRACE
        if (timing)
            return __builtin_mxc_get_realtime();
#endif
        return 0;
    }

    template <uint64_t ProjectionTiming::*Field>
    __device__ __forceinline__ static void add(ProjectionTiming* timing, uint64_t start) {
#if MEGAMOE_PROJECTION_TRACE
        if (timing)
            timing->*Field += __builtin_mxc_get_realtime() - start;
#endif
    }
};

struct ActivationRows {
    const uint16_t* direct;
#if MEGAMOE_DEDUP_REMOTE_PULL
    const uint16_t* const* indexed = nullptr;
#endif

    template <int K>
    __device__ __forceinline__ const uint16_t* row(int index) const {
#if MEGAMOE_DEDUP_REMOTE_PULL
        if (indexed)
            return indexed[index];
#endif
        return direct + size_t(index) * K;
    }
};

template <int K, int N, int Separation, bool VectorWeight = false, bool VectorActivation = false, typename Wait>
__device__ __forceinline__ PairAccum project_pair(
    Fp4TileStorage (&stages)[2], Fp4WeightStage (&second_stages)[2],
    ActivationRows input, const Projection& weight, int expert, int n_begin, int rows, const Wait& wait,
    ProjectionTiming* timing = nullptr) {
    static_assert(K % kStageK == 0 && N % kTileN == 0);
    const int tid = threadIdx.x;
    const int a_row = tid / (kStageK / 8);
    const int local_b_row = tid / (kStageK / 32);
    const int b_row = n_begin + local_b_row;
    const int a_k = (tid % (kStageK / 8)) * 8;
    const int b_group = tid % (kStageK / 32);
    const int source_group = weight_lds_group(local_b_row, b_group);
    constexpr int weight_row_bytes = MEGAMOE_STAGE_MAJOR_WEIGHTS ? kStageK / 2 : K / 2;
    // Keep BSM destinations linear in lane ID; permute the global
    // source chunk and apply the same involution on LDS consumption.
    const Fp4TileSource first = {
        reinterpret_cast<uintptr_t>(input.row<K>(a_row) + activation_lds_k(a_row, a_k)),
        reinterpret_cast<uintptr_t>(weight.weight + size_t(expert) * N * (K / 2)
                                    + b_row * weight_row_bytes + source_group * 16),
        weight.scale + expert * weight.expert_stride + b_row * weight.n_stride,
        weight.group_stride, K, a_row < rows, true,
    };
    auto second = first;
    second.weight += size_t(Separation) * weight_row_bytes;
    second.scale += size_t(Separation) * weight.n_stride;

    auto prefetch_weights = [&](int stage, int base_k) {
        // With fixed K and a full N tile the load predicate is constant.
        const int b = tid / (kStageK / 32);
        const int offset = b_group * 16;
        const auto weight_offset = weight_stage_offset<N>(base_k);
        copy_b128_to_lds(&stages[stage].weight.packed[b][offset], first.weight + weight_offset, true);
        copy_b128_to_lds(&second_stages[stage].packed[b][offset], second.weight + weight_offset, true);
    };
    auto read_scales = [&](int base_k) {
        const size_t group = (base_k / 32 + b_group) * first.scale_k_stride;
#if MEGAMOE_PACKED_COLUMN_SCALES
        return packed_pair_scales<Separation>(weight,expert,n_begin,local_b_row,group);
#else
        return StageScales{first.scale[group], second.scale[group]};
#endif
    };
    auto finish = [&](int stage, StageScales scales) {
        const auto start = ProjectionTiming::begin(timing);
        store_fp4_exponent(stages[stage].weight, scales.first);
        store_fp4_exponent(second_stages[stage], scales.second);
        __builtin_mxc_arrive_gvmcnt(0);
        __syncthreads();
        ProjectionTiming::add<&ProjectionTiming::supply>(timing, start);
    };
    auto prefetch = [&](int stage, int base_k) {
        const auto start = ProjectionTiming::begin(timing);
        const bool result = wait(base_k);
        ProjectionTiming::add<&ProjectionTiming::ready>(timing, start);
        if (!result)
            return false;
        prefetch_fp4_activation(stages[stage].activation, first, base_k);
        prefetch_weights(stage, base_k);
        return true;
    };

    PairAccum acc = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    auto multiply = [&](int stage) {
        const auto start = ProjectionTiming::begin(timing);
        acc = mma_pair_stage<VectorWeight, VectorActivation>(stages[stage], second_stages[stage], acc);
        ProjectionTiming::add<&ProjectionTiming::mma>(timing, start);
    };
    int current = 0;
    if (!prefetch(0, 0))
        return acc;
    finish(0, read_scales(0));
    #pragma unroll 1
    for (int base_k = kStageK; base_k < K; base_k += kStageK) {
        const int next = current ^ 1;
        if (!prefetch(next, base_k))
            return acc;
#if MEGAMOE_EARLY_SCALES
        const StageScales scales = read_scales(base_k);
#endif
        multiply(current);
#if !MEGAMOE_EARLY_SCALES
        const StageScales scales = read_scales(base_k);
#endif
        finish(next, scales);
        current = next;
    }
    multiply(current);
    __syncthreads();
    return acc;
}
#endif

template <typename Wait>
__device__ __forceinline__ Accumulator project(
    Fp4TileStorage (&stages)[2], const uint16_t* input, const Projection& w,
    int expert, int rows, int n, int k, int n_tile, const Wait& wait) {
    return fp4_gemm_tile(stages, input, w.weight + size_t(expert) * n * (k / 2),
                         w.scale + expert * w.expert_stride, rows, n, k, 0, n_tile,
                         w.group_stride, w.n_stride, wait);
}

}  // namespace megamoe
