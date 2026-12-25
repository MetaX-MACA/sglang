#pragma once

#include "c600u_fp4_gemm.cuh"

namespace megamoe {

// E4M3 values in row-major storage. The activation scale can be row-major or
// column-major. The resident shared weight has one F32 scale per 32x32 block.
struct Fp8Activation {
    const uint8_t* values;
    const float* scales;
    size_t value_row_stride;
    size_t scale_row_stride;
    size_t scale_group_stride;
};

struct Fp8Projection {
    const uint8_t* weight;
    const float* scale;
};

constexpr int kFp8Group = 32;
constexpr int kFp8StageK = 2 * kFp8Group;
constexpr int kFp8ScaleGroups = kFp8StageK / kFp8Group;
constexpr int kFp8RowVectors = kFp8StageK / sizeof(Vector128);
static_assert(kTileN * kFp8RowVectors == kTileThreads);
static_assert(kTileM * kFp8RowVectors == kWaveSize);

// The deployed mctlassEx W13 for this geometry consumes the final K256
// block before the other blocks. Match its FP32 reduction and BF16 rounding.
__host__ __device__ constexpr int fp8_w13_first_k(int hidden, int gate_up_width) {
    constexpr int reference_block_k = 256;
    return hidden == 5120 && gate_up_width == 4608 ? hidden - reference_block_k : 0;
}

struct alignas(16) Fp8TileStage {
    uint8_t activation[kTileM][kFp8StageK];
    uint8_t weight[kTileN][kFp8StageK];
    float activation_scale[kTileM][kFp8ScaleGroups];
    float weight_scale[kTileN / kFp8Group][kFp8ScaleGroups];
};

__device__ __forceinline__ void prefetch_fp8_stage(
    Fp8TileStage& stage, Fp8Activation a, Fp8Projection b,
    int m, int n, int k, int first_row, int first_col, int first_k) {
    const int tid = threadIdx.x;
    const int row = tid / kFp8RowVectors;
    const int lane_k = (tid % kFp8RowVectors) * sizeof(Vector128);
    const int k_col = first_k + lane_k;
    const int weight_row = first_col + row;
    copy_b128_to_lds(&stage.weight[row][lane_k],
                     reinterpret_cast<uintptr_t>(b.weight) + size_t(weight_row) * k + k_col,
                     weight_row < n && k_col < k);
    if (tid < kWaveSize) {
        const int input_row = first_row + row;
        copy_b128_to_lds(&stage.activation[row][lane_k],
                         reinterpret_cast<uintptr_t>(a.values) + input_row * a.value_row_stride + k_col,
                         input_row < m && k_col < k);
    }
    const int stage_group = tid % kFp8ScaleGroups;
    const int scale_row = tid / kFp8ScaleGroups;
    const int k_group = first_k / kFp8Group + stage_group;
    if (scale_row < kTileM) {
        const int input_row = first_row + scale_row;
        stage.activation_scale[scale_row][stage_group] = input_row < m && k_group < k / kFp8Group
            ? a.scales[size_t(input_row) * a.scale_row_stride + k_group * a.scale_group_stride] : 0.f;
    }
    if (scale_row < kTileN / kFp8Group) {
        const int n_group = first_col / kFp8Group + scale_row;
        stage.weight_scale[scale_row][stage_group] = n_group < n / kFp8Group && k_group < k / kFp8Group
            ? b.scale[size_t(n_group) * (k / kFp8Group) + k_group] : 0.f;
    }
}

__device__ __forceinline__ Accumulator mma_fp8_stage(
    const Fp8TileStage& stage, Accumulator acc) {
    const int lane = threadIdx.x % kWaveSize;
    const int wave = threadIdx.x / kWaveSize;
    const int row = lane % kTileM;
    const int weight_row = wave * kWaveTileN + row;
    const int weight_group = wave * kWaveTileN / kFp8Group;
    const int lane_k = (lane / kTileM) * sizeof(Words);
    #pragma unroll
    for (int group = 0; group < kFp8ScaleGroups; ++group) {
        const int col = group * kFp8Group + lane_k;
        Words a, b;
        __builtin_memcpy(&a, &stage.activation[row][col], sizeof(a));
        __builtin_memcpy(&b, &stage.weight[weight_row][col], sizeof(b));
        const Accumulator dot = __builtin_mxc_mma_16x16x32f8(b, a, Accumulator{});
        const float scale = stage.activation_scale[row][group] * stage.weight_scale[weight_group][group];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            acc[i] = fmaf(dot[i], scale, acc[i]);
    }
    return acc;
}

// All CTA waves enter together. The K loop applies the scale of each K32 to
// its own unscaled dot, then carries FP32 accumulation into the next group.
__device__ __forceinline__ Accumulator fp8_gemm_tile(
    Fp8TileStage (&stages)[2], Fp8Activation a, Fp8Projection b,
    int m, int n, int k, int tile_m, int tile_n, int first_k = 0) {
    const int row = tile_m * kTileM;
    const int col = tile_n * kTileN;
    prefetch_fp8_stage(stages[0], a, b, m, n, k, row, col, first_k);
    __builtin_mxc_arrive_gvmcnt(0);
    __syncthreads();
    Accumulator acc{};
    int active = 0;
    #pragma unroll 1
    for (int base = kFp8StageK; base < k; base += kFp8StageK) {
        const int next_k = first_k + base;
        prefetch_fp8_stage(stages[active ^ 1], a, b, m, n, k, row, col,
                           next_k < k ? next_k : next_k - k);
        acc = mma_fp8_stage(stages[active], acc);
        __builtin_mxc_arrive_gvmcnt(0);
        __syncthreads();
        active ^= 1;
    }
    acc = mma_fp8_stage(stages[active], acc);
    __syncthreads();
    return acc;
}

struct alignas(16) Fp8GateUpStage {
    Fp8TileStage gate;
    uint8_t up_weight[kTileN][kFp8StageK];
    float up_scale[kTileN / kFp8Group][kFp8ScaleGroups];
};

struct Fp8GateUpAccumulator {
    Accumulator gate, up;
};

__device__ __forceinline__ void prefetch_fp8_pair(
    Fp8GateUpStage& stage, Fp8Activation a, Fp8Projection gate, Fp8Projection up,
    int m, int n, int k, int first_col, int first_k) {
    prefetch_fp8_stage(stage.gate, a, gate, m, n, k, 0, first_col, first_k);
    const int tid = threadIdx.x;
    const int row = tid / kFp8RowVectors;
    const int lane_k = (tid % kFp8RowVectors) * sizeof(Vector128);
    const int k_col = first_k + lane_k;
    const int weight_row = first_col + row;
    copy_b128_to_lds(&stage.up_weight[row][lane_k],
                     reinterpret_cast<uintptr_t>(up.weight) + size_t(weight_row) * k + k_col,
                     weight_row < n && k_col < k);
    const int stage_group = tid % kFp8ScaleGroups;
    const int scale_row = tid / kFp8ScaleGroups;
    const int k_group = first_k / kFp8Group + stage_group;
    if (scale_row < kTileN / kFp8Group) {
        const int n_group = first_col / kFp8Group + scale_row;
        stage.up_scale[scale_row][stage_group] = n_group < n / kFp8Group && k_group < k / kFp8Group
            ? up.scale[size_t(n_group) * (k / kFp8Group) + k_group] : 0.f;
    }
}

__device__ __forceinline__ Fp8GateUpAccumulator mma_fp8_pair(
    const Fp8GateUpStage& stage, Fp8GateUpAccumulator acc) {
    const int lane = threadIdx.x % kWaveSize;
    const int wave = threadIdx.x / kWaveSize;
    const int row = lane % kTileM;
    const int weight_row = wave * kWaveTileN + row;
    const int weight_group = wave * kWaveTileN / kFp8Group;
    const int lane_k = (lane / kTileM) * sizeof(Words);
    #pragma unroll 1
    for (int group = 0; group < kFp8ScaleGroups; ++group) {
        const int col = group * kFp8Group + lane_k;
        Words a, g, u;
        __builtin_memcpy(&a, &stage.gate.activation[row][col], sizeof(a));
        __builtin_memcpy(&g, &stage.gate.weight[weight_row][col], sizeof(g));
        __builtin_memcpy(&u, &stage.up_weight[weight_row][col], sizeof(u));
        const float scale_a = stage.gate.activation_scale[row][group];
        const float scale_g = scale_a * stage.gate.weight_scale[weight_group][group];
        const float scale_u = scale_a * stage.up_scale[weight_group][group];
        const Accumulator gate_dot = __builtin_mxc_mma_16x16x32f8(g, a, Accumulator{});
        const Accumulator up_dot = __builtin_mxc_mma_16x16x32f8(u, a, Accumulator{});
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc.gate[i] = fmaf(gate_dot[i], scale_g, acc.gate[i]);
            acc.up[i] = fmaf(up_dot[i], scale_u, acc.up[i]);
        }
    }
    return acc;
}

__device__ __forceinline__ Fp8GateUpAccumulator fp8_gate_up_tile(
    Fp8GateUpStage (&stages)[2], Fp8Activation a, Fp8Projection gate, Fp8Projection up,
    int m, int n, int k, int tile, int first_k) {
    const int col = tile * kTileN;
    prefetch_fp8_pair(stages[0], a, gate, up, m, n, k, col, first_k);
    __builtin_mxc_arrive_gvmcnt(0);
    __syncthreads();
    Fp8GateUpAccumulator acc{};
    int active = 0;
    #pragma unroll 1
    for (int base = kFp8StageK; base < k; base += kFp8StageK) {
        const int next_k = first_k + base;
        prefetch_fp8_pair(stages[active ^ 1], a, gate, up, m, n, k, col,
                          next_k < k ? next_k : next_k - k);
        acc = mma_fp8_pair(stages[active], acc);
        __builtin_mxc_arrive_gvmcnt(0);
        __syncthreads();
        active ^= 1;
    }
    acc = mma_fp8_pair(stages[active], acc);
    __syncthreads();
    return acc;
}

}  // namespace megamoe
