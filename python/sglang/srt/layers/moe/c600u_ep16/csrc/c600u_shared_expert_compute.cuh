#pragma once

#include "c600u_fp8_gemm.cuh"
#include "c600u_shared_expert_tasks.cuh"
#include <common/maca_fp8.h>

namespace megamoe {

struct SharedFp8Storage {
    union {
        Fp8TileStage stages[2];
        Fp8GateUpStage pair_stages[2];
    };
    __bf16 swiglu[kTileM][kTileN];
};

struct SharedFp8Io {
    Fp8Activation activation;
    Fp8Projection gate_up, down;
    uint8_t* hidden;
    float* hidden_scales;
    __bf16* output;
    int h, width, block_m;
    float clamp;
};

__device__ __forceinline__ __bf16 shared_swiglu(__bf16 gate, __bf16 up, float clamp) {
    const float limit = float(static_cast<__bf16>(clamp));
    const float g = fminf(float(gate), limit);
    const float u = fminf(fmaxf(float(up), -limit), limit);
    return static_cast<__bf16>(__fdividef(g, 1.f + __expf(-g)) * u);
}

// Four adjacent values per thread. Eight threads own the row/group and use
// the same reduction and scale for their 32 E4M3 values.
__device__ __forceinline__ void quantize_shared_tile(
    const __bf16 (&source)[kTileM][kTileN], uint8_t* output, float* scales,
    int rows, size_t value_stride, size_t scale_stride, size_t scale_group_stride = 1) {
    constexpr int kValues = 4;
    constexpr int kLanesPerRow = kTileN / kValues;
    constexpr int kLanesPerGroup = kFp8Group / kValues;
    const int row = threadIdx.x / kLanesPerRow;
    const int col = threadIdx.x % kLanesPerRow * kValues;
    if (row >= rows)
        return;
    float values[kValues];
    float amax = 1e-10f;
    #pragma unroll
    for (int i = 0; i < kValues; ++i) {
        values[i] = float(source[row][col + i]);
        amax = fmaxf(amax, fabsf(values[i]));
    }
    const auto active = __activemask();
    #pragma unroll
    for (int bit = 1; bit < kLanesPerGroup; bit *= 2)
        amax = fmaxf(amax, __shfl_xor_sync(active, amax, bit, kLanesPerGroup));
    // Match SGLang's k32 quantizer, compiled with --use_fast_math.
    const float multiplier = __fdividef(448.f, amax);
    const auto lo = __maca_cvt_float2_to_fp8x2(
        make_float2(fminf(values[0] * multiplier, 448.f), fminf(values[1] * multiplier, 448.f)),
        __MACA_SATFINITE, __MACA_E4M3);
    const auto hi = __maca_cvt_float2_to_fp8x2(
        make_float2(fminf(values[2] * multiplier, 448.f), fminf(values[3] * multiplier, 448.f)),
        __MACA_SATFINITE, __MACA_E4M3);
    const uint32_t encoded = uint32_t(lo) | (uint32_t(hi) << 16);
    __builtin_memcpy(output + row * value_stride + col, &encoded, sizeof(encoded));
    if (col % kFp8Group == 0)
        scales[row * scale_stride + col / kFp8Group * scale_group_stride] = amax * (1.f / 448.f);
}

// While W13 owns a row, its final BF16 output storage holds H FP8 bytes
// followed by H/32 FP32 scales. W2 replaces the same row only after every
// W13 tile consumed it and published the intermediate.
__host__ __device__ inline Fp8Activation shared_input_in_output(__bf16* output, int h) {
    auto* bytes = reinterpret_cast<uint8_t*>(output);
    const size_t stride = sizeof(__bf16) * size_t(h);
    return {bytes, bytes ? reinterpret_cast<float*>(bytes + h) : nullptr,
            stride, stride / sizeof(float), 1};
}

__device__ inline void quantize_shared_input(
    __bf16 (&tile_values)[kTileM][kTileN], const __bf16* input, __bf16* output,
    int tokens, int h, int stripe, int stripes) {
    const Fp8Activation layout = shared_input_in_output(output, h);
    const int ntiles = h / kTileN;
    const int tiles = (tokens / kTileM + (tokens % kTileM != 0)) * ntiles;
    for (int index = stripe; index < tiles; index += stripes) {
        const int first = index / ntiles * kTileM;
        const int column = index % ntiles * kTileN;
        const int rows = tokens - first < kTileM ? tokens - first : kTileM;
        const int row = threadIdx.x / (kTileN / 4);
        const int lane_col = threadIdx.x % (kTileN / 4) * 4;
        if (row < rows)
            __builtin_memcpy(&tile_values[row][lane_col],
                input + size_t(first + row) * h + column + lane_col, 4 * sizeof(__bf16));
        __syncthreads();
        auto* bytes = reinterpret_cast<uint8_t*>(output) + first * layout.value_row_stride;
        quantize_shared_tile(tile_values, bytes + column,
            reinterpret_cast<float*>(bytes + h) + column / kFp8Group,
            rows, layout.value_row_stride, layout.scale_row_stride);
        __syncthreads();
    }
}

struct SharedFp8Compute {
    const SharedFp8Io& io;
    SharedFp8Storage& storage;

    __device__ bool operator()(const SharedTask& task) const {
        const size_t slot_row = size_t(task.slot) * io.block_m;
        const int groups = io.width / kFp8Group;
        auto* hidden = io.hidden + slot_row * io.width;
        auto* scales = io.hidden_scales + slot_row * groups;
        if (task.projection == SharedProjection::W2) {
            const Fp8Activation hidden_act{hidden, scales, size_t(io.width), size_t(groups), 1};
            const auto values = fp8_gemm_tile(storage.stages, hidden_act, io.down,
                task.valid_rows, io.h, io.width, 0, task.tile);
            store_bf16_tile(io.output + size_t(task.first_row) * io.h,
                            values, task.valid_rows, io.h, 0, task.tile);
            return true;
        }
        auto a = io.activation;
        a.values += task.first_row * a.value_row_stride;
        a.scales += size_t(task.first_row) * a.scale_row_stride;
        const Fp8Projection up{io.gate_up.weight + size_t(io.width) * io.h,
                              io.gate_up.scale + size_t(groups) * (io.h / kFp8Group)};
        const int first_k = fp8_w13_first_k(io.h, 2 * io.width);
        const auto result = fp8_gate_up_tile(storage.pair_stages, a, io.gate_up, up,
            task.valid_rows, io.width, io.h, task.tile, first_k);
        const int lane = threadIdx.x % kWaveSize;
        const int row = lane % kTileM;
        const int col = threadIdx.x / kWaveSize * kWaveTileN + lane / kTileM * 4;
        if (row < task.valid_rows) {
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                storage.swiglu[row][col + i] = shared_swiglu(
                    static_cast<__bf16>(result.gate[i]), static_cast<__bf16>(result.up[i]), io.clamp);
        }
        __syncthreads();
        quantize_shared_tile(storage.swiglu, hidden + task.tile * kTileN,
                            scales + task.tile * (kTileN / kFp8Group), task.valid_rows, io.width, groups);
        return true;
    }
};

}  // namespace megamoe
