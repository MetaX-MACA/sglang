#pragma once

// Included inside the caller namespace after its resource/storage declarations.
// K traversal is part of the numerical recipe: main assigns lanes to K8,
// draft assigns lanes to K32 groups. Keep this compile-time, never infer it
// from token count. The storage and wait policy remain owned by the caller.
template <int RowTiles, int Parts = kWideParts>
struct WideAccum {
    Accumulator fragments[RowTiles][Parts];
};

template <int RowTiles, int K, int N, int Separation, int Parts = kWideParts, bool SingleScale = false,
          bool LaneGroupedK = false, typename Storage, typename Wait>
__device__ __forceinline__ WideAccum<RowTiles, Parts> project_wide(
    Storage& storage, ActivationRows input, const Projection& weight,
    int expert, int n_begin, int rows, const Wait& wait,
    ProjectionTiming* timing = nullptr) {
    static_assert(!SingleScale || !LaneGroupedK);
    const int tid = threadIdx.x;
    const int a_row = tid / (kStageK / 8);
    const int a_k = (tid % (kStageK / 8)) * 8;
    const int b_row = tid / (kStageK / 32);
    const int group = tid % (kStageK / 32);
    const int source_group = weight_lds_group(b_row, group);
    constexpr int offsets[4] = {0, kTileN, Separation, Separation + kTileN};
    constexpr int weight_row_bytes = kStageK / 2;
    Fp4TileSource a_sources[RowTiles];
    #pragma unroll
    for (int tile = 0; tile < RowTiles; ++tile) {
        const int row = a_row + tile * kTileM;
        a_sources[tile] = {
            reinterpret_cast<uintptr_t>(input.row<K>(row) + activation_lds_k(a_row, a_k)),
            0, nullptr, 0, K, row < rows, false,
        };
    }
    const int first_b = n_begin + b_row;
    const auto packed = reinterpret_cast<uintptr_t>(weight.weight) + size_t(expert) * N * (K / 2) +
                        first_b * weight_row_bytes + source_group * 16;
    // The last N192 task covers only two 64-column fragments.
    const bool third_valid = Parts != 3 || n_begin + 2 * kTileN < N;
#if MEGAMOE_PACKED_COLUMN_SCALES
    static_assert(Separation == 2 * kTileN && N % (4 * kTileN) == 0);
#if MEGAMOE_VECTOR_PACKED_DOWN_SCALES
    const int first_part = (n_begin / kTileN) % 4;
    const auto* scale = weight.scale + size_t(expert) * weight.expert_stride +
                        (n_begin / (4 * kTileN)) * (4 * kTileN) + b_row * 4;
#else
    const auto* scale = weight.scale + size_t(expert) * weight.expert_stride + b_row * 4;
#endif
#else
    const auto* scale = weight.scale + size_t(expert) * weight.expert_stride +
                        size_t(first_b) * weight.n_stride;
#endif

    auto prefetch = [&](int stage, int base_k, uint8_t (&exponents)[Parts]) {
        #pragma unroll
        for (int tile = 0; tile < RowTiles; ++tile)
            prefetch_fp4_activation(storage.activation[stage][tile], a_sources[tile], base_k);
        const auto weight_offset = weight_stage_offset<N>(base_k);
        const auto scale_offset = (base_k / 32 + group) * weight.group_stride;
        #pragma unroll
        for (int part = 0; part < Parts; ++part) {
            const bool valid = part != 2 || third_valid;
            const int weight_column = valid ? offsets[part] : 0;
            if constexpr (SingleScale) {
                static_assert(RowTiles == 1);
                copy_b128_to_lds(&storage.packed[stage][part][b_row][group * 16],
                                 packed + weight_offset + weight_column * weight_row_bytes, valid);
            } else {
                copy_b128_to_lds(&storage.weight[stage][part].packed[b_row][group * 16],
                                 packed + weight_offset + weight_column * weight_row_bytes, valid);
            }
        }
#if MEGAMOE_PACKED_COLUMN_SCALES
#if MEGAMOE_VECTOR_PACKED_DOWN_SCALES
        const uint32_t lo = *reinterpret_cast<const uint32_t*>(scale + scale_offset);
        // N192 may straddle two N256 words. The last task has only two parts;
        // do not issue the second load past N, even for a masked output column.
        const bool crosses = first_part + (third_valid ? Parts : Parts - 1) > 4;
        const uint32_t hi = crosses ?
            *reinterpret_cast<const uint32_t*>(scale + scale_offset + 4 * kTileN) : 0;
        #pragma unroll
        for (int part = 0; part < Parts; ++part) {
            const int index = first_part + part;
            const uint32_t word = index < 4 ? lo : hi;
            exponents[part] = (part != 2 || third_valid) ? uint8_t(word >> (8 * (index % 4))) : 127;
        }
#else
        // N192 crosses N256 packing boundaries. Keep each byte's constant-part
        // address independent instead of retaining two words and variable shifts.
        #pragma unroll
        for (int part = 0; part < Parts; ++part) {
            const int column = n_begin + offsets[part];
            const int offset = (column / (4 * kTileN)) * (4 * kTileN) + (column / kTileN) % 4;
            exponents[part] = (part != 2 || third_valid) ? scale[scale_offset + offset] : 127;
        }
#endif
#else
        #pragma unroll
        for (int part = 0; part < Parts; ++part)
            exponents[part] = (part != 2 || third_valid) ? scale[scale_offset + offsets[part] * weight.n_stride] : 127;
#endif
    };
    auto finish = [&](int stage, const uint8_t (&exponents)[Parts]) {
        const auto start = ProjectionTiming::begin(timing);
        #pragma unroll
        for (int part = 0; part < Parts; ++part) {
            if constexpr (SingleScale)
                storage.exponent[part][b_row][group] = exponents[part];
            else
                store_fp4_exponent(storage.weight[stage][part], exponents[part]);
        }
        __builtin_mxc_arrive_gvmcnt(0);
        __syncthreads();
        ProjectionTiming::add<&ProjectionTiming::supply>(timing, start);
    };

    auto await = [&](int base_k) {
        const auto start = ProjectionTiming::begin(timing);
        const bool ready = wait(base_k);
        ProjectionTiming::add<&ProjectionTiming::ready>(timing, start);
        return ready;
    };
    WideAccum<RowTiles, Parts> acc{};
    auto multiply = [&](int stage) {
        const auto start = ProjectionTiming::begin(timing);
        const int lane = tid % kWaveSize;
        const int mma_row = (tid / kWaveSize) * kWaveTileN + lane % kWaveTileN;
        #pragma unroll
        for (int step = 0; step < kStageK / 32; ++step) {
            const int k_group = LaneGroupedK ? lane / kTileM : step;
            const int k8 = LaneGroupedK ? step : lane / kTileM;
            const int column = k_group * 32 + k8 * 8;
            if constexpr (RowTiles == 1) {
                const Vector128 a = load_activation_k8(storage.activation[stage][0], lane % kTileM, column);
                const Words a0 = {a[0], a[1]};
                const Words a1 = {a[2], a[3]};
                uint32_t bits[Parts];
                uint16_t exponent[Parts];
                #pragma unroll
                for (int part = 0; part < Parts; ++part) {
                    if constexpr (SingleScale) {
                        const int physical = weight_lds_group(mma_row, k_group) * 16 + (lane / kTileM) * 4;
                        const auto* src = &storage.packed[stage][part][mma_row][physical];
                        __builtin_memcpy(&bits[part], __builtin_assume_aligned(src, 4), sizeof(uint32_t));
                        exponent[part] = storage.exponent[part][mma_row][k_group];
                    } else {
                        const auto& b = storage.weight[stage][part];
                        bits[part] = load_fp4_k8(b, mma_row, column);
                        exponent[part] = b.exponent[mma_row][k_group];
                    }
                }
                #pragma unroll
                for (int part = 0; part < Parts; ++part)
                    acc.fragments[0][part] = __builtin_mxc_mma_16x16x16bf16(
                        decode_fp4_k8<false>(bits[part], exponent[part]), a0, acc.fragments[0][part]);
                #pragma unroll
                for (int part = 0; part < Parts; ++part)
                    acc.fragments[0][part] = __builtin_mxc_mma_16x16x16bf16(
                        decode_fp4_k8<true>(bits[part], exponent[part]), a1, acc.fragments[0][part]);
            } else {
                Vector128 activation[RowTiles];
                #pragma unroll
                for (int tile = 0; tile < RowTiles; ++tile)
                    activation[tile] = load_activation_k8(storage.activation[stage][tile], lane % kTileM, column);
                #pragma unroll
                for (int part = 0; part < Parts; ++part) {
                    const auto& b = storage.weight[stage][part];
                    const uint32_t bits = load_fp4_k8(b, mma_row, column);
                    const uint16_t exponent = b.exponent[mma_row][k_group];
                    const Words b0 = decode_fp4_k8<false>(bits, exponent);
                    const Words b1 = decode_fp4_k8<true>(bits, exponent);
                    #pragma unroll
                    for (int tile = 0; tile < RowTiles; ++tile) {
                        const auto a = activation[tile];
                        auto& fragment = acc.fragments[tile][part];
                        fragment = __builtin_mxc_mma_16x16x16bf16(b0, Words{a[0], a[1]}, fragment);
                        fragment = __builtin_mxc_mma_16x16x16bf16(b1, Words{a[2], a[3]}, fragment);
                    }
                }
            }
        }
        ProjectionTiming::add<&ProjectionTiming::mma>(timing, start);
    };
    uint8_t exponents[Parts];
    int current = 0;
    if (!await(0))
        return acc;
    prefetch(0, 0, exponents);
    finish(0, exponents);
    #pragma unroll 1
    for (int base_k = kStageK; base_k < K; base_k += kStageK) {
        const int next = current ^ 1;
        if (!await(base_k))
            return acc;
        prefetch(next, base_k, exponents);
        multiply(current);
        if constexpr (SingleScale) {
            // As in the M16 wide kernel, each scale row stays in its own wave.
            // Complete the current reads before reusing the single scale stage.
            static_assert(kWaveTileN * (kStageK / 32) == kWaveSize);
            __builtin_mxc_arrive_bsmcnt(0);
            __syncwarp();
        }
        finish(next, exponents);
        current = next;
    }
    multiply(current);
    __syncthreads();
    return acc;
}
