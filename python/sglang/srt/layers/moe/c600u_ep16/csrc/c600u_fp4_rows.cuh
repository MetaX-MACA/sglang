#pragma once

// Included in the caller namespace after ComputeStorage and resource constants.
// RowTiles and the load/lifetime policies preserve per-specialization codegen.
// Caller-selected kRowLaneGroupedK and kVectorRowFirstTailK are numerical-order choices, not
// token-count heuristics. Wait, readiness publication and storage stay external.
template <int RowTiles, int Ntiles>
struct RowTileAccum {
    Accumulator values[RowTiles][Ntiles];
};

#if MEGAMOE_EP16_M48_PROFILE
#define MEGAMOE_FP4_ROW_STORAGE_PARAMETER , typename Storage
#define MEGAMOE_FP4_ROW_STORAGE Storage
#define MEGAMOE_FP4_ROW_STAGE_VIEW const auto slot = storage.row_stage(stage);
#define MEGAMOE_FP4_ROW_PRIMARY slot.primary
#define MEGAMOE_FP4_ROW_SECONDARY slot.secondary
#define MEGAMOE_FP4_ROW_UPPER slot.upper
#else
#define MEGAMOE_FP4_ROW_STORAGE_PARAMETER
#define MEGAMOE_FP4_ROW_STORAGE ComputeStorage
#define MEGAMOE_FP4_ROW_STAGE_VIEW
#define MEGAMOE_FP4_ROW_PRIMARY storage.primary[stage]
#define MEGAMOE_FP4_ROW_SECONDARY storage.secondary[stage]
#define MEGAMOE_FP4_ROW_UPPER storage.upper[stage]
#endif

template <bool VectorWeight, bool VectorActivation, int RowTiles, int Ntiles MEGAMOE_FP4_ROW_STORAGE_PARAMETER>
__device__ __forceinline__ void mma_row_tiles(
    const MEGAMOE_FP4_ROW_STORAGE& storage, int stage, RowTileAccum<RowTiles, Ntiles>& acc) {
    MEGAMOE_FP4_ROW_STAGE_VIEW
    const int lane = threadIdx.x % kWaveSize;
    const int a_row = lane % kTileM;
    const int b_row = (threadIdx.x / kWaveSize) * kWaveTileN + lane % kWaveTileN;
#if MEGAMOE_PACKED_K32
    const int lane_k = (lane / kTileM) * 8;
#if MEGAMOE_BLOCK_M48 && MEGAMOE_M48_LIFETIME
    if constexpr (RowTiles == 3 && !VectorWeight && !kRowLaneGroupedK) {
#if MEGAMOE_M48_LIFETIME == 2
        #pragma unroll 1
#else
        #pragma unroll
#endif
        for (int group = 0; group < kStageK / 32; ++group) {
            const int column = group * 32 + lane_k;
            #pragma unroll
            for (int n = 0; n < Ntiles; ++n) {
                const auto& w = n == 0 ? MEGAMOE_FP4_ROW_PRIMARY.weight : MEGAMOE_FP4_ROW_SECONDARY;
                const uint32_t bits = load_fp4_k8(w, b_row, column);
                const uint16_t exponent = w.exponent[b_row][group];
                const Words low = decode_fp4_k8<false>(bits, exponent);
                const Words high = decode_fp4_k8<true>(bits, exponent);
                #pragma unroll
                for (int tile = 0; tile < RowTiles; ++tile) {
                    const auto& activation = tile == 0 ? MEGAMOE_FP4_ROW_PRIMARY.activation
                                                      : MEGAMOE_FP4_ROW_UPPER[tile - 1];
                    const Vector128 a = load_activation_k8<VectorActivation>(activation, a_row, column);
                    auto& out = acc.values[tile][n];
                    out = __builtin_mxc_mma_16x16x16bf16(low, Words{a[0], a[1]}, out);
                    out = __builtin_mxc_mma_16x16x16bf16(high, Words{a[2], a[3]}, out);
                }
            }
        }
        return;
    }
#endif
    Vector128 packed_weight[Ntiles];
    if constexpr (VectorWeight && !kRowLaneGroupedK) {
        static_assert(kStageK == 128);
        #pragma unroll
        for (int n = 0; n < Ntiles; ++n) {
            const auto& w = n == 0 ? MEGAMOE_FP4_ROW_PRIMARY.weight : MEGAMOE_FP4_ROW_SECONDARY;
            packed_weight[n] = load_fp4_lane_weights(w, b_row, lane / kTileM);
        }
    }
    #pragma unroll
    for (int step = 0; step < kStageK / 32; ++step) {
        const int group = kRowLaneGroupedK ? lane / kTileM : step;
        const int column = kRowLaneGroupedK ? group * 32 + step * 8 : group * 32 + lane_k;
        Vector128 activation[RowTiles];
        activation[0] = load_activation_k8<VectorActivation>(MEGAMOE_FP4_ROW_PRIMARY.activation, a_row, column);
        #pragma unroll
        for (int tile = 1; tile < RowTiles; ++tile)
            activation[tile] = load_activation_k8<VectorActivation>(MEGAMOE_FP4_ROW_UPPER[tile - 1], a_row, column);
        #pragma unroll
        for (int n = 0; n < Ntiles; ++n) {
            const auto& w = n == 0 ? MEGAMOE_FP4_ROW_PRIMARY.weight : MEGAMOE_FP4_ROW_SECONDARY;
            uint32_t packed;
            if constexpr (VectorWeight && kRowLaneGroupedK) {
                const int offset = weight_lds_group(b_row, step) * 16 + group * 4;
                const auto* src = &w.packed[b_row][offset];
                __builtin_memcpy(&packed, __builtin_assume_aligned(src, 4), sizeof(packed));
            } else {
                packed = VectorWeight ? packed_weight[n][group] : load_fp4_k8(w, b_row, column);
            }
            const uint16_t scale = w.exponent[b_row][group];
            const Words b0 = decode_fp4_k8<false>(packed, scale);
            const Words b1 = decode_fp4_k8<true>(packed, scale);
            #pragma unroll
            for (int tile = 0; tile < RowTiles; ++tile) {
                const Words a = {activation[tile][0], activation[tile][1]};
                acc.values[tile][n] = __builtin_mxc_mma_16x16x16bf16(b0, a, acc.values[tile][n]);
            }
            #pragma unroll
            for (int tile = 0; tile < RowTiles; ++tile) {
                const Words a = {activation[tile][2], activation[tile][3]};
                acc.values[tile][n] = __builtin_mxc_mma_16x16x16bf16(b1, a, acc.values[tile][n]);
            }
        }
    }
#else
    static_assert(RowTiles == 2);
    const int lane_k = (lane / kTileM) * 4;
    #pragma unroll
    for (int group = 0; group < kStageK / 32; ++group) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int column = group * 32 + half * 16 + lane_k;
            Words lo, hi;
            __builtin_memcpy(&lo, &MEGAMOE_FP4_ROW_PRIMARY.activation[a_row][column], sizeof(lo));
            __builtin_memcpy(&hi, &MEGAMOE_FP4_ROW_UPPER[0][a_row][column], sizeof(hi));
            #pragma unroll
            for (int n = 0; n < Ntiles; ++n) {
                const auto& w = n == 0 ? MEGAMOE_FP4_ROW_PRIMARY.weight : MEGAMOE_FP4_ROW_SECONDARY;
                const Words b = decode_fp4_fragment(w, b_row, column, w.exponent[b_row][group]);
                acc.values[0][n] = __builtin_mxc_mma_16x16x16bf16(b, lo, acc.values[0][n]);
                acc.values[1][n] = __builtin_mxc_mma_16x16x16bf16(b, hi, acc.values[1][n]);
            }
        }
    }
#endif
}

// Multiple row tiles consume the same decoded FP4 weight fragment.
template <int RowTiles, int K, int N, int Separation, bool VectorWeight = false, bool VectorActivation = false, typename Wait MEGAMOE_FP4_ROW_STORAGE_PARAMETER>
__device__ __forceinline__ auto project_row_tiles(
    MEGAMOE_FP4_ROW_STORAGE& storage, ActivationRows input, const Projection& weight,
    int expert, int n_begin, int rows, const Wait& wait, ProjectionTiming* timing = nullptr) {
    constexpr int ntiles = Separation == 0 ? 1 : 2;
    constexpr int FirstTailK = VectorWeight ? kVectorRowFirstTailK : 0;
    static_assert(K % kStageK == 0 && N % kTileN == 0);
    static_assert(FirstTailK >= 0 && FirstTailK <= K && FirstTailK % kStageK == 0);
#if MEGAMOE_UNIFORM_LONG_TASK
    if constexpr (RowTiles == 2 && K == kHidden && Separation == kIntermediate) {
        static_assert(!MEGAMOE_DEDUP_REMOTE_PULL);
        // The task was published to the whole CTA before entering this
        // projection. These values are uniform; lane-dependent row/column
        // offsets are formed below and must never be broadcast.
        expert = __builtin_mxc_readfirstlane(expert);
        n_begin = __builtin_mxc_readfirstlane(n_begin);
        rows = __builtin_mxc_readfirstlane(rows);
        const uintptr_t address = reinterpret_cast<uintptr_t>(input.direct);
        const auto low = uint32_t(__builtin_mxc_readfirstlane(int(uint32_t(address))));
        const auto high = uint32_t(__builtin_mxc_readfirstlane(int(uint32_t(address >> 32))));
        input.direct = reinterpret_cast<const uint16_t*>(uintptr_t(low) | (uintptr_t(high) << 32));
    }
#endif
    const int tid = threadIdx.x;
    const int a_row = tid / (kStageK / 8);
    const int a_k = (tid % (kStageK / 8)) * 8;
    const int b_row = tid / (kStageK / 32);
    const int group = tid % (kStageK / 32);
    const int b = n_begin + b_row;
    const int source_group = weight_lds_group(b_row, group);
    constexpr int weight_row_bytes = MEGAMOE_STAGE_MAJOR_WEIGHTS ? kStageK / 2 : K / 2;
    const Fp4TileSource lower = {
        reinterpret_cast<uintptr_t>(input.row<K>(a_row) + activation_lds_k(a_row, a_k)),
        reinterpret_cast<uintptr_t>(weight.weight + size_t(expert) * N * (K / 2)
                                    + b * weight_row_bytes + source_group * 16),
        weight.scale + expert * weight.expert_stride + b * weight.n_stride,
        weight.group_stride, K, true, true,
    };
    uintptr_t upper_activations[RowTiles - 1];
    #pragma unroll
    for (int tile = 1; tile < RowTiles; ++tile)
        upper_activations[tile - 1] = reinterpret_cast<uintptr_t>(
            input.row<K>(a_row + tile * kTileM) + activation_lds_k(a_row, a_k));
    auto prefetch_activations = [&](int stage, int base_k) {
        MEGAMOE_FP4_ROW_STAGE_VIEW
        prefetch_fp4_activation(MEGAMOE_FP4_ROW_PRIMARY.activation, lower, base_k);
        #pragma unroll
        for (int tile = 1; tile < RowTiles; ++tile) {
            auto upper = lower;
            upper.activation = upper_activations[tile - 1];
            upper.valid_a = a_row + tile * kTileM < rows;
            prefetch_fp4_activation(MEGAMOE_FP4_ROW_UPPER[tile - 1], upper, base_k);
        }
    };
    auto prefetch_weights = [&](int stage, int base_k) {
        MEGAMOE_FP4_ROW_STAGE_VIEW
        const auto w = lower.weight + weight_stage_offset<N>(base_k);
        copy_b128_to_lds(&MEGAMOE_FP4_ROW_PRIMARY.weight.packed[b_row][group * 16], w, true);
        if constexpr (ntiles == 2)
            copy_b128_to_lds(&MEGAMOE_FP4_ROW_SECONDARY.packed[b_row][group * 16],
                             w + size_t(Separation) * weight_row_bytes, true);
    };
#if MEGAMOE_LONG_VECTOR_SCALES
    struct LongScales { uint32_t first, second; };
#else
    using LongScales = StageScales;
#endif
    auto read_scales = [&](int base_k) {
#if MEGAMOE_LONG_VECTOR_SCALES
        static_assert(Separation == kIntermediate && ntiles == 2);
        LongScales scales{};
        // One wave loads the same 64 columns x four K32 groups. Its 32-bit
        // transactions replace four waves' repeated, partially used byte lines.
        if (tid < kWaveSize) {
            const int scale_row = (tid % 16) * 4;
            const int scale_group = tid / 16;
            const auto* sf = weight.scale + size_t(expert) * weight.expert_stride +
                             (base_k / 32 + scale_group) * weight.group_stride + n_begin + scale_row;
            scales.first = *reinterpret_cast<const uint32_t*>(sf);
            scales.second = *reinterpret_cast<const uint32_t*>(sf + Separation);
        }
        return scales;
#elif MEGAMOE_PACKED_COLUMN_SCALES
        static_assert(ntiles == 2);
        return packed_pair_scales<Separation>(weight, expert, n_begin, b_row,
            (base_k / 32 + group) * weight.group_stride);
#else
        const auto* sf = lower.scale + (base_k / 32 + group) * lower.scale_k_stride;
        if constexpr (ntiles == 2)
            return StageScales{*sf, sf[size_t(Separation) * weight.n_stride]};
        return StageScales{*sf, 127};
#endif
    };
    auto finish = [&](int stage, LongScales scales) {
        MEGAMOE_FP4_ROW_STAGE_VIEW
        const auto start = ProjectionTiming::begin(timing);
#if MEGAMOE_LONG_VECTOR_SCALES
        if (tid < kWaveSize) {
            const int scale_row = (tid % 16) * 4;
            const int scale_group = tid / 16;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                MEGAMOE_FP4_ROW_PRIMARY.weight.exponent[scale_row + i][scale_group] = uint8_t(scales.first >> (8 * i));
                MEGAMOE_FP4_ROW_SECONDARY.exponent[scale_row + i][scale_group] = uint8_t(scales.second >> (8 * i));
            }
        }
#else
        store_fp4_exponent(MEGAMOE_FP4_ROW_PRIMARY.weight, scales.first);
        if constexpr (ntiles == 2)
            store_fp4_exponent(MEGAMOE_FP4_ROW_SECONDARY, scales.second);
#endif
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
        prefetch_activations(stage, base_k);
        prefetch_weights(stage, base_k);
        return true;
    };

    RowTileAccum<RowTiles, ntiles> acc{};
    auto multiply = [&](int stage) {
        const auto start = ProjectionTiming::begin(timing);
        mma_row_tiles<VectorWeight, VectorActivation>(storage, stage, acc);
        ProjectionTiming::add<&ProjectionTiming::mma>(timing, start);
    };
#if MEGAMOE_LONG_STATIC_STAGES
    static_assert(FirstTailK == 0);
    if constexpr (RowTiles == 2 && K == kHidden && Separation == kIntermediate) {
        static_assert(K % (2 * kStageK) == 0);
        // A full ping-pong pair makes every LDS slot offset a compile-time
        // constant. Each K128 still publishes only after its original wait;
        // neither the operand lifetime nor the reduction order is changed.
        auto advance = [&](int next, int current, int base_k) {
            if (!prefetch(next, base_k))
                return false;
#if MEGAMOE_EARLY_SCALES
            const LongScales scales = read_scales(base_k);
#endif
            multiply(current);
#if !MEGAMOE_EARLY_SCALES
            const LongScales scales = read_scales(base_k);
#endif
            finish(next, scales);
            return true;
        };
        if (!prefetch(0, 0))
            return acc;
        finish(0, read_scales(0));
        #pragma unroll 1
        for (int base_k = kStageK; base_k < K - kStageK; base_k += 2 * kStageK) {
            if (!advance(1, 0, base_k) || !advance(0, 1, base_k + kStageK))
                return acc;
        }
        if (!advance(1, 0, K - kStageK))
            return acc;
        multiply(1);
        __syncthreads();
        return acc;
    }
#endif
    constexpr int first_k = FirstTailK ? K - FirstTailK : 0;
    int current = 0;
    if (!prefetch(0, first_k))
        return acc;
    finish(0, read_scales(first_k));
    #pragma unroll 1
    for (int step = kStageK; step < K; step += kStageK) {
        const int next = current ^ 1;
        const int base_k = step < FirstTailK ? first_k + step : step - FirstTailK;
        if (!prefetch(next, base_k))
            return acc;
#if MEGAMOE_EARLY_SCALES
        const LongScales scales = read_scales(base_k);
#endif
        multiply(current);
#if !MEGAMOE_EARLY_SCALES
        const LongScales scales = read_scales(base_k);
#endif
        finish(next, scales);
        current = next;
    }
    multiply(current);
    __syncthreads();
    return acc;
}

#undef MEGAMOE_FP4_ROW_STORAGE_PARAMETER
#undef MEGAMOE_FP4_ROW_STORAGE
#undef MEGAMOE_FP4_ROW_STAGE_VIEW
#undef MEGAMOE_FP4_ROW_PRIMARY
#undef MEGAMOE_FP4_ROW_SECONDARY
#undef MEGAMOE_FP4_ROW_UPPER
