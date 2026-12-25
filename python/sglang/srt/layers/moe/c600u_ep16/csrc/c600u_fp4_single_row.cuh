#pragma once

#ifndef MEGAMOE_M16_W13_K8_MAJOR_ACTIVATION
#define MEGAMOE_M16_W13_K8_MAJOR_ACTIVATION 0
#endif

// Included inside the caller namespace after its single-row storage declaration.
// One shared two-slot supply pipeline, with compile-time MMA lifetime recipes.
// Keep original entry signatures, single scale-slot retirement, and K order.
#if MEGAMOE_SINGLE_ROW_WIDE
template <int K, int N, int Separation, bool VectorWeight = false, typename Wait>
__device__ __forceinline__ WideAccum project_wide(
    WideStorage& storage, ActivationRows input, const Projection& weight,
    int expert, int n_begin, int rows, const Wait& wait,
    ProjectionTiming* timing = nullptr)
#else
template <int K, int N, int Separation, typename Wait>
__device__ __forceinline__ ShortGateupAccum project_short_gateup(
    ShortGateupStorage& storage, ActivationRows input, const Projection& weight,
    int expert, int n_begin, int rows, const Wait& wait,
    ProjectionTiming* timing = nullptr)
#endif
{
    const int tid = threadIdx.x;
    const int a_row = tid / (kStageK / 8);
    const int a_k = (tid % (kStageK / 8)) * 8;
    const int b_row = tid / (kStageK / 32);
    const int group = tid % (kStageK / 32);
    const int source_group = weight_lds_group(b_row, group);
    constexpr int offsets[4] = {0, kTileN, Separation, Separation + kTileN};
    constexpr int weight_row_bytes = kStageK / 2;
#if MEGAMOE_SINGLE_ROW_WIDE && MEGAMOE_M16_W13_K8_MAJOR_ACTIVATION
    // Keep async-copy destinations linear. Invert the consumer's K8-major
    // LDS layout in the producer source address instead.
    const int input_k8 = VectorWeight ? a_row : a_k / 8;
    const int input_row = VectorWeight ? (a_k / 8) ^ (input_k8 & 7) : a_row;
    const int input_k = VectorWeight ? input_k8 * 8 : activation_lds_k(a_row, a_k);
    const Fp4TileSource a_source = {
        reinterpret_cast<uintptr_t>(input.row<K>(input_row) + input_k),
        0, nullptr, 0, K, input_row < rows, false,
    };
#else
    const Fp4TileSource a_source = {
        reinterpret_cast<uintptr_t>(input.row<K>(a_row) + activation_lds_k(a_row, a_k)),
        0, nullptr, 0, K, a_row < rows, false,
    };
#endif
    const int first_b = n_begin + b_row;
    const auto* packed = weight.weight + size_t(expert) * N * (K / 2) +
                         first_b * weight_row_bytes + source_group * 16;
#if MEGAMOE_PACKED_COLUMN_SCALES
#if MEGAMOE_SINGLE_ROW_WIDE
    constexpr int columns_per_task = Separation == kIntermediate ? 2 * kTileN : 4 * kTileN;
    static_assert(N % (4 * kTileN) == 0);
#else
    static_assert(Separation == kIntermediate);
    constexpr int columns_per_task = 2 * kTileN;
#endif
    const auto* scale = weight.scale + size_t(expert) * weight.expert_stride +
                        (n_begin / columns_per_task) * (4 * kTileN) + b_row * 4;
#else
    const auto* scale = weight.scale + size_t(expert) * weight.expert_stride +
                        size_t(first_b) * weight.n_stride;
#endif

#if MEGAMOE_EP16_W13_PEER_OVERLAP && MEGAMOE_SINGLE_ROW_WIDE
    constexpr bool packed_lds_scales = VectorWeight && K == kHidden && Separation == kIntermediate &&
        !MEGAMOE_M16_W13_K8_MAJOR_ACTIVATION;
    static_assert(!packed_lds_scales || (kTileN == 64 && kStageK == 128));
#endif
    auto prefetch = [&](int stage, int base_k, uint8_t (&exponents)[4]) {
        prefetch_fp4_activation(storage.activation[stage], a_source, base_k);
        const auto weight_offset = weight_stage_offset<N>(base_k);
        const auto scale_offset = (base_k / 32 + group) * weight.group_stride;
        #pragma unroll
        for (int part = 0; part < 4; ++part) {
            copy_b128_to_lds(&storage.packed[stage][part][b_row][group * 16],
                             reinterpret_cast<uintptr_t>(packed + weight_offset +
                                                         offsets[part] * weight_row_bytes), true);
        }
#if MEGAMOE_PACKED_COLUMN_SCALES
        const uint32_t word = *reinterpret_cast<const uint32_t*>(scale + scale_offset);
        #pragma unroll
        for (int part = 0; part < 4; ++part)
            exponents[part] = uint8_t(word >> (8 * part));
#else
        #pragma unroll
        for (int part = 0; part < 4; ++part)
            exponents[part] = scale[scale_offset + offsets[part] * weight.n_stride];
#endif
#if MEGAMOE_EP16_W13_PEER_OVERLAP && MEGAMOE_SINGLE_ROW_WIDE
        if constexpr (packed_lds_scales)
            asm volatile("" ::: "memory");
#endif
    };
    auto finish = [&](const uint8_t (&exponents)[4]) {
        const auto start = ProjectionTiming::begin(timing);
#if MEGAMOE_EP16_W13_PEER_OVERLAP && MEGAMOE_SINGLE_ROW_WIDE
        if constexpr (packed_lds_scales) {
            const uint32_t word = uint32_t(exponents[0]) | (uint32_t(exponents[1]) << 8) |
                (uint32_t(exponents[2]) << 16) | (uint32_t(exponents[3]) << 24);
            // Offset the four K32 planes so a producer's neighboring lanes
            // do not store a given row to the same LDS bank.
            storage.packed_exponent[group][b_row ^ (group * 8)] = word;
        } else
#endif
        {
            #pragma unroll
            for (int part = 0; part < 4; ++part)
                storage.exponent[part][b_row][group] = exponents[part];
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
#if MEGAMOE_SINGLE_ROW_WIDE
    WideAccum acc{};
#else
    ShortGateupAccum acc{};
#endif
    auto multiply = [&](int stage) {
        const auto start = ProjectionTiming::begin(timing);
        const int lane = tid % kWaveSize;
        const int mma_row = (tid / kWaveSize) * kWaveTileN + lane % kWaveTileN;
#if MEGAMOE_SINGLE_ROW_WIDE
#if MEGAMOE_EP16_W13_PEER_OVERLAP
        if constexpr (packed_lds_scales) {
            constexpr int groups = kStageK / 32;
            Vector128 activation[groups];
            uint32_t scale_words[groups];
            #pragma unroll
            for (int k = 0; k < groups; ++k) {
                const int column = k * 32 + (lane / kTileM) * 8;
                activation[k] = load_activation_k8<true>(storage.activation[stage], lane % kTileM, column);
                scale_words[k] = storage.packed_exponent[k][mma_row ^ (k * 8)];
            }
            const int chunk = weight_lds_group(mma_row, lane / kTileM);
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                Vector128 packed[2];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int part = pair + 2 * i;
                    const auto* weight = &storage.packed[stage][part][mma_row][chunk * 16];
                    __builtin_memcpy(&packed[i], __builtin_assume_aligned(weight, 16), 16);
                }
                #pragma unroll
                for (int k = 0; k < groups; ++k) {
                    const auto a = activation[k];
                    const Words low = {a[0], a[1]};
                    const Words high = {a[2], a[3]};
                    const uint32_t word = scale_words[k];
                    const uint8_t gate = uint8_t(word >> (pair * 8));
                    const uint8_t up = uint8_t(word >> ((pair + 2) * 8));
                    auto& gate_acc = acc.fragments[pair];
                    auto& up_acc = acc.fragments[pair + 2];
                    gate_acc = __builtin_mxc_mma_16x16x16bf16(
                        decode_fp4_k8<false>(packed[0][k], gate), low, gate_acc);
                    up_acc = __builtin_mxc_mma_16x16x16bf16(
                        decode_fp4_k8<false>(packed[1][k], up), low, up_acc);
                    gate_acc = __builtin_mxc_mma_16x16x16bf16(
                        decode_fp4_k8<true>(packed[0][k], gate), high, gate_acc);
                    up_acc = __builtin_mxc_mma_16x16x16bf16(
                        decode_fp4_k8<true>(packed[1][k], up), high, up_acc);
                }
            }
            ProjectionTiming::add<&ProjectionTiming::mma>(timing, start);
            return;
        }
#endif
        Vector128 weight_words[4];
        if constexpr (VectorWeight) {
            static_assert(kStageK == 128);
            // A packed 16-byte chunk contains this lane's K8 from all four K32 groups.
            const int chunk = weight_lds_group(mma_row, lane / kTileM);
            #pragma unroll
            for (int part = 0; part < 4; ++part) {
                const auto* bytes = &storage.packed[stage][part][mma_row][chunk * 16];
                __builtin_memcpy(&weight_words[part], __builtin_assume_aligned(bytes, 16), 16);
            }
        }
#if MEGAMOE_FP4_DECODE_LOOKAHEAD
        Words first_low{};
        if constexpr (VectorWeight) {
            first_low = decode_fp4_k8<false>(weight_words[0][0], storage.exponent[0][mma_row][0]);
        }
#endif
        #pragma unroll
        for (int k_group = 0; k_group < kStageK / 32; ++k_group) {
            const int column = k_group * 32 + (lane / kTileM) * 8;
            Vector128 a;
            if constexpr (VectorWeight && MEGAMOE_M16_W13_K8_MAJOR_ACTIVATION) {
                const int k8 = column / 8;
                const int vector = k8 * kTileM + ((lane % kTileM) ^ (k8 & 7));
                const auto* src = &storage.activation[stage]
                    [vector / (kStageK / 8)][(vector % (kStageK / 8)) * 8];
                __builtin_memcpy(&a, __builtin_assume_aligned(src, 16), 16);
            } else {
                a = load_activation_k8(storage.activation[stage], lane % kTileM, column);
            }
            const Words a0 = {a[0], a[1]};
            const Words a1 = {a[2], a[3]};
            uint32_t bits[4];
            uint16_t exponent[4];
            #pragma unroll
            for (int part = 0; part < 4; ++part) {
                if constexpr (VectorWeight) {
                    bits[part] = weight_words[part][k_group];
                } else {
                    const int physical = weight_lds_group(mma_row, k_group) * 16 + (column % 32) / 2;
                    const auto* src = &storage.packed[stage][part][mma_row][physical];
                    __builtin_memcpy(&bits[part], __builtin_assume_aligned(src, 4), sizeof(uint32_t));
                }
                exponent[part] = storage.exponent[part][mma_row][k_group];
            }
#if MEGAMOE_FP4_DECODE_LOOKAHEAD
            if constexpr (VectorWeight) {
                acc.fragments[0] = __builtin_mxc_mma_16x16x16bf16(first_low, a0, acc.fragments[0]);
                if (k_group + 1 < kStageK / 32) {
                    // One BF16 fragment lives across the current group's remaining MMAs.
                    first_low = decode_fp4_k8<false>(weight_words[0][k_group + 1],
                                                      storage.exponent[0][mma_row][k_group + 1]);
                }
                #pragma unroll
                for (int part = 1; part < 4; ++part)
                    acc.fragments[part] = __builtin_mxc_mma_16x16x16bf16(
                        decode_fp4_k8<false>(bits[part], exponent[part]), a0, acc.fragments[part]);
            } else
#endif
            {
                #pragma unroll
                for (int part = 0; part < 4; ++part)
                    acc.fragments[part] = __builtin_mxc_mma_16x16x16bf16(
                        decode_fp4_k8<false>(bits[part], exponent[part]), a0, acc.fragments[part]);
            }
            #pragma unroll
            for (int part = 0; part < 4; ++part)
                acc.fragments[part] = __builtin_mxc_mma_16x16x16bf16(
                    decode_fp4_k8<true>(bits[part], exponent[part]), a1, acc.fragments[part]);
        }
#else
#if MEGAMOE_GATEUP_VECTOR_LDS
        const int weight_chunk = weight_lds_group(mma_row, lane / kTileM);
#endif
        #pragma unroll
        for (int step = 0; step < kStageK / 32; ++step) {
            const int k_group = kSingleRowLaneGroupedK ? lane / kTileM : step;
            const int column = kSingleRowLaneGroupedK ? k_group * 32 + step * 8 : k_group * 32 + (lane / kTileM) * 8;
            const Vector128 a = load_activation_k8<true>(storage.activation[stage], lane % kTileM, column);
            const Words a0 = {a[0], a[1]};
            const Words a1 = {a[2], a[3]};
            // Decode one gate/up pair at a time. Keep the activation live
            // across both pairs without keeping four decoded operands live.
            #pragma unroll
            for (int column_pair = 0; column_pair < 2; ++column_pair) {
                #pragma unroll
                for (int projection = 0; projection < 2; ++projection) {
                    const int part = column_pair + 2 * projection;
#if MEGAMOE_GATEUP_VECTOR_LDS
                    const int physical = kSingleRowLaneGroupedK
                        ? weight_lds_group(mma_row, step) * 16 + k_group * 4
                        : weight_chunk * 16 + k_group * 4;
#else
                    // In non-vector storage each 16-byte chunk is one K32 group.
                    const int physical = weight_lds_group(mma_row, k_group) * 16 + (column % 32) / 2;
#endif
                    const auto* packed_group = &storage.packed[stage][part][mma_row][physical];
                    uint32_t bits;
                    __builtin_memcpy(&bits, __builtin_assume_aligned(packed_group, 4), sizeof(bits));
                    const uint16_t exponent = storage.exponent[part][mma_row][k_group];
                    acc.fragments[part] = __builtin_mxc_mma_16x16x16bf16(
                        decode_fp4_k8<false>(bits, exponent), a0, acc.fragments[part]);
                    acc.fragments[part] = __builtin_mxc_mma_16x16x16bf16(
                        decode_fp4_k8<true>(bits, exponent), a1, acc.fragments[part]);
                }
            }
        }
#endif
        ProjectionTiming::add<&ProjectionTiming::mma>(timing, start);
    };
    constexpr int tail = kSingleRowFirstTailK;
    static_assert(tail >= 0 && tail <= K && tail % kStageK == 0);
    constexpr int first_k = tail ? K - tail : 0;
    uint8_t exponents[4];
    int current = 0;
    if (!await(first_k))
        return acc;
    prefetch(0, first_k, exponents);
    finish(exponents);
    #pragma unroll 1
    for (int step = kStageK; step < K; step += kStageK) {
        const int next = current ^ 1;
        const int base_k = step < tail ? first_k + step : step - tail;
        if (!await(base_k))
            return acc;
        prefetch(next, base_k, exponents);
        multiply(current);
        // Each scale row is produced and consumed by the same wave.
        // Retire its LDS reads before overwriting the shared scale slot.
#if !MEGAMOE_SINGLE_ROW_WIDE
        static_assert(kWaveTileN * (kStageK / 32) == kWaveSize);
        __builtin_mxc_arrive_bsmcnt(0);
#endif
        __syncwarp();
        finish(exponents);
        current = next;
    }
    multiply(current);
    __syncthreads();
    return acc;
}
