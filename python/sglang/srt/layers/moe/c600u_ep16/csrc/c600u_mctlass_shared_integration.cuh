#pragma once

// Included within megamoe. The generated payload is an xcore1600 device
// function image with PC-relative control flow. The shared CTA never returns
// to the routed path once it enters this image.
#include "c600u_mctlass_shared_payload.inc"

constexpr int kMctlassPanel = 128;
#ifndef MEGAMOE_MCTLASS_ROW_BLOCKS
#define MEGAMOE_MCTLASS_ROW_BLOCKS 1
#endif
#ifndef MEGAMOE_MCTLASS_DYNAMIC_ROWS
#define MEGAMOE_MCTLASS_DYNAMIC_ROWS 0
#endif
constexpr bool kMctlassDynamicRows = MEGAMOE_MCTLASS_DYNAMIC_ROWS;
constexpr int kMctlassRowBlocks = MEGAMOE_MCTLASS_ROW_BLOCKS;
constexpr int kMctlassBlockRows = kMctlassRowBlocks == 1 ? 8 : 16;
constexpr int kMctlassRows = kMctlassRowBlocks * kMctlassBlockRows;
constexpr int kMctlassUpPanels = kSharedWidth / kMctlassPanel;
#ifndef MEGAMOE_MCTLASS_WORKER_GROUPS
#define MEGAMOE_MCTLASS_WORKER_GROUPS MEGAMOE_MCTLASS_ROW_BLOCKS
#endif
constexpr int kMctlassWorkerGroups = MEGAMOE_MCTLASS_WORKER_GROUPS;
constexpr int kMctlassSharedCtas = kMctlassUpPanels * kMctlassWorkerGroups;
static_assert(kMctlassWorkerGroups > 0 && kMctlassWorkerGroups <= kMctlassRowBlocks);
static_assert(kMctlassRowBlocks >= 1 && kMctlassRowBlocks <= 6);
static_assert(kMctlassRowBlocks == 1 || !MEGAMOE_MCTLASS_SEGMENTED);
static_assert(!kMctlassDynamicRows || (kMctlassRowBlocks > 1 && !MEGAMOE_MCTLASS_SEGMENTED));
static_assert(kMctlassBlockRows * (kTileN / 4) <= kTileThreads);
constexpr int kMctlassDownPanels = kHidden / kMctlassPanel;
constexpr int kMctlassSegments = kSharedWidth / 256;
static_assert(kHidden == 5120 && kSharedWidth == 2304 && kTileM == 16 &&
              kTileThreads == 256 && kMctlassUpPanels == 18 && kMctlassDownPanels == 40);

struct alignas(16) MctlassParams {
    uint64_t words[20];
};

struct alignas(8) MctlassCompletion {
    const __bf16* tiles;
    uint8_t* hidden;
    float* scales;
    Counter* pair_arrivals;
    Counter* completed;
    Counter* error;
    int rows, width;
    float clamp;
    const MctlassParams* down_desc;
    Counter* returned;
#if MEGAMOE_MCTLASS_SEGMENTED
    Counter* segments;
#endif
};
static_assert(sizeof(MctlassParams) == 160 &&
              sizeof(MctlassCompletion) == 80 + 8 * MEGAMOE_MCTLASS_SEGMENTED);
#if MEGAMOE_MCTLASS_SEGMENTED
static_assert(offsetof(MctlassCompletion, segments) == 80 && kMctlassSegments == 9);
#endif
static_assert(offsetof(MctlassCompletion, down_desc) == 64 &&
              offsetof(MctlassCompletion, returned) == 72);

struct alignas(16) MctlassSharedState {
    Counter started;
    Counter quant_ctas;
    Counter arrivals[kMctlassUpPanels];
    Counter activated;
    Counter returned;
    MctlassParams gate, down, envelope;
    MctlassCompletion completion;
#if MEGAMOE_MCTLASS_SEGMENTED
    Counter segments[kMctlassSegments];
#endif

    __device__ __bf16* scratch() { return reinterpret_cast<__bf16*>(this + 1); }
};
static_assert(offsetof(MctlassSharedState, started) == 0);
#if MEGAMOE_MCTLASS_SEGMENTED
static_assert(offsetof(MctlassSharedState, segments) == 664 && sizeof(MctlassSharedState) == 704);
#endif

constexpr size_t kMctlassStateStride =
    sizeof(MctlassSharedState) + kMctlassBlockRows * kHidden * sizeof(__bf16);
static_assert(kMctlassStateStride % alignof(MctlassSharedState) == 0);

__host__ __device__ constexpr int mctlass_block_count(int rows) {
    return kMctlassDynamicRows ? ceil_div(rows, kMctlassBlockRows) : kMctlassRowBlocks;
}

__device__ inline MctlassSharedState& mctlass_state(const SharedKernelArgs& shared, int block = 0) {
    return *reinterpret_cast<MctlassSharedState*>(
        reinterpret_cast<uint8_t*>(shared.state) + size_t(block) * kMctlassStateStride);
}

__device__ __forceinline__ int mctlass_rows_in_block(int tokens, int block) {
    if constexpr (kMctlassRowBlocks == 1)
        return tokens;
    return min(kMctlassBlockRows, max(0, tokens - block * kMctlassBlockRows));
}

__device__ inline void mctlass_describe(MctlassParams& params, int rows, int n, int k,
    const void* input, const void* a_scale, const Fp8Projection& weights, void* output) {
    // The extracted device symbol reads one 160-byte value argument. Batch Z
    // is one. Both destination fields designate the same BF16 allocation.
    params.words[0] = uint64_t(n) << 32 | uint32_t(rows);
    params.words[1] = k;
    params.words[4] = reinterpret_cast<uintptr_t>(a_scale);
    params.words[5] = reinterpret_cast<uintptr_t>(weights.scale);
    params.words[6] = uint64_t{1} << 32;
    params.words[7] = uint64_t{0x3f800000} << 32;
    params.words[8] = reinterpret_cast<uintptr_t>(input);
    params.words[9] = reinterpret_cast<uintptr_t>(weights.weight);
    params.words[10] = params.words[11] = reinterpret_cast<uintptr_t>(output);
    params.words[12] = size_t(rows) * k;
    params.words[13] = size_t(n) * k;
    params.words[14] = params.words[15] = size_t(rows) * n;
}

__device__ void start_mctlass_epoch(const KernelArgs& args, const SharedKernelArgs& shared,
                                    Counter epoch, Counter* error, int block = 0) {
    auto& state = mctlass_state(shared, block);
    const int lane = threadIdx.x;
    if (lane < kMctlassUpPanels)
        state.arrivals[lane] = 0;
#if MEGAMOE_MCTLASS_SEGMENTED
    if (lane < kMctlassSegments)
        state.segments[lane] = 0;
#endif
    if (lane < 20) {
        state.gate.words[lane] = 0;
        state.down.words[lane] = 0;
        state.envelope.words[lane] = 0;
    }
    __syncthreads();
    if (lane == 0) {
        const int row_begin = block * kMctlassBlockRows;
        const int rows = mctlass_rows_in_block(args.shape.tokens, block);
        state.quant_ctas = state.activated = state.returned = 0;
        if (kMctlassRowBlocks == 1 || rows) {
            auto* scratch = state.scratch();
            auto* input_quantized = reinterpret_cast<uint8_t*>(args.output) + size_t(row_begin) * kHidden * sizeof(__bf16);
            auto* hidden = shared.hidden + size_t(row_begin) * kSharedWidth;
            auto* scales = shared.hidden_scales + size_t(row_begin) * (kSharedWidth / kFp8Group);
            mctlass_describe(state.gate, rows, 2 * kSharedWidth, kHidden, input_quantized,
                input_quantized + size_t(rows) * kHidden, shared.gate_up, scratch);
            mctlass_describe(state.down, rows, kHidden, kSharedWidth, hidden, scales, shared.down, scratch);
            state.completion = {scratch, hidden, scales, state.arrivals,
                &state.activated, error, rows, kSharedWidth, args.shape.clamp, &state.down, &state.returned
    #if MEGAMOE_MCTLASS_SEGMENTED
                , state.segments
    #endif
            };
            state.envelope.words[16] = reinterpret_cast<uintptr_t>(&state.gate);
            state.envelope.words[17] = reinterpret_cast<uintptr_t>(&state.down);
            state.envelope.words[18] = reinterpret_cast<uintptr_t>(&state.completion);
        }
    }
    finish_writes();
    if (lane == 0)
        store_release(&state.started, epoch);
}

__device__ __forceinline__ void run_mctlass_worker(const KernelArgs& args,
    MctlassSharedState& state, __bf16 (&tile)[kTileM][kTileN], Counter epoch,
    int worker, const Poll& poll, int& ok, int block = 0) {
    const int row_begin = block * kMctlassBlockRows;
    const int rows = mctlass_rows_in_block(args.shape.tokens, block);
    if (!rows || !block_wait(&state.started, epoch, poll, Failure::InputReady, ok))
        return;
    auto* q = reinterpret_cast<uint8_t*>(args.output) + size_t(row_begin) * kHidden * sizeof(__bf16);
    auto* scales = reinterpret_cast<float*>(q + size_t(rows) * kHidden);
    for (int column = worker * kTileN; column < kHidden; column += kMctlassUpPanels * kTileN) {
        const int row = threadIdx.x / (kTileN / 4);
        const int offset = threadIdx.x % (kTileN / 4) * 4;
        if (row < rows)
            __builtin_memcpy(&tile[row][offset],
                reinterpret_cast<const __bf16*>(args.input) + size_t(row_begin + row) * kHidden + column + offset,
                4 * sizeof(__bf16));
        __syncthreads();
        quantize_shared_tile(tile, q + column, scales + column / kFp8Group * rows,
                             rows, kHidden, 1, rows);
        __syncthreads();
    }
    finish_writes();
    if (threadIdx.x == 0)
        arrive(&state.quant_ctas);
    if (!block_wait(&state.quant_ctas, kMctlassUpPanels, poll, Failure::InputReady, ok))
        return;
    const auto envelope = reinterpret_cast<uintptr_t>(&state.envelope);
    asm volatile("rfl_b32 s0, %0\n\t"
                 "rfl_b32 s1, %1\n\t"
                 "rfl_b32 s5, %2\n\t"
                 "mov_b32 r0, %3\n\t"
                 "smov_b32 s4, 0\n\t"
                 "smov_b32 s6, 0\n\t"
                 "snop 3\n\t"
                 MEGAMOE_MCTLASS_PAYLOAD
                 : : "r"(uint32_t(envelope)), "r"(uint32_t(envelope >> 32)),
                     "r"(worker), "r"(int(threadIdx.x))
#if !MEGAMOE_MCTLASS_SEGMENTED
                 : "memory", "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "s12", "s13", "s14", "s15", "s16", "s17", "s18", "s19", "s20", "s21", "s22", "s23", "s24", "s25", "s26", "s27", "s28", "s29", "s30", "s31", "s32", "s33", "s34", "s35", "s36", "s37", "s38", "s39", "s40", "s41", "s42", "s43", "s44", "s45", "s46", "s47", "s48", "s49", "s50", "s51", "s52", "s53", "s54", "s55", "s56", "s57", "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", "r16", "r17", "r18", "r19", "r20", "r21", "r22", "r23", "r24", "r25", "r26", "r27", "r28", "r29", "r30", "r31", "r32", "r33", "r34", "r35", "r36", "r37", "r38", "r39", "r40", "r41", "r42", "r43", "r44", "r45", "r46", "r47", "r48", "r49", "r50", "r51", "r52", "r53", "r54", "r55", "r56", "r57", "r58", "r59", "r60", "r61", "r62", "r63", "r64", "r65", "r66", "r67", "r68", "r69", "r70", "r71", "r72", "r73", "r74", "r75", "r76", "r77", "r78", "r79", "r80", "r81", "r82", "r83", "r84", "r85", "r86", "r87", "r88", "r89", "r90", "r91", "r92", "r93", "r94", "r95", "r96", "r97", "r98", "r99", "r100", "r101", "r102", "r103", "r104", "r105", "r106", "r107", "r108", "r109", "r110", "r111", "r112", "r113", "r114", "r115", "r116", "r117", "r118", "r119", "r120", "r121", "r122", "r123", "r124", "r125", "r126", "r127", "r128", "r129", "r130", "r131", "r132", "r133", "r134", "r135", "r136", "r137", "r138", "r139", "r140", "r141", "r142", "r143", "r144", "r145", "r146", "r147", "r148", "r149", "r150", "r151", "r152", "r153", "r154", "r155", "r156", "r157", "r158", "r159", "r160", "r161"
#else
                 : "memory", "s0", "s1", "s4", "s5", "s6", "s45", "r0", "r157"
#if MEGAMOE_MCTLASS_SEGMENTED
                 , "r161", "s57"
#endif
#endif
    );
}
