#pragma once

// The enclosing routed variant supplies the compiled H/I/top-k, its CTA
// watchdog, and the epoch published by its launch owner.
constexpr int kSharedExperts = MEGAMOE_SHARED_EXPERTS;
static_assert(kSharedExperts > 0 && int64_t(kIntermediate) * kSharedExperts <= INT32_MAX / 2);
static_assert(kTopK + 1 <= 32, "the shared slot and routed outputs share the combine contract");
constexpr int kSharedWidth = kIntermediate * kSharedExperts;
static_assert(kSharedWidth % kTileN == 0 && kHidden % kTileN == 0);

struct SharedRunState {
    Counter started;
    Counter quant_ctas;
    Counter tickets[3];

    __device__ SharedSlotState* slots() { return reinterpret_cast<SharedSlotState*>(this + 1); }
};

struct SharedKernelArgs {
    Fp8Projection gate_up, down;
    uint8_t* hidden;
    float* hidden_scales;
    SharedRunState* state;
    int block_m, slots;
    float routed_scale;

    __host__ __device__ SharedTasks tasks(int tokens, int workers) const {
        return {tokens, block_m, kSharedWidth / kTileN, kHidden / kTileN, slots, workers};
    }
};

__device__ __forceinline__ SharedFp8Io shared_io_for_launch(
    const KernelArgs& args, const SharedKernelArgs& shared) {
    auto* output = reinterpret_cast<__bf16*>(args.output);
    return {shared_input_in_output(output, kHidden), shared.gate_up, shared.down,
            shared.hidden, shared.hidden_scales, output, kHidden, kSharedWidth,
            shared.block_m, args.shape.clamp};
}

__device__ void start_shared_epoch(const SharedKernelArgs& shared, Counter epoch) {
    auto& state = *shared.state;
    if (threadIdx.x == 0)
        state.quant_ctas = state.tickets[0] = state.tickets[1] = state.tickets[2] = 0;
    for (int slot = threadIdx.x; slot < shared.slots; slot += blockDim.x)
        state.slots()[slot] = {};
    finish_writes();
    if (threadIdx.x == 0)
        store_release(&state.started, epoch);
}

// SGLang's external shared path combines two BF16 results. Preserve the
// routed BF16 boundary before scaling and adding the local shared output.
__device__ __forceinline__ __bf16 combine_shared_value(__bf16 shared, __bf16 routed, float scale) {
    return static_cast<__bf16>(fmaf(scale, float(routed), float(shared)));
}
