#pragma once

// Included after the specialization defines its ready mask and stage granularity.
enum class Failure : Counter {
    None, InputReuse, InputReady, RingCapacity, L1Reuse, L1Ready,
    L2Reuse, L1Issued, L2Ready, ReturnReady, LocalReturned, LocalCombined,
    BadRoute, EpochOverflow, BadSource, WorkspaceMismatch, RemoteCacheReady
};

// Testbench builds retain the short watchdog. Serving builds explicitly use
// the frozen upstream MegaMoE budget to tolerate host-side rank arrival skew.
#ifndef MEGAMOE_TIMEOUT_CYCLES
#define MEGAMOE_TIMEOUT_CYCLES 2000000000ull
#endif
static_assert(MEGAMOE_TIMEOUT_CYCLES > 0, "watchdog must remain bounded");

struct Poll {
    Counter* error;
    unsigned long long start;

    __device__ explicit Poll(Counter* error) : error(error), start(clock64()) {}

    __device__ bool alive(Failure failure) const {
        if (__builtin_nontemporal_load(error))
            return false;
        if (clock64() - start < MEGAMOE_TIMEOUT_CYCLES)
            return true;
        atomicCAS(error, 0u, static_cast<Counter>(failure));
        return false;
    }
};

template <typename T>
__device__ __forceinline__ T load_acquire(const T* address) {
    auto value = __builtin_nontemporal_load(address);
    __builtin_mxc_fence(__ATOMIC_ACQUIRE, "device");
    return value;
}

__device__ __forceinline__ void store_release(const Counter* address, Counter value) {
    __builtin_mxc_fence(__ATOMIC_RELEASE, "device");
    __builtin_nontemporal_store(value, address);
}

__device__ __forceinline__ void finish_writes() {
    // Every writer orders its own stores before the CTA elects a publisher.
    __builtin_mxc_fence(__ATOMIC_RELEASE, "device");
    __syncthreads();
}

__device__ __forceinline__ void arrive(Counter* address) {
    __builtin_mxc_fence(__ATOMIC_RELEASE, "device");
    atomicAdd(address, 1u);
}

__device__ __forceinline__ bool wait_count(
    const Counter* address, Counter expected, const Poll& poll, Failure failure) {
    while (load_acquire(address) < expected) {
        if (!poll.alive(failure))
            return false;
    }
    return true;
}

__device__ __forceinline__ bool block_wait(
    const Counter* address, Counter expected, const Poll& poll, Failure failure, int& ok) {
    if (threadIdx.x == 0)
        ok = wait_count(address, expected, poll, failure);
    __syncthreads();
    const bool result = ok;
    __syncthreads();
    return result;
}

#if MEGAMOE_L2_MASK_CACHE
// DeepGEMM's pending_mask belongs to one L2 task. An acquired bit
// cannot change while this CTA still owns a read credit for this slot.
__device__ __forceinline__ bool wait_l2_stage_cached(
    const RingState& ring, int generation, int base_k, const Poll& poll,
    Mask& pending, Mask& snapshot) {
    const Mask bits = ((Mask{1} << kDependenciesPerStage) - 1) << (base_k / kTileN);
    if (!(pending & bits))
        return true;

    // Success clears all awaited bits before publishing. All ones therefore
    // remains an unambiguous failure marker even for the full 64-bit mask.
    constexpr Mask failed = ~Mask{0};
    if (threadIdx.x == 0) {
        const Mask expected = generation & 1 ? 0 : kL2Full;
        Mask remaining;
        do {
            remaining = (load_acquire(&ring.l2_ready) ^ expected) & kL2Full;
            if (!(remaining & bits))
                break;
            if (!poll.alive(Failure::L2Ready)) {
                remaining = failed;
                break;
            }
        } while (true);
        snapshot = remaining;
    }
    __syncthreads();
    pending = snapshot;
    __syncthreads();
    return pending != failed;
}
#else
__device__ __forceinline__ bool wait_l2_stage(
    const RingState& ring, int generation, int base_k, const Poll& poll, int& ok) {
    if (threadIdx.x == 0) {
        const Mask bits = ((Mask{1} << kDependenciesPerStage) - 1) << (base_k / kTileN);
        const Mask expected = generation & 1 ? 0 : bits;
        ok = true;
        while ((load_acquire(&ring.l2_ready) & bits) != expected) {
            if (!poll.alive(Failure::L2Ready)) {
                ok = false;
                break;
            }
        }
    }
    __syncthreads();
    const bool result = ok;
    __syncthreads();
    return result;
}
#endif

__device__ __forceinline__ bool block_ok(bool leader_ok, int& ok) {
    if (threadIdx.x == 0)
        ok = leader_ok;
    __syncthreads();
    const bool result = ok;
    __syncthreads();
    return result;
}

__device__ __forceinline__ bool await_peers(
    const Counter* flags, Counter epoch, const Poll& poll, Failure failure,
    int ranks, int& ok) {
    if (ranks == 16) {
        bool failed = false;
        if (threadIdx.x < 16)
            failed = !wait_count(flags + threadIdx.x, epoch, poll, failure);
        return !__syncthreads_or(failed);
    }
    bool ready = true;
    if (threadIdx.x == 0)
        for (int peer = 0; peer < ranks && ready; ++peer)
            ready = wait_count(flags + peer, epoch, poll, failure);
    return block_ok(ready, ok);
}
