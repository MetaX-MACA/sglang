#pragma once

// Included inside megamoe after Buffers and the optional phase markers.
__device__ __forceinline__ void copy_input(const Buffers& b, Counter epoch, int stripe, int stripes) {
    mark<Phase::InputCopyBegin>(b);
    const auto& p = b.args.shape;
    auto* dest = reinterpret_cast<Vector128*>(b.bank(p.rank, epoch) + b.peer.input);
    // Same-stream producer used the local activation ring before peer publication.
    const auto* src=reinterpret_cast<const Vector128*>(b.activation);
    static_assert((kHidden+kHidden/32)%sizeof(Vector128)==0);
    constexpr int vectors=(kHidden+kHidden/32)/sizeof(Vector128);
    constexpr int stride=kHidden*2/sizeof(Vector128);
    for(int i=stripe*blockDim.x+threadIdx.x;i<b.live_rows*vectors;i+=stripes*blockDim.x){
        const int r=i/vectors, v=i%vectors;
        dest[r*stride+v]=__builtin_nontemporal_load(src+r*stride+v);
    }
    // This stamp is the leader's issue boundary. Existing releases drain the writes.
    mark<Phase::InputCopyIssued>(b);
}

__device__ void finish_exchange(const Buffers& b, Counter epoch, const Poll& poll, int& ok) {
    const auto& p = b.args.shape;
    auto& c = b.control;
#if MEGAMOE_MCTLASS_SHARED && !MEGAMOE_MCTLASS_COMBINE_HELP
    const int workers = m16_combine_ctas() - kDispatchCtas;
#else
    const int workers = gridDim.x - kDispatchCtas;
#endif
#if MEGAMOE_MCTLASS_SHARED && !MEGAMOE_MCTLASS_SEGMENTED
    if (!block_wait(&c.workers_returned, gridDim.x - kDispatchCtas, poll, Failure::LocalReturned, ok))
#else
    if (!block_wait(&c.workers_returned, workers, poll, Failure::LocalReturned, ok))
#endif
        return;
#if MEGAMOE_AUDIT_FAULTS
    // Exercise the already-satisfied counter path without corrupting memory.
    if (threadIdx.x == 0 && c.audit_fault == 2)
        atomicCAS(&c.error, 0u, static_cast<Counter>(Failure::BadSource));
    __syncthreads();
#endif
    if (!block_ok(threadIdx.x != 0 || load_acquire(&c.error) == 0, ok))
        return;
    if (threadIdx.x < p.ranks)
        store_release(&b.signal(threadIdx.x).returned[p.rank], epoch);
    mark<Phase::ReturnsPublished>(b);
    if (!block_wait(&c.workers_combined, workers, poll, Failure::LocalCombined, ok) ||
        !block_ok(threadIdx.x != 0 || load_acquire(&c.error) == 0, ok))
        return;
    if (threadIdx.x < p.ranks)
        store_release(&b.signal(threadIdx.x).consumed[p.rank], epoch);
    mark<Phase::ConsumedPublished>(b);
}
