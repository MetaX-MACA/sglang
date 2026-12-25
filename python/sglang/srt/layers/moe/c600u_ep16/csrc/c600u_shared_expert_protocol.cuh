#pragma once

// Included in megamoe after the specialization's Poll and CTA primitives.
struct SharedSlotState {
    Counter w13_written;
    Counter w2_finished;
};

template <SharedPhase Phase, typename Compute>
__device__ bool run_shared_tasks(
    const SharedTasks& tasks, Counter* ticket, SharedSlotState* slots,
    SharedTask& shared_task, const Poll& poll, int& ok, const Compute& compute) {
    while (true) {
        if (threadIdx.x == 0)
            shared_task = tasks.task(Phase, atomicAdd(ticket, 1u));
        __syncthreads();
        const SharedTask task = shared_task;
        __syncthreads();
        if (task.block < 0)
            return true;

        auto& slot = slots[task.slot];
        const bool up = task.projection == SharedProjection::W13;
        if (!block_wait(up ? &slot.w2_finished : &slot.w13_written, task.required,
                        poll, up ? Failure::L2Reuse : Failure::L2Ready, ok))
            return false;
        if (!compute(task))
            return false;
        finish_writes();
        if (threadIdx.x == 0)
            arrive(up ? &slot.w13_written : &slot.w2_finished);
    }
}

__device__ __forceinline__ bool wait_shared_output(
    const SharedTasks& tasks, const SharedSlotState* slots, int token,
    const Poll& poll, int& ok) {
    const int block = token / tasks.block_m;
    const unsigned expected = unsigned(block / tasks.slots + 1) * tasks.w2_tiles;
    return block_wait(&slots[block % tasks.slots].w2_finished, expected,
                      poll, Failure::ReturnReady, ok);
}
