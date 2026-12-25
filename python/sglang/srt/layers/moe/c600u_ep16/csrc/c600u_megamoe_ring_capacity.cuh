#pragma once

// Included after the specialization defines its W13 and W2 task counts.
// DeepGEMM 5081f851 scheduler/mega_moe.cuh maps CTA pairs to one task
// producer. Here one four-wave CTA is the task producer and its own consumer.
__host__ __device__ constexpr int l1_warmup(int blocks, int workers) {
    const int first_l2_blocks = ceil_div(workers, kLinear2Tiles);
    const int first = ceil_div(first_l2_blocks * kLinear1Tiles, workers);
    const int delta = kLinear1Tiles > kLinear2Tiles ? kLinear1Tiles - kLinear2Tiles : 0;
    const int interleave = ceil_div(kLinear1Tiles + (blocks - 1) * delta, workers) + 1;
    return first > interleave ? first : interleave;
}

__host__ __device__ constexpr int live_ring_blocks(int blocks, int workers) {
    if (!blocks)
        return 0;
    const int all_l1 = blocks * kLinear1Tiles;
    const int warmup_tasks = l1_warmup(blocks, workers) * workers;
    const int initial = ceil_div(warmup_tasks < all_l1 ? warmup_tasks : all_l1, kLinear1Tiles);
    const int growth = kLinear2Tiles > kLinear1Tiles
        ? ceil_div(blocks * (kLinear2Tiles - kLinear1Tiles), kLinear2Tiles) : 0;
    const int margin = ceil_div(workers, kLinear1Tiles < kLinear2Tiles ? kLinear1Tiles : kLinear2Tiles);
    const int capacity = initial + growth + margin;
    return capacity < blocks ? capacity : blocks;
}
