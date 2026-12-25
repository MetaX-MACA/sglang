#pragma once

// Included inside megamoe after Buffers. Each specialization implements W13 and W2.
struct Task {
    int block;
    int expert;
    int n_tile;
};

template <int Tiles>
__device__ __forceinline__ Task claim(
    const Buffers& b, Counter* counter, Task& shared_task) {
    constexpr bool up = Tiles==kLinear1Tiles;
    constexpr unsigned stride = up ? 2u:1u;
    int& issued=up ? shared_task.block : shared_task.n_tile;
    const auto limit=b.control.pool_blocks;
    if(!threadIdx.x) issued=atomicAdd(counter,stride);
    __syncthreads();
    const unsigned index=issued;
    const int block=int(index/Tiles);
    if(block>=limit) return {-1,0,0};
    return {block,b.metadata()[block].expert,int(index%Tiles)};
}

__device__ __forceinline__ int rows_in_block(const Buffers& b, int block, int& shared_rows) {
#if MEGAMOE_TILE_METADATA
    return b.metadata()[block].rows;
#else
    if (threadIdx.x == 0) {
        int rows = 0;
        const auto* src = b.source + block * kPoolBlockM;
        while (rows < kPoolBlockM && src[rows].rank >= 0)
            ++rows;
        shared_rows = rows;
    }
    __syncthreads();
    return shared_rows;
#endif
}
