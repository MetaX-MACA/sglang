#pragma once

#include <cstdint>

namespace megamoe {

enum class SharedPhase { UpFront, EarlyDown, Tail };
enum class SharedProjection { W13, W2 };

struct SharedTask {
    SharedProjection projection;
    int block, tile, first_row, valid_rows, slot;
    unsigned required, complete;
};

// A local plan over caller-owned staging slots, independent of routed IDs and
// peer memory. W13 and W2 share the intermediate slot; W2 writes the local
// output row. A task counter has one atomic ticket per task, per phase.
struct SharedTasks {
    int tokens, block_m, w13_tiles, w2_tiles, slots, workers;

    __host__ __device__ constexpr int blocks() const {
        return tokens / block_m + (tokens % block_m != 0);
    }

    __host__ __device__ constexpr bool valid() const {
        if (tokens < 0 || block_m <= 0 || w13_tiles <= 0 || w2_tiles <= 0 ||
            slots <= 0 || workers <= 0)
            return false;
        const int64_t tiles = int64_t(w13_tiles) + w2_tiles;
        // Bound data/task indices, counters, and out-of-range claims on exit.
        return tiles * slots <= INT32_MAX &&
               tiles * blocks() + workers <= INT32_MAX;
    }

    __host__ __device__ constexpr int initial_blocks() const {
        return blocks() < slots ? blocks() : slots;
    }

    __host__ __device__ constexpr bool early_down() const {
        return initial_blocks() * w2_tiles <= workers;
    }

    __host__ __device__ constexpr int count(SharedPhase phase) const {
        const int initial = initial_blocks();
        if (phase == SharedPhase::UpFront)
            return initial * w13_tiles;
        if (phase == SharedPhase::EarlyDown)
            return early_down() ? initial * w2_tiles : 0;
        return (early_down() ? 0 : initial * w2_tiles) +
               (blocks() - initial) * (w13_tiles + w2_tiles);
    }

    __host__ __device__ constexpr SharedTask task(SharedPhase phase, unsigned ticket) const {
        if (ticket >= unsigned(count(phase)))
            return {SharedProjection::W13, -1, 0, 0, 0, 0, 0, 0};
        const int index = int(ticket);
        if (phase == SharedPhase::UpFront)
            return make(SharedProjection::W13, index, 0, w13_tiles);
        if (phase == SharedPhase::EarlyDown)
            return make(SharedProjection::W2, index, 0, w2_tiles);

        const int initial = initial_blocks();
        const int initial_down = early_down() ? 0 : initial * w2_tiles;
        if (index < initial_down)
            return make(SharedProjection::W2, index, 0, w2_tiles);
        // Issue all producers of each subsequent window before its consumers.
        // Prior windows can still be running when tickets of the next window
        // are assigned. Their W2 completion protects the reused slots.
        const int relative = index - initial_down;
        const int window_capacity = slots * (w13_tiles + w2_tiles);
        const int first = initial + relative / window_capacity * slots;
        const int blocks_left = blocks() - first;
        const int window = blocks_left < slots ? blocks_left : slots;
        const int in_window = relative % window_capacity;
        const int up_count = window * w13_tiles;
        if (in_window < up_count)
            return make(SharedProjection::W13, in_window, first, w13_tiles);
        return make(SharedProjection::W2, in_window - up_count, first, w2_tiles);
    }

private:
    __host__ __device__ constexpr SharedTask make(
        SharedProjection projection, int index, int first, int tiles) const {
        const int block = first + index / tiles;
        const int row = block * block_m;
        const int remaining = tokens - row;
        const unsigned generation = block / slots;
        const bool up = projection == SharedProjection::W13;
        const unsigned required = up ? generation * w2_tiles : (generation + 1) * w13_tiles;
        return {projection, block, index % tiles, row, remaining < block_m ? remaining : block_m,
                block % slots, required, (generation + 1) * tiles};
    }
};

}  // namespace megamoe
