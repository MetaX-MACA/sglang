#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

// Overrides are for isolated shape bring-up. Published service configurations
// and host capability checks remain pinned until each combination is validated.
#ifndef MEGAMOE_MODEL_HIDDEN
#define MEGAMOE_MODEL_HIDDEN 5120
#endif
#ifndef MEGAMOE_MODEL_INTERMEDIATE
#define MEGAMOE_MODEL_INTERMEDIATE 2304
#endif
#ifndef MEGAMOE_MODEL_TOPK
#define MEGAMOE_MODEL_TOPK 0
#endif

namespace megamoe {

// Shared compile-time dimensions; numerical order stays specialization-owned.
template <int DefaultTopK>
struct Fp4ModelShape {
    static constexpr int hidden = MEGAMOE_MODEL_HIDDEN;
    static constexpr int intermediate = MEGAMOE_MODEL_INTERMEDIATE;
    static constexpr int topk = MEGAMOE_MODEL_TOPK ? MEGAMOE_MODEL_TOPK : DefaultTopK;
    using CombineRoutes = std::conditional_t<topk == 32, uint32_t, int>;
    static constexpr int combine_width = 1024;
    static constexpr int combine_chunks = 1 + (hidden - 1) / combine_width;
    static_assert(hidden > 0 && hidden % 256 == 0,
                  "FP4 hidden dimension requires H256 alignment");
    static_assert(intermediate > 0 && intermediate % 128 == 0 && intermediate <= 4096,
                  "K128 stages and W13 ready mask require I128 alignment and I<=4096");
    static_assert(topk > 0 && topk <= 32, "top-k exceeds the 32-bit combine route mask");
};

// Shared launch ABI. Runtime capacity and ranks are independent of model shape.
constexpr int kMaxRanks = 32;

struct Projection {
    const uint8_t* weight;
    const uint8_t* scale;
    size_t expert_stride;
    size_t group_stride;
    size_t n_stride;
};

struct Problem {
    int rank;
    int ranks;
    int local_experts;
    int max_tokens;
    int tokens;
    int ring_slots;
    float clamp;
};

struct KernelArgs {
    Problem shape;
    const uint16_t* input;
    const int64_t* experts;
    const float* routing_weight;
    uint16_t* output;
    Projection gateup;
    Projection down;
    uint8_t* work;
    uint8_t* peers[kMaxRanks];
};

static_assert(sizeof(Problem) == 28);
static_assert(sizeof(Projection) == 40);
static_assert(sizeof(KernelArgs) == 408);

}  // namespace megamoe
