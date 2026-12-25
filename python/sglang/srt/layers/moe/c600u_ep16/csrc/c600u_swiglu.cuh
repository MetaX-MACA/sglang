#pragma once

#include "c600u_fp4_gemm.cuh"
#include <cmath>

namespace megamoe {

// Preserve the two accepted numerical paths. Moving the routing multiply
// across W2 or replacing the draft reciprocal changes BF16 rounding/results.
enum class SwigluRecipe { WeightedDivide, UnweightedReciprocal };

template <SwigluRecipe Recipe>
__device__ __forceinline__ uint64_t swiglu_bf16(
    Accumulator gate, Accumulator up, float weight, float clamp) {
    static_assert(Recipe == SwigluRecipe::WeightedDivide ||
                  Recipe == SwigluRecipe::UnweightedReciprocal);
    PackedBf16 value;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float g = fminf(static_cast<float>(static_cast<__bf16>(gate[i])), clamp);
        const float u = fmaxf(-clamp, fminf(static_cast<float>(static_cast<__bf16>(up[i])), clamp));
        if constexpr (Recipe == SwigluRecipe::WeightedDivide)
            value.bf16[i] = static_cast<__bf16>((g / (1.f + expf(-g))) * u * weight);
        else
            value.bf16[i] = static_cast<__bf16>((g * __builtin_mxc_rcpf(1.f + __expf(-g))) * u);
    }
    return value.bits;
}

__device__ __forceinline__ uint64_t weighted_swiglu(
    Accumulator gate, Accumulator up, float weight, float clamp) {
    return swiglu_bf16<SwigluRecipe::WeightedDivide>(gate, up, weight, clamp);
}

__device__ __forceinline__ uint64_t draft_swiglu(
    Accumulator gate, Accumulator up, float clamp) {
    return swiglu_bf16<SwigluRecipe::UnweightedReciprocal>(gate, up, 1.f, clamp);
}

}  // namespace megamoe
