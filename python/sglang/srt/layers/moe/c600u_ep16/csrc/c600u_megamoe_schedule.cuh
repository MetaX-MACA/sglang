#pragma once
#include "c600u_fp4_gemm.cuh"
#include "c600u_megamoe_abi.cuh"

#ifndef MEGAMOE_L2_MASK_CACHE
#define MEGAMOE_L2_MASK_CACHE 0
#endif

#ifndef MEGAMOE_L2_N128
#define MEGAMOE_L2_N128 0
#endif
#ifndef MEGAMOE_L2_N256
#define MEGAMOE_L2_N256 0
#endif
#ifndef MEGAMOE_L2_N192
#define MEGAMOE_L2_N192 0
#endif

namespace megamoe {
constexpr int kLinear1Tiles = kIntermediate / kTileN;
constexpr int kLinear2TileN = MEGAMOE_L2_N256 ? 256 : MEGAMOE_L2_N192 ? 192 : MEGAMOE_L2_N128 ? 128 : kTileN;
constexpr int kLinear2Tiles = ceil_div(kHidden, kLinear2TileN);
constexpr Mask kL2Full = ~Mask{0} >> (64 - kLinear1Tiles);
constexpr int kDependenciesPerStage = kStageK / kTileN;
static_assert(MEGAMOE_L2_N192 ? kHidden % kLinear2TileN == 2 * kTileN : kHidden % kLinear2TileN == 0);
static_assert(kIntermediate % kStageK == 0);
static_assert(kLinear1Tiles <= 64 && kStageK % kTileN == 0);

#include "c600u_megamoe_sync.cuh"

#include "c600u_megamoe_ring_capacity.cuh"

} // namespace megamoe
