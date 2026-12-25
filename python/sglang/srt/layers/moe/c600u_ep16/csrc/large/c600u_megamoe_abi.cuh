#pragma once

// Build-time only. All ranks must use the same large library and IPC layout.
#ifndef DS41_EP16_MX_RELAY
#define DS41_EP16_MX_RELAY 0
#endif
#if DS41_EP16_MX_RELAY != 0 && DS41_EP16_MX_RELAY != 1
#error Invalid DS41_EP16_MX_RELAY
#endif
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include "c600u_megamoe_problem.cuh"

#ifndef MEGAMOE_TRACE_PHASES
#define MEGAMOE_TRACE_PHASES 0
#endif

#ifndef MEGAMOE_RETURN_SHADOW
#define MEGAMOE_RETURN_SHADOW 0
#endif

#ifndef MEGAMOE_AUDIT_FAULTS
#define MEGAMOE_AUDIT_FAULTS 0
#endif

#ifndef MEGAMOE_BLOCK_M32
#define MEGAMOE_BLOCK_M32 0
#endif

#ifndef MEGAMOE_BLOCK_M64
#define MEGAMOE_BLOCK_M64 0
#endif
#ifndef MEGAMOE_BLOCK_M48
#define MEGAMOE_BLOCK_M48 0
#endif

#ifndef MEGAMOE_DISPATCH_CTAS
#define MEGAMOE_DISPATCH_CTAS 1
#endif

#ifndef MEGAMOE_COMPACT_ROUTES
#define MEGAMOE_COMPACT_ROUTES 0
#endif

#ifndef MEGAMOE_CACHE_PEER_RANGES
#define MEGAMOE_CACHE_PEER_RANGES 0
#endif

#ifndef MEGAMOE_PARALLEL_INPUT_COPY
#define MEGAMOE_PARALLEL_INPUT_COPY 0
#endif
#ifndef MEGAMOE_DEDUP_REMOTE_PULL
#define MEGAMOE_DEDUP_REMOTE_PULL 0
#endif
#ifndef MEGAMOE_TILE_METADATA
#define MEGAMOE_TILE_METADATA 0
#endif

#ifndef MEGAMOE_PEER_ROUTE_INBOX
#define MEGAMOE_PEER_ROUTE_INBOX 0
#endif

namespace megamoe {
static_assert(!MEGAMOE_BLOCK_M32 || !MEGAMOE_BLOCK_M64);
static_assert(!MEGAMOE_BLOCK_M48 || MEGAMOE_BLOCK_M64);
constexpr int kPoolRowTiles = MEGAMOE_BLOCK_M48 ? 4 : MEGAMOE_BLOCK_M64 ? 4 : MEGAMOE_BLOCK_M32 ? 2 : 1;
constexpr int kPoolBlockM = kPoolRowTiles * kTileM;
constexpr int kDispatchCtas = MEGAMOE_DISPATCH_CTAS;
constexpr bool kCompactRoutes = MEGAMOE_COMPACT_ROUTES != 0;
constexpr bool kCachePeerRanges = MEGAMOE_CACHE_PEER_RANGES != 0;
static_assert(kDispatchCtas == 1 || kDispatchCtas == 2 || kDispatchCtas == 4 || kDispatchCtas == 8);
static_assert(MEGAMOE_PARALLEL_INPUT_COPY >= 0 && MEGAMOE_PARALLEL_INPUT_COPY <= 2);
static_assert(!MEGAMOE_PARALLEL_INPUT_COPY || kDispatchCtas > 1);
using ModelShape = Fp4ModelShape<6>;
constexpr int kHidden = ModelShape::hidden;
constexpr int kIntermediate = ModelShape::intermediate;
constexpr int kTopK = ModelShape::topk;
constexpr int kMaxLocalExperts = 256;
constexpr int kMaxCompactExperts = 2048;
constexpr int kMaxTokens = 32768;
constexpr int kMaxDedupTokens = 256;
constexpr int kDedupRanks = 8;
constexpr int kDedupLocalExperts = 48;
constexpr int kRepeatedRemoteEdge = 1 << 29;
static_assert(kMaxTokens * kTopK < kRepeatedRemoteEdge);
static_assert(kDedupRanks * kDedupLocalExperts + kMaxDedupTokens <= kMaxCompactExperts);
constexpr int kMaxRingSlots = 65535;
constexpr int kMaxCtas = 256;

using Counter = unsigned;
using Mask = unsigned long long;

struct SourceKey {
    int rank;
    int edge;
};

struct TileMetadata {
    int expert;
    int rows;
};

struct PeerRange {
    int row_end;
    int edge_begin;
};

__host__ __device__ constexpr int peer_for_row(const PeerRange* ranges, int ranks, int row) {
    int lo = 0;
    int hi = ranks;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (row < ranges[mid].row_end)
            hi = mid;
        else
            lo = mid + 1;
    }
    return lo;
}

struct alignas(16) PeerSignals {
    Counter input[kMaxRanks];
    Counter returned[kMaxRanks];
    Counter consumed[kMaxRanks];
};

struct alignas(16) RingState {
    Counter l1_ready;
    Counter l1_empty;
    Counter l2_empty;
    Mask l2_ready;
};

struct alignas(16) Control {
    Counter cta_epoch[kMaxCtas];
    Mask launch_layout;
    Counter launch_specialization;
    Counter error;
    Counter started;
#if MEGAMOE_PARALLEL_INPUT_COPY
    Counter input_copy_epoch;
    Counter input_copies_done;
#endif
    Counter linear1;
    Counter linear2;
    Counter workers_returned;
    Counter workers_combined;
#if MEGAMOE_AUDIT_FAULTS
    Counter audit_fault;
#endif
    int pool_blocks;
    int expert_offsets[kMaxLocalExperts + 1];
};

// The route producer uses its existing shared array for both counts and
// owner-relative offsets. Wider expert or route envelopes use source lists.
__host__ __device__ constexpr bool use_peer_route_inbox(const Problem& p) {
    return MEGAMOE_PEER_ROUTE_INBOX && kCompactRoutes &&
           !MEGAMOE_DEDUP_REMOTE_PULL && 2 * p.ranks * p.local_experts <= kMaxCompactExperts &&
           p.max_tokens * kTopK <= (1 << 16);
}

// Injectively encode the fields that define workspace and arena offsets.
// tokens may vary inside the fixed max_tokens envelope on a serialized owner.
__host__ __device__ constexpr Mask workspace_layout_key(const Problem& p, int grid) {
    static_assert(kMaxCtas < 512 && kMaxRanks < 64 &&
                  kMaxLocalExperts < 512 && kMaxTokens < 65536 && kMaxRingSlots < 65536);
    return Mask(grid) | (Mask(p.ring_slots) << 9) | (Mask(p.max_tokens) << 25) |
           (Mask(p.local_experts) << 41) | (Mask(p.ranks) << 50) | (Mask(p.rank) << 56);
}

__host__ __device__ constexpr Counter workspace_specialization_key(int l2_tile_n) {
    return 1u | (Counter(kPoolBlockM == 32) << 1) | (Counter(l2_tile_n == 128) << 2) |
           (Counter(MEGAMOE_RETURN_SHADOW) << 4) |
           (Counter(MEGAMOE_AUDIT_FAULTS) << 5) | (Counter((kDispatchCtas - 1) & 3) << 6) |
           (Counter(kCompactRoutes) << 8) | (Counter(kCachePeerRanges) << 9) |
           (Counter(kPoolBlockM == 64) << 10) | (Counter(kDispatchCtas == 8) << 11) |
           (Counter(MEGAMOE_PARALLEL_INPUT_COPY) << 12) |
           (Counter(MEGAMOE_TILE_METADATA) << 18) |
           (Counter(MEGAMOE_DEDUP_REMOTE_PULL) << 19) |
           (Counter(l2_tile_n == 256) << 21) | (Counter(MEGAMOE_TRACE_PHASES) << 22) |
           (Counter(l2_tile_n == 192) << 23) | (Counter(MEGAMOE_PEER_ROUTE_INBOX) << 28);
}

__host__ __device__ constexpr int ceil_div(int n, int d) {
    return (n + d - 1) / d;
}

__host__ __device__ constexpr size_t align16(size_t bytes) {
    return (bytes + 15) & ~size_t{15};
}

// Each source publishes expert counts and expert-major lists of (token, topk)
// edges. All peers use identical offsets inside the symmetric allocation.
#if MEGAMOE_VERIFY_ROWS == 512
// The large route inbox packs 24 local experts and up to 512*6 edges.
using InboxPacket = uint32_t;
constexpr unsigned kInboxEdgeBits = 12;
constexpr unsigned kInboxEdgeMask = (1u << kInboxEdgeBits) - 1;
static_assert(512*kTopK <= (1u << kInboxEdgeBits));
#endif
struct PeerLayout {
    size_t input, weight, counts, offsets, edges, returned, bank_bytes, bytes;

#if defined(MEGAMOE_SHARED_LAYOUT) && MEGAMOE_SHARED_LAYOUT
    __host__ __device__ PeerLayout() = default;
#endif

    __host__ __device__ explicit PeerLayout(const Problem& p) {
        const size_t t = p.max_tokens;
        const size_t routes = t * kTopK;
        const size_t experts = p.ranks * p.local_experts;
        input = 0;
        weight = align16(t * 2 * 5376);
        counts = align16(weight + routes * sizeof(float));
        offsets = align16(counts + experts * sizeof(int));
        edges = kCompactRoutes ? align16(offsets + experts * sizeof(int)) : offsets;
#if MEGAMOE_VERIFY_ROWS == 512
        const size_t edge_bytes = use_peer_route_inbox(p) ? p.ranks * routes * sizeof(InboxPacket) :
#else
        const size_t edge_bytes = use_peer_route_inbox(p) ? p.ranks * routes * sizeof(uint16_t) :
#endif
                                  (kCompactRoutes ? routes : experts * routes) * sizeof(int);
        returned = align16(edges + edge_bytes);
        bank_bytes = align16(returned + routes * kHidden * sizeof(uint16_t));
        bytes = sizeof(PeerSignals) + 2 * bank_bytes;
    }

    __device__ uint8_t* bank(uint8_t* base, Counter epoch) const {
        return base + sizeof(PeerSignals) + (epoch & 1u) * bank_bytes;
    }
};

enum class Phase : int {
    DispatchBegin, DispatchEnd, Linear1Begin, Linear1End, Linear2Begin,
    Linear2End, ReturnsPublished, CombineBegin, CombineEnd, ConsumedPublished,
    DispatchPrepBegin, DispatchReuseWaitTicks,
    InputCopyBegin, InputCopyIssued, RoutePackBegin, RoutePackEnd,
    InputPublished, PeersReady, FirstTileReady,
    L2TailTaskEnd, L2TailReadyTicks, L2TailSupplyTicks, L2TailMmaTicks,
    RemoteRowsPulled, RemoteRowsReused,
    CombineOwnerChecks, CombineOwnerBlocked, CombineOwnerWaitTicks,
    CombineOwnerLongestWait, CombineOwnerLongestRank,
    RemoteCacheTiles, RemoteCacheWaitTicks,
    LastTileReady, L2WritesDone, CombineWaitBegin,
    SharedBegin, SharedEnd,
    Count
};

struct WorkLayout {
    size_t peer_ranges, ring, activation, hidden, route_weight, sources;
    size_t cache_flags, cached_input, activation_rows;
    size_t tile_metadata, trace, shadow, bytes;

#if defined(MEGAMOE_SHARED_LAYOUT) && MEGAMOE_SHARED_LAYOUT
    __host__ __device__ WorkLayout() = default;
#endif

    __host__ __device__ explicit WorkLayout(const Problem& p) {
        const size_t rows = size_t(p.ring_slots) * kPoolBlockM;
        // At most floor(all_edges / BLOCK_M) full blocks plus one partial
        // block per local expert. Source metadata lives past L1 ring release.
        const size_t pool_blocks = p.ranks * p.max_tokens * kTopK / kPoolBlockM + p.local_experts;
        const size_t pool_rows = pool_blocks * kPoolBlockM;
        peer_ranges = align16(sizeof(Control));
        ring = kCachePeerRanges ? align16(peer_ranges + p.local_experts * p.ranks * sizeof(PeerRange)) : peer_ranges;
        activation = align16(ring + p.ring_slots * sizeof(RingState));
        static_assert(kPoolBlockM==64 && kHidden==5120 && kIntermediate==2304);
        hidden = align16(activation + rows * (kHidden/128) * 132);
        const size_t routed_end=hidden + rows * (kIntermediate/128) * 132;
        const size_t shared_offset=(routed_end+255)&~size_t(255);
        route_weight = align16(shared_offset + size_t(p.max_tokens)*(5120+640+10240));
        sources = align16(route_weight + rows * sizeof(float));
        bytes = align16(sources + pool_rows * sizeof(SourceKey));
        tile_metadata = 0;
#if MEGAMOE_TILE_METADATA
        tile_metadata = bytes;
        bytes = align16(tile_metadata + pool_blocks * sizeof(TileMetadata));
#endif
        cache_flags = cached_input = activation_rows = 0;
#if MEGAMOE_DEDUP_REMOTE_PULL
        const size_t cache_rows = size_t(p.ranks) * p.max_tokens;
        cache_flags = bytes;
        cached_input = align16(cache_flags + cache_rows * sizeof(Counter));
        activation_rows = align16(cached_input + cache_rows * kHidden * sizeof(uint16_t));
        bytes = align16(activation_rows + rows * sizeof(const uint16_t*));
#endif
        trace = 0;
#if MEGAMOE_TRACE_PHASES
        trace = bytes;
        bytes += kMaxCtas * static_cast<int>(Phase::Count) * sizeof(uint64_t);
#endif
        shadow = 0;
#if MEGAMOE_RETURN_SHADOW
        shadow = bytes;
        bytes += pool_rows * kHidden * sizeof(uint16_t);
#endif
    }
};
} // namespace megamoe
