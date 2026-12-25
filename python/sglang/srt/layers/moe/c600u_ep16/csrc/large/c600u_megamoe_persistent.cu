#include <type_traits>
#ifndef MEGAMOE_TRACE_BOUNDARIES_ONLY
#define MEGAMOE_TRACE_BOUNDARIES_ONLY 0
#endif
#include "c600u_megamoe_schedule.cuh"
#include <cmath>
#include "c600u_swiglu.cuh"
#define MEGAMOE_PROJECTION_TRACE (MEGAMOE_TRACE_PHASES && !MEGAMOE_TRACE_BOUNDARIES_ONLY)
#include "c600u_fp4_pair.cuh"

#ifndef MEGAMOE_EP16_M48_PROFILE
#define MEGAMOE_EP16_M48_PROFILE 0
#endif

#ifndef MEGAMOE_ROUTE_WEIGHT_IN_COMBINE
#define MEGAMOE_ROUTE_WEIGHT_IN_COMBINE 0
#endif

#ifndef MEGAMOE_VECTOR_COMBINE
#define MEGAMOE_VECTOR_COMBINE 0
#endif

#ifndef MEGAMOE_PACKED_COLUMN_SCALES
#define MEGAMOE_PACKED_COLUMN_SCALES 0
#endif

#ifndef MEGAMOE_VECTOR_PACKED_DOWN_SCALES
#define MEGAMOE_VECTOR_PACKED_DOWN_SCALES 0
#endif

#ifndef MEGAMOE_LONG_VECTOR_SCALES
#define MEGAMOE_LONG_VECTOR_SCALES 0
#endif

#ifndef MEGAMOE_LONG_N256_A64
#define MEGAMOE_LONG_N256_A64 0
#endif
#ifndef MEGAMOE_LONG_STATIC_STAGES
#define MEGAMOE_LONG_STATIC_STAGES 0
#endif
#ifndef MEGAMOE_UNIFORM_LONG_TASK
#define MEGAMOE_UNIFORM_LONG_TASK 0
#endif
#ifndef MEGAMOE_SHARED_LAYOUT
#define MEGAMOE_SHARED_LAYOUT 0
#endif

static_assert(!(MEGAMOE_LONG_VECTOR_SCALES && MEGAMOE_PACKED_COLUMN_SCALES));

// The same CPU-packed scale allocation is shared by M16 verify and M32 prefill.
// W13 words contain G0/G1/U0/U1; W2 words contain four consecutive N64 fragments.
#if MEGAMOE_PACKED_COLUMN_SCALES
static_assert(MEGAMOE_STAGE_MAJOR_WEIGHTS &&
              ((MEGAMOE_BLOCK_M32 && MEGAMOE_L2_N192) ||
               (MEGAMOE_EP16_M48_PROFILE && MEGAMOE_BLOCK_M48 && MEGAMOE_L2_N128)));
#endif

#ifndef MEGAMOE_M64_TAIL48
#define MEGAMOE_M64_TAIL48 0
#endif

static_assert(!MEGAMOE_M64_TAIL48 || MEGAMOE_BLOCK_M64);

#ifndef MEGAMOE_STAGE_MAJOR_WEIGHTS
#define MEGAMOE_STAGE_MAJOR_WEIGHTS 0
#endif

#ifndef MEGAMOE_WAVE_PULL
#define MEGAMOE_WAVE_PULL 0
#endif

#if MEGAMOE_MCTLASS_SHARED
#ifndef MEGAMOE_MCTLASS_SEGMENTED
#define MEGAMOE_MCTLASS_SEGMENTED 0
#endif
#include "c600u_shared_expert_compute.cuh"
#endif


namespace megamoe {
__device__ __forceinline__ Words routed_fp8_expand(uint32_t packed, uint16_t exponent) {
    const auto expanded = __builtin_mxc_cvt_pk8_f4tof8_scale_lo(packed, exponent);
    static_assert(sizeof(expanded) == sizeof(Words));
    Words fragment;
    __builtin_memcpy(&fragment, &expanded, sizeof(fragment));
    return fragment;
}

__device__ __forceinline__ Words decode_two_scales(uint32_t packed,unsigned exponents,bool high){
    const auto bytes=high?__builtin_mxc_cvt_pk8_f4tof8_scale_hi(packed,uint16_t(exponents)):
                          __builtin_mxc_cvt_pk8_f4tof8_scale_lo(packed,uint16_t(exponents));
    Words value;
    __builtin_memcpy(&value,&bytes,sizeof(value));
    return value;
}
__global__ void verify_two_scale_bytes(uint32_t* bad){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned packed=0x76543210u+i*0x9e3779b9u;
    unsigned lo=117+(i%11),hi=117+((i/11)%11);
    unsigned both=(lo+4)|((hi+4)<<8);
    Words a=decode_two_scales(packed,both,false),b=decode_two_scales(packed,both,true);
    Words c=routed_fp8_expand(packed,lo+4),d=routed_fp8_expand(packed,hi+4);
    if(a[0]!=c[0] || a[1]!=c[1] || b[0]!=d[0] || b[1]!=d[1])atomicAdd(bad,1u);
}
extern "C" int test_native_scale_bytes(uint32_t* bad,mcStream_t stream){
    void* args[]={&bad};
    return int(mcLaunchKernel((const void*)verify_two_scale_bytes,dim3(64),dim3(256),args,0,stream));
}
// Weight scale lookup from a shared-memory exponent (from c600u_routed_fp8_w13.cuh).
__device__ __forceinline__ float routed_fp8_weight_scale(int exponent) {
    const uint32_t bits = exponent == 0 ? 0x00400000u :
                          exponent == 255 ? 0x7fc00000u : uint32_t(exponent) << 23;
    float scale;
    __builtin_memcpy(&scale, &bits, sizeof(scale));
    return scale;
}

// Routed FP8 quantization constants (from c600u_routed_fp8_w13.cuh).
constexpr int kRoutedFp8ScaleK = 128;
constexpr int kRoutedFp8ValuesPerLane = 8;
constexpr int kRoutedFp8GroupLanes = kRoutedFp8ScaleK / kRoutedFp8ValuesPerLane;

// Activation quantization for routed FP8 (from c600u_routed_fp8_w13.cuh).
template <int K, bool FragmentOrder=false>
__device__ __forceinline__ void quantize_routed_fp8_group(
    const uint16_t* source_row, uint8_t* output_row, int group, int lane, int row) {
    static_assert(K % kRoutedFp8ScaleK == 0);
    const int column = group * kRoutedFp8ScaleK + lane * kRoutedFp8ValuesPerLane;
    using Bf16Vector = __NATIVE_VECTOR__(kRoutedFp8ValuesPerLane, __bf16);
    static_assert(sizeof(Bf16Vector) == sizeof(Vector128));
    const Vector128 bits = __builtin_nontemporal_load(reinterpret_cast<const Vector128*>(source_row + column));
    Bf16Vector input;
    __builtin_memcpy(&input, &bits, sizeof(input));
    float values[kRoutedFp8ValuesPerLane];
    float amax = 1e-10f;
    #pragma unroll
    for (int i = 0; i < kRoutedFp8ValuesPerLane; ++i) {
        values[i] = float(input[i]);
        amax = fmaxf(amax, fabsf(values[i]));
    }
    const auto active = __activemask();
    #pragma unroll
    for (int bit = 1; bit < kRoutedFp8GroupLanes; bit *= 2)
        amax = fmaxf(amax, __shfl_xor_sync(active, amax, bit, kRoutedFp8GroupLanes));
    const float multiplier = __fdividef(448.f, amax);
    uint64_t encoded = 0;
    #pragma unroll
    for (int i = 0; i < kRoutedFp8ValuesPerLane; i += 2) {
        const auto pair = __maca_cvt_float2_to_fp8x2(
            make_float2(fminf(values[i] * multiplier, 448.f), fminf(values[i + 1] * multiplier, 448.f)),
            __MACA_SATFINITE, __MACA_E4M3);
        encoded |= uint64_t(pair) << (i * 8);
    }
    if constexpr (FragmentOrder) {

        const int fragment_lane = (lane % 4) * kTileM + row;
        const size_t offset = (group * kWaveSize + fragment_lane) * 32 + (lane / 4) * 8;
        __builtin_memcpy(output_row + offset, &encoded, sizeof(encoded));
        if (lane == 0)
            reinterpret_cast<float*>(output_row + kTileM * K)[group * kTileM + row] = amax * (1.f / 448.f);
    } else {
        __builtin_memcpy(output_row + column, &encoded, sizeof(encoded));
        if (lane == 0)
            reinterpret_cast<float*>(output_row + K)[group] = amax * (1.f / 448.f);
    }
}


#if MEGAMOE_MCTLASS_SHARED
#include "c600u_shared_expert_protocol.cuh"
#include "c600u_shared_expert_integration.cuh"
#include "c600u_mctlass_shared_integration.cuh"
static_assert(kSharedExperts == 1 && kMctlassRowBlocks == 6 &&
              (kPoolBlockM == 48 || kPoolBlockM == 64) &&
              MEGAMOE_MCTLASS_COMBINE_HELP && !MEGAMOE_MCTLASS_SEGMENTED);

__device__ __forceinline__ int routed_ctas() {
    return gridDim.x - kMctlassSharedCtas;
}
#endif
#if MEGAMOE_DEDUP_REMOTE_PULL
static_assert(kCompactRoutes && MEGAMOE_WAVE_PULL && MEGAMOE_GATEUP_PAIR);
enum class CacheRow : Counter { Direct, Fill, Reuse };
constexpr Counter kCacheClaimed = 1;
constexpr Counter kCacheReady = 2;

__device__ __forceinline__ int cache_index(const Problem& p, SourceKey key) {
    return key.rank * p.max_tokens + key.edge / kTopK;
}
#endif
#if MEGAMOE_SHARED_POINTERS
static_assert(MEGAMOE_SHARED_LAYOUT);
struct SharedBufferPointers {
    RingState* ring;
    uint16_t* activation;
    uint16_t* hidden;
    float* weight;
    SourceKey* source;
};
#endif

struct Buffers {
    const int64_t* placement=nullptr;
    int live_rows;
    float expert_route_scale = 1.f;
    const KernelArgs& args;
#if MEGAMOE_SHARED_LAYOUT
    const volatile PeerLayout& peer;
    const volatile WorkLayout& work;
#else
    const PeerLayout peer;
    const WorkLayout work;
#endif
    Control& control;
#if MEGAMOE_SHARED_POINTERS
    RingState* const volatile& ring;
    uint16_t* const volatile& activation;
    uint16_t* const volatile& hidden;
    float* const volatile& weight;
    SourceKey* const volatile& source;
#else
    RingState* ring;
    uint16_t* activation;
    uint16_t* hidden;
    float* weight;
    SourceKey* source;
#endif

#if MEGAMOE_SHARED_LAYOUT
    __device__ Buffers(const KernelArgs& a, const PeerLayout& p, const WorkLayout& w
#if MEGAMOE_SHARED_POINTERS
        , const SharedBufferPointers& pointers
#endif
    )
        : args(a), peer(p), work(w),
#else
    __device__ explicit Buffers(const KernelArgs& a)
        : args(a), peer(a.shape), work(a.shape),
#endif
          control(*reinterpret_cast<Control*>(a.work)),
#if MEGAMOE_SHARED_POINTERS
          ring(pointers.ring), activation(pointers.activation), hidden(pointers.hidden),
          weight(pointers.weight), source(pointers.source) {}
#else
          ring(reinterpret_cast<RingState*>(a.work + work.ring)),
          activation(reinterpret_cast<uint16_t*>(a.work + work.activation)),
          hidden(reinterpret_cast<uint16_t*>(a.work + work.hidden)),
          weight(reinterpret_cast<float*>(a.work + work.route_weight)),
          source(reinterpret_cast<SourceKey*>(a.work + work.sources)) {}
#endif

    __device__ PeerSignals& signal(int rank) const {
        return *reinterpret_cast<PeerSignals*>(args.peers[rank]);
    }
    __device__ uint8_t* bank(int rank, Counter epoch) const {
#if MEGAMOE_SHARED_LAYOUT
        return args.peers[rank] + sizeof(PeerSignals) + (epoch & 1u) * peer.bank_bytes;
#else
        return peer.bank(args.peers[rank], epoch);
#endif
    }
#if MEGAMOE_TILE_METADATA
    __device__ TileMetadata* metadata() const {
        return reinterpret_cast<TileMetadata*>(args.work + work.tile_metadata);
    }
#endif
};

__device__ __forceinline__ volatile uint64_t* trace_row(const Buffers& b) {
    return reinterpret_cast<uint64_t*>(b.args.work + b.work.trace)
        + blockIdx.x * static_cast<int>(Phase::Count);
}

__device__ __forceinline__ void reset_trace(const Buffers& b) {
#if MEGAMOE_TRACE_PHASES
    if (threadIdx.x == 0)
        for (int i = 0; i < static_cast<int>(Phase::Count); ++i)
            trace_row(b)[i] = 0;
#endif
}

template <Phase P, bool First = false>
__device__ __forceinline__ void mark(const Buffers& b) {
#if MEGAMOE_TRACE_PHASES
    if (threadIdx.x == 0) {
        auto& slot = trace_row(b)[static_cast<int>(P)];
        if (!First || !slot)
            slot = __builtin_mxc_get_realtime();
    }
#endif
}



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

#if DS41_EP16_MX_RELAY
// For each owner, slot (e & 1) is reused only after consume(e-2).
// Old notifications are <= e-1. The active slot holds e for normal traffic
// and e+1 for a producer using an MX companion for same-switch peers.
// Every sender has finished all writes before publishing an epoch.
static_assert(kMaxRanks >= 2 * 16);
static_assert(MEGAMOE_PARALLEL_INPUT_COPY == 1 && MEGAMOE_DEDUP_REMOTE_PULL == 0);
__device__ __forceinline__ bool mx_busy(int blocks, int rows, Counter epoch) {
    // Each card has 24 experts. Use the number of allocated 64-row blocks,
    // already known to every local worker. Do not depend on valid rows
    // observed at another rank or on a host-side load readback.
    const int want = 20 + (rows + 4) / 8;
    // The unmodified entry point rejects wrap to epoch zero.
    return blocks >= want && epoch != ~0u;
}
#endif

__device__ void finish_exchange(const Buffers& b, Counter epoch, const Poll& poll, int& ok) {
    const auto& p = b.args.shape;
    auto& c = b.control;
#if MEGAMOE_MCTLASS_SHARED && !MEGAMOE_MCTLASS_COMBINE_HELP
    const int workers = m16_combine_ctas() - kDispatchCtas;
#else
    const int workers = gridDim.x - 1;
#endif
#if MEGAMOE_MCTLASS_SHARED && !MEGAMOE_MCTLASS_SEGMENTED
    if (!block_wait(&c.workers_returned, gridDim.x - 1, poll, Failure::LocalReturned, ok))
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
#if DS41_EP16_MX_RELAY
    if (threadIdx.x < p.ranks) {
        const int index = p.rank + 16 * int(epoch & 1u);
        const Counter via = mx_busy(c.pool_blocks, p.tokens, epoch);
        store_release(b.signal(threadIdx.x).returned + index, epoch + via);
    }
#else
    if (threadIdx.x < p.ranks)
        store_release(&b.signal(threadIdx.x).returned[p.rank], epoch);
#endif
    mark<Phase::ReturnsPublished>(b);
    if (!block_wait(&c.workers_combined, workers, poll, Failure::LocalCombined, ok) ||
        !block_ok(threadIdx.x != 0 || load_acquire(&c.error) == 0, ok))
        return;
    if (threadIdx.x < p.ranks)
        store_release(&b.signal(threadIdx.x).consumed[p.rank], epoch);
    mark<Phase::ConsumedPublished>(b);
}


// This protocol is selected from the common EP capacity, independently of local tokens.
__device__ __forceinline__ bool sparse_owner_inbox(const Problem& p) {
    return MEGAMOE_TILE_METADATA && use_peer_route_inbox(p) && p.ranks == 16 &&
#if MEGAMOE_VERIFY_ROWS == 512
           p.local_experts == 24 && p.max_tokens <= 512;
#else
           p.local_experts == 24 && p.max_tokens * kTopK < 2048;
#endif
}
__device__ __forceinline__ bool publish_input(const Buffers& b, Counter epoch, const Poll& poll,
                                              int& ok, int* expert_counts) {
    const auto& a = b.args;
    const auto& p = a.shape;
    auto* bank = b.bank(p.rank, epoch);
#if MEGAMOE_PARALLEL_INPUT_COPY
    if (threadIdx.x == 0) {
        b.control.input_copies_done = 0;
        store_release(&b.control.input_copy_epoch, epoch);
    }
#else
    copy_input(b, epoch, 0, 1);
#endif

    mark<Phase::RoutePackBegin>(b);
    const int num_routes = b.live_rows * kTopK;
    const int max_routes = p.max_tokens * kTopK;
    const int num_experts = p.ranks * p.local_experts;
    auto* weights = reinterpret_cast<float*>(bank + b.peer.weight);
    auto* counts = reinterpret_cast<int*>(bank + b.peer.counts);
    auto* edges = reinterpret_cast<int*>(bank + b.peer.edges);
    if (sparse_owner_inbox(p)) {
        if (threadIdx.x < 16) expert_counts[threadIdx.x] = 0;
        __syncthreads();
        for (int edge = threadIdx.x; edge < num_routes; edge += blockDim.x) {
            const auto logical=a.experts[edge];
            const auto expert=logical==-1?-1:(unsigned(logical)<384?b.placement[logical]:-2);

            if (expert == -1) continue;
            if (expert < 0 || expert >= num_experts) {
                atomicCAS(&b.control.error, 0u, static_cast<Counter>(Failure::BadRoute));
                continue;
            }
            const int dst = int(expert) / 24;
            const int slot = atomicAdd(expert_counts + dst, 1);
#if MEGAMOE_VERIFY_ROWS == 512
            auto* received = reinterpret_cast<InboxPacket*>(b.bank(dst, epoch) + b.peer.edges);
            __builtin_nontemporal_store(InboxPacket(((int(expert) % 24) << kInboxEdgeBits) | edge),
#else
            auto* received = reinterpret_cast<uint16_t*>(b.bank(dst, epoch) + b.peer.edges);
            __builtin_nontemporal_store(uint16_t(((int(expert) % 24) << 11) | edge),
#endif
                                        received + p.rank * max_routes + slot);
        }
        __syncthreads();
        if (threadIdx.x < 16) {
            auto* received_counts = reinterpret_cast<int*>(b.bank(threadIdx.x, epoch) + b.peer.counts);
            __builtin_nontemporal_store(expert_counts[threadIdx.x], received_counts + p.rank);
        }
    } else {
    if constexpr (kCompactRoutes) {
        for (int expert = threadIdx.x; expert < num_experts; expert += blockDim.x)
            expert_counts[expert] = 0;
        __syncthreads();
    }
    auto count_route = [&](int route, int64_t expert) {
        if (expert < -1 || expert >= num_experts)
            atomicCAS(&b.control.error, 0u, static_cast<Counter>(Failure::BadRoute));
        weights[route] = a.routing_weight[route];
        if constexpr (kCompactRoutes)
            if (expert >= 0 && expert < num_experts)
                atomicAdd(expert_counts + expert, 1);
    };
#if MEGAMOE_DEDUP_REMOTE_PULL
    auto* repeated_destinations = expert_counts + num_experts;
    for (int token = threadIdx.x; token < b.live_rows; token += blockDim.x) {
        unsigned seen = 0, repeated = 0;
        #pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            const int route = token * kTopK + k;
            const auto expert = a.experts[route];
            count_route(route, expert);
            if (expert >= 0 && expert < num_experts) {
                const unsigned owner = 1u << (static_cast<int>(expert) / kDedupLocalExperts);
                repeated |= seen & owner;
                seen |= owner;
            }
        }
        repeated_destinations[token] = repeated & ~(1u << p.rank);
    }
#else
    for (int route = threadIdx.x; route < num_routes; route += blockDim.x)
        count_route(route, a.experts[route]);
#endif

    if constexpr (kCompactRoutes) {
        const bool inbox = use_peer_route_inbox(p);
        auto* offsets = inbox ? expert_counts + num_experts : reinterpret_cast<int*>(bank + b.peer.offsets);
        __syncthreads();
        const int owner_lane = threadIdx.x;
        const int first = owner_lane * p.local_experts;
        int offset = 0;
        if (!inbox) {
            if (owner_lane < p.ranks) {
                int total = 0;
                for (int e = 0; e < p.local_experts; ++e)
                    total += expert_counts[first + e];
                offsets[first] = total;
            }
            __syncthreads();
            if (owner_lane < p.ranks)
                for (int owner = 0; owner < owner_lane; ++owner)
                    offset += offsets[owner * p.local_experts];
            __syncthreads();
        }
        if (owner_lane < p.ranks) {
            for (int e = 0; e < p.local_experts; ++e) {
                const int count = expert_counts[first + e];
                offsets[first + e] = offset;
                offset += count;
                expert_counts[first + e] = 0;
            }
        }
        __syncthreads();
        for (int route = threadIdx.x; route < num_routes; route += blockDim.x) {
            const auto expert = a.experts[route];
            if (expert >= 0 && expert < num_experts) {
                const int slot = atomicAdd(expert_counts + expert, 1);
                int encoded = route;
#if MEGAMOE_DEDUP_REMOTE_PULL
                const unsigned owner = 1u << (static_cast<int>(expert) / kDedupLocalExperts);
                if (repeated_destinations[route / kTopK] & owner)
                    encoded |= kRepeatedRemoteEdge;
#endif
                if (inbox) {
                    const int owner = int(expert) / p.local_experts;
                    auto* inbox_edges = reinterpret_cast<uint16_t*>(b.bank(owner, epoch) + b.peer.edges);
                    __builtin_nontemporal_store(uint16_t(route),
                        inbox_edges + p.rank * max_routes + offsets[expert] + slot);
                } else {
                    edges[offsets[expert] + slot] = encoded;
                }
            }
        }
        __syncthreads();
        for (int expert = threadIdx.x; expert < num_experts; expert += blockDim.x) {
            if (inbox) {
                const int owner = expert / p.local_experts;
                const int slot = p.rank * p.local_experts + (expert - owner * p.local_experts);
                auto* inbox_bank = b.bank(owner, epoch);
                __builtin_nontemporal_store(expert_counts[expert], reinterpret_cast<int*>(inbox_bank + b.peer.counts) + slot);
                __builtin_nontemporal_store(offsets[expert], reinterpret_cast<int*>(inbox_bank + b.peer.offsets) + slot);
            } else {
                counts[expert] = expert_counts[expert];
            }
        }
    } else {
        for (int expert = threadIdx.x; expert < num_experts; expert += blockDim.x) {
            int count = 0;
            for (int route = 0; route < num_routes; ++route)
                if (a.experts[route] == expert)
                    edges[expert * max_routes + count++] = route;
            counts[expert] = count;
        }
    }
    }
    finish_writes();
    mark<Phase::RoutePackEnd>(b);
    static_assert(kMaxRanks>=32);
    if(p.ranks!=16)return false;
    if(threadIdx.x<16)
        store_release(&b.signal(threadIdx.x).input[p.rank+16],epoch);
    __syncthreads();
    return true;
}

__device__ int expert_count(const Buffers& b, int local_expert, Counter epoch) {
    const auto& p = b.args.shape;
    const int expert = p.rank * p.local_experts + local_expert;
    const int max_routes = p.max_tokens * kTopK;
    const bool inbox = use_peer_route_inbox(p);
    int count = 0;
    for (int rank = 0; rank < p.ranks; ++rank) {
        const auto* bank = b.bank(inbox ? p.rank : rank, epoch);
        const int slot = inbox ? rank * p.local_experts + local_expert : expert;
        int rows = reinterpret_cast<const int*>(bank + b.peer.counts)[slot];
        const int begin = kCompactRoutes && rows
            ? reinterpret_cast<const int*>(bank + b.peer.offsets)[slot] : expert * max_routes;
        if (rows < 0 || rows > max_routes || (kCompactRoutes && rows && (begin < 0 || begin > max_routes - rows))) {
            atomicCAS(&b.control.error, 0u, static_cast<Counter>(Failure::BadSource));
            rows = 0;
        }
        count += rows;
        if constexpr (kCachePeerRanges) {
            auto* ranges = reinterpret_cast<PeerRange*>(b.args.work + b.work.peer_ranges) + local_expert * p.ranks;
            ranges[rank] = {count, begin};
        }
    }
    return count;
}

__device__ SourceKey locate_source(const Buffers& b, int local_expert, int row, Counter epoch) {
    const auto& p = b.args.shape;
    if constexpr (kCachePeerRanges) {
        const auto* ranges = reinterpret_cast<const PeerRange*>(b.args.work + b.work.peer_ranges) + local_expert * p.ranks;
        const int rank = peer_for_row(ranges, p.ranks, row);
        if (rank == p.ranks)
            return {-1, -1};
        const int previous = rank ? ranges[rank - 1].row_end : 0;
        if (use_peer_route_inbox(p)) {
            const auto* edges = reinterpret_cast<const uint16_t*>(b.bank(p.rank, epoch) + b.peer.edges);
            const int source_stride = p.max_tokens * kTopK;
            return {rank, edges[rank * source_stride + ranges[rank].edge_begin + row - previous]};
        }
        const auto* edges = reinterpret_cast<const int*>(b.bank(rank, epoch) + b.peer.edges);
        return {rank, edges[ranges[rank].edge_begin + row - previous]};
    }
    const int expert = p.rank * p.local_experts + local_expert;
    const int stride = p.max_tokens * kTopK;
    if (use_peer_route_inbox(p)) {
        const auto* bank = b.bank(p.rank, epoch);
        const auto* counts = reinterpret_cast<const int*>(bank + b.peer.counts);
        const auto* offsets = reinterpret_cast<const int*>(bank + b.peer.offsets);
        const auto* edges = reinterpret_cast<const uint16_t*>(bank + b.peer.edges);
        for (int rank = 0; rank < p.ranks; ++rank) {
            const int slot = rank * p.local_experts + local_expert;
            const int count = counts[slot];
            if (row < count)
                return {rank, edges[rank * stride + offsets[slot] + row]};
            row -= count;
        }
        return {-1, -1};
    }
    for (int rank = 0; rank < p.ranks; ++rank) {
        const auto* bank = b.bank(rank, epoch);
        const int count = reinterpret_cast<const int*>(bank + b.peer.counts)[expert];
        if (row < count) {
            const auto* edges = reinterpret_cast<const int*>(bank + b.peer.edges);
            const int begin = kCompactRoutes ? reinterpret_cast<const int*>(bank + b.peer.offsets)[expert] : expert * stride;
            return {rank, edges[begin + row]};
        }
        row -= count;
    }
    return {-1, -1};
}

#if MEGAMOE_EP16_M48_PROFILE && MEGAMOE_MCTLASS_SHARED
__host__ __device__ constexpr bool bounded_m48_shape(const Problem& shape) {
#if MEGAMOE_VERIFY_ROWS == 512
    return kPoolBlockM == 64 && shape.ranks == 16 && shape.max_tokens <= 512
#else
    return kPoolBlockM == 64 && shape.ranks == 16 && shape.max_tokens <= 192
#endif
        && shape.ring_slots >= kDispatchCtas;
}
#endif

__device__ __forceinline__ bool prepare_dispatch(const Buffers& b, Counter epoch, const Poll& poll, int& ok, int* expert_counts, int full_grid) {
    const auto& p = b.args.shape;
    auto& c = b.control;
    auto& local = b.signal(p.rank);
    mark<Phase::DispatchPrepBegin>(b);
#if DS41_EP16_MX_RELAY
    // Both input banks are in use each call. Require every peer to have
    // finished the previous call before any rank can reuse its input slots.
    constexpr Counter reuse_distance = 1;
#else
    constexpr Counter reuse_distance = 2;
#endif
    if (epoch > reuse_distance && !await_peers(local.consumed, epoch - reuse_distance,
                                               poll, Failure::InputReuse, p.ranks, ok))
        return false;
    if (!publish_input(b, epoch, poll, ok, expert_counts) ||
        !await_peers(local.input+16, epoch, poll, Failure::InputReady, p.ranks, ok))
        return false;
    mark<Phase::PeersReady>(b);

    for (int slot = threadIdx.x; slot < p.ring_slots; slot += blockDim.x)
        b.ring[slot] = {};
#if MEGAMOE_DEDUP_REMOTE_PULL
    auto* cache = reinterpret_cast<Counter*>(b.args.work + b.work.cache_flags);
    for (int index = threadIdx.x; index < p.ranks * p.max_tokens; index += blockDim.x)
        cache[index] = 0;
#endif
    const bool sparse = sparse_owner_inbox(p);
    const int src_rank = threadIdx.x % 16;
    const int sender_lane = threadIdx.x / 16;
    const int stride = p.max_tokens * kTopK;
    const auto* inbox = b.bank(p.rank, epoch);
#if MEGAMOE_VERIFY_ROWS == 512
    const auto* packed_edges = reinterpret_cast<const InboxPacket*>(inbox + b.peer.edges);
#else
    const auto* packed_edges = reinterpret_cast<const uint16_t*>(inbox + b.peer.edges);
#endif
    int received = 0;
    if (sparse) {
        if (threadIdx.x < 24) expert_counts[threadIdx.x] = 0;
        received = reinterpret_cast<const int*>(inbox + b.peer.counts)[src_rank];
        if (unsigned(received) > unsigned(stride)) {
            atomicCAS(&c.error, 0u, static_cast<Counter>(Failure::BadSource));
            received = 0;
        }
        __syncthreads();
        for (int j = sender_lane; j < received; j += blockDim.x / 16) {
            const int packet = packed_edges[src_rank * stride + j];
#if MEGAMOE_VERIFY_ROWS == 512
            if ((packet >> kInboxEdgeBits) >= 24 || (packet & kInboxEdgeMask) >= unsigned(stride))
                atomicCAS(&c.error, 0u, static_cast<Counter>(Failure::BadSource));
            else atomicAdd(expert_counts + (packet >> kInboxEdgeBits), 1);
#else
            if ((packet >> 11) >= 24 || (packet & 2047) >= stride)
                atomicCAS(&c.error, 0u, static_cast<Counter>(Failure::BadSource));
            else atomicAdd(expert_counts + (packet >> 11), 1);
#endif
        }
        __syncthreads();
        if (threadIdx.x < 24) {
            const int expert = int(threadIdx.x);
            const int own = expert_counts[expert];
            int position = 0, begin = 0;
            auto order_key=[](int n,int e){ return n*32+e; };
            for (int peer = 0; peer < 24; ++peer) {
                const int other = expert_counts[peer];
                bool precedes=order_key(other,peer)<order_key(own,expert);
                position += precedes;
                begin += precedes ? ceil_div(other,kPoolBlockM) : 0;
            }
            expert_counts[48 + expert] = position;
            c.expert_offsets[position]=begin;
            static_assert(kMaxLocalExperts>=25);
            const unsigned short_groups=__popcll(__ballot_sync(__activemask(),own>0 && own<=32));
            if(!threadIdx.x)c.expert_offsets[25]=short_groups;

            expert_counts[72+expert]=begin;
            if(position==23)expert_counts[96]=begin+ceil_div(own,kPoolBlockM);
            expert_counts[24 + threadIdx.x] = 0;
        }
    } else if (threadIdx.x < p.local_experts) {
        const int count = expert_count(b, threadIdx.x, epoch);
        c.expert_offsets[threadIdx.x + 1] = count;
#if MEGAMOE_TILE_METADATA
        expert_counts[threadIdx.x] = count;
#endif
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int blocks=sparse?expert_counts[96]:0;
        if(!sparse)for(int expert=0;expert<p.local_experts;++expert){
            int rows=c.expert_offsets[expert+1];
            c.expert_offsets[expert]=blocks;
            blocks+=ceil_div(rows,kPoolBlockM);
        }
        c.expert_offsets[p.local_experts] = blocks;
        if(!sparse)c.expert_offsets[25]=0;
        c.pool_blocks = blocks;
        c.linear1 = c.linear2 = c.workers_returned = c.workers_combined = 0;
        bool exceeds_capacity = live_ring_blocks(blocks, full_grid - kDispatchCtas) > p.ring_slots;
#if MEGAMOE_EP16_M48_PROFILE && MEGAMOE_MCTLASS_SHARED
        if (bounded_m48_shape(p))
            exceeds_capacity = false;
#endif
#if MEGAMOE_TILE_METADATA
        const int max_blocks = p.ranks * p.max_tokens * kTopK / kPoolBlockM + p.local_experts;
        exceeds_capacity |= blocks > max_blocks;
#endif
        if (exceeds_capacity)
            atomicCAS(&c.error, 0u, static_cast<Counter>(Failure::RingCapacity));
    }
#if MEGAMOE_TILE_METADATA
    // Offsets are ready only after the controller's prefix pass. Keep
    // descriptors for the whole logical pool, independently of ring reuse.
    __syncthreads();
    if (threadIdx.x < p.local_experts && !__builtin_nontemporal_load(&c.error)) {
        const int expert = threadIdx.x;
        const int position = sparse ? expert_counts[48 + expert] : expert;
        const int first = c.expert_offsets[position];
        for (int block = first; block < c.expert_offsets[position + 1]; ++block) {
            const int left = expert_counts[expert] - (block - first) * kPoolBlockM;
            b.metadata()[block] = {expert, left < kPoolBlockM ? left : kPoolBlockM};
        }
    }
#endif
    if (sparse && !__builtin_nontemporal_load(&c.error)) {

        // Each packet gets one output slot in its own expert's row range.
        // The original source rank and edge are retained for the fixed-order combine.
        for(int j=sender_lane;j<received;j+=blockDim.x/16) {
            const unsigned packet=packed_edges[src_rank*stride+j];
#if MEGAMOE_VERIFY_ROWS == 512
            const int expert=packet >> kInboxEdgeBits;
            if (expert >= 24 || (packet & kInboxEdgeMask) >= unsigned(stride)) continue;
            const int first_slot=expert_counts[72+expert];
            const int ordinal=atomicAdd(expert_counts+24+expert,1);
            b.source[first_slot*kPoolBlockM+ordinal]={src_rank,int(packet & kInboxEdgeMask)};
#else
            const int expert=packet>>11;
            const int first_slot=expert_counts[72+expert];
            const int ordinal=atomicAdd(expert_counts+24+expert,1);
            b.source[first_slot*kPoolBlockM+ordinal]={src_rank,int(packet&2047)};
#endif
        }
    }
    finish_writes();
    if (threadIdx.x == 0)
        store_release(&c.started, epoch);
    __syncthreads();
    return block_ok(__builtin_nontemporal_load(&c.error) == 0, ok);
}

#if DS41_EP16_MX_RELAY
// S1 maps physical devices as 0 1 3 2 4 5 7 6 in each group of eight.
// Logical XOR 2, 5 and 6 are exactly the three same-switch pairs with no
// direct MXLink. XOR 1 selects the unique two-link peer. Keep ^8 unchanged.
__device__ __forceinline__ bool use_mx_peer(int a, int b) {
    const unsigned pair = unsigned(a ^ b);
    constexpr unsigned same_switch = (1u << 2) | (1u << 5) | (1u << 6);
    return pair < 16 && ((same_switch >> pair) & 1u);
}
#endif

constexpr int kDispatchPrefix = 0;
template<bool Short>
__device__ bool pull_activation(const Buffers& b, Counter epoch, const Poll& poll, int& ok, bool prefix = false) {
    const auto& p = b.args.shape;
    const auto& c = b.control;
    __shared__ SourceKey rows[kPoolBlockM];
    static_assert(MEGAMOE_WAVE_PULL && !MEGAMOE_DEDUP_REMOTE_PULL);
    static_assert(kTileThreads==256 && kWaveSize==64 && kHidden==5120);
    static_assert((kHidden/128)*(2048+64)+8 < 16*2*kHidden);


#if MEGAMOE_DEDUP_REMOTE_PULL
    __shared__ CacheRow cache_rows[kPoolBlockM];
    auto* cache_flags = reinterpret_cast<Counter*>(b.args.work + b.work.cache_flags);
    auto* cache_input = reinterpret_cast<Vector128*>(b.args.work + b.work.cached_input);
    auto** activation_rows = reinterpret_cast<const uint16_t**>(b.args.work + b.work.activation_rows);
#endif
    mark<Phase::DispatchBegin>(b);
    // Dense activation ring is filled in direct strides. Reused generations
    // are visited by the original dispatch CTAs in block index order.
    const int id=int(blockIdx.x);
    const int total=c.pool_blocks;
    const int bound=p.ring_slots;
    for(int segment=0;segment<2;++segment){
        if(segment && id>=int(kDispatchCtas))break;
        const int begin=segment ? bound+((id-(bound%int(kDispatchCtas))+int(kDispatchCtas))%int(kDispatchCtas)) : id;
        const int last=segment?total:min(total,bound);
#if MEGAMOE_VERIFY_ROWS == 32
        const int stride=segment?int(kDispatchCtas):(Short?12:12);
        int offset149=0;
        {
            if(total<=bound) {
                const int count149=c.expert_offsets[25];
                if(count149<total)offset149=min(count149,Short?7:6);
            }
        }
        for(int ticket149=begin;ticket149<last;ticket149+=stride){
            int block=ticket149;
            {
#elif MEGAMOE_VERIFY_ROWS == 64
        const int stride=segment?int(kDispatchCtas):(Short?8:4);
        int offset149=0;
        {
            if(total<=bound) {
                const int count149=c.expert_offsets[25];
                if(count149<total)offset149=min(count149,Short?7:6);
            }
        }
        for(int ticket149=begin;ticket149<last;ticket149+=stride){
            int block=ticket149;
            {
#else
        const int stride=segment?int(kDispatchCtas):(Short?8:4);
        int offset149=0;
        if constexpr(Short) {
            if(total<=bound) {
                const int count149=c.expert_offsets[25];
                if(count149<total)offset149=min(count149,7);
            }
        }
        for(int ticket149=begin;ticket149<last;ticket149+=stride){
            int block=ticket149;
            if constexpr(Short) {
#endif
                block+=offset149;
                if(block>=total)block-=total;
            }
            const int slot = block % p.ring_slots;
            const int generation = block / p.ring_slots;
#if MEGAMOE_TRACE_PHASES && !MEGAMOE_TRACE_BOUNDARIES_ONLY
            const bool trace_reuse = threadIdx.x == 0 && generation != 0;
            const uint64_t reuse_begin = trace_reuse ? __builtin_mxc_get_realtime() : 0;
#endif
            if (generation && !block_wait(&b.ring[slot].l1_empty, generation * kLinear1Tiles, poll, Failure::L1Reuse, ok))
                return false;
#if MEGAMOE_TRACE_PHASES && !MEGAMOE_TRACE_BOUNDARIES_ONLY
            if (trace_reuse) {
                auto& ticks = trace_row(b)[static_cast<int>(Phase::DispatchReuseWaitTicks)];
                ticks = ticks + (__builtin_mxc_get_realtime() - reuse_begin);
            }
#endif
#if MEGAMOE_DEDUP_REMOTE_PULL
            CacheRow mode = CacheRow::Direct;
#endif
            bool failed=false;
            if (threadIdx.x < kPoolBlockM) {
                int expert=0;
                if(!sparse_owner_inbox(p)){
                    while(expert+1<p.local_experts && block>=c.expert_offsets[expert+1])++expert;
                }
                const int row = (block - c.expert_offsets[expert]) * kPoolBlockM + threadIdx.x;
                auto key = sparse_owner_inbox(p) ? (int(threadIdx.x) < b.metadata()[block].rows
                    ? b.source[block * kPoolBlockM + threadIdx.x] : SourceKey{-1,-1})
                    : locate_source(b, expert, row, epoch);
#if MEGAMOE_DEDUP_REMOTE_PULL
                const bool repeated = key.rank >= 0 && (key.edge & kRepeatedRemoteEdge);
                key.edge = repeated ? key.edge ^ kRepeatedRemoteEdge : key.edge;
#endif
                if (key.rank >= p.ranks || (key.rank >= 0 && (key.edge < 0 || key.edge >= p.max_tokens * kTopK))) {
                    atomicCAS(&b.control.error, 0u, static_cast<Counter>(Failure::BadSource));
                    key = {-1, -1};
                }
#if MEGAMOE_DEDUP_REMOTE_PULL
                if (repeated && key.rank >= 0 && key.rank != p.rank) {
                    const auto previous = atomicCAS(cache_flags + cache_index(p, key), 0u, kCacheClaimed);
                    mode = previous ? CacheRow::Reuse : CacheRow::Fill;
                }
                cache_rows[threadIdx.x] = mode;
                const auto index = size_t(slot) * kPoolBlockM + threadIdx.x;
                activation_rows[index] = mode == CacheRow::Direct
                    ? b.activation + index * kHidden
                    : reinterpret_cast<const uint16_t*>(cache_input) + size_t(cache_index(p, key)) * kHidden;
#endif
                if(key.rank>=0)
                    failed=!wait_count(b.signal(p.rank).input+key.rank,epoch,poll,Failure::InputReady);
                rows[threadIdx.x] = key;
                static_assert(sizeof(SourceKey)==sizeof(uintptr_t));
                // rows[] still owns the input key. The logical metadata entry is private
                // to this block until the controller resets the next dispatch epoch.
                uintptr_t address=0;
#if DS41_EP16_MX_RELAY
                if (key.rank >= 0) {
                    // Select the destination once, before W2 computes its first tile.
                    // The original producer still publishes ready on the origin.
                    const bool via = use_mx_peer(p.rank, key.rank) &&
                                     mx_busy(b.control.pool_blocks, p.tokens, epoch);
                    const int peer = key.rank ^ int(via);
                    // Normal results go into the current bank. MX traffic uses
                    // the companion's opposite bank, never the companion's own
                    // current results. prepare_dispatch waits for every rank's
                    // input metadata before W2 can write either destination.
                    const auto* base = b.bank(peer, epoch ^ Counter(via)) + b.peer.returned;
                    address = reinterpret_cast<uintptr_t>(base)
                            + size_t(key.edge) * kHidden * sizeof(uint16_t);
                }
#else
                if(key.rank>=0)
                    address=reinterpret_cast<uintptr_t>(b.bank(key.rank,epoch)+b.peer.returned)
                            +size_t(key.edge)*kHidden*sizeof(uint16_t);
#endif
                __builtin_memcpy(b.source+block*kPoolBlockM+threadIdx.x,&address,sizeof(address));

            }
#if MEGAMOE_DEDUP_REMOTE_PULL
            const bool has_cache_rows = __syncthreads_or(mode != CacheRow::Direct);
#else
            if(__syncthreads_or(failed))return false;
#endif

            constexpr int row_vectors = kHidden * sizeof(uint16_t) / sizeof(Vector128);
            auto* dest = reinterpret_cast<Vector128*>(b.activation + size_t(slot)*kPoolBlockM*(kHidden/128)*66);
#if MEGAMOE_WAVE_PULL
            constexpr int waves = kTileThreads / kWaveSize;
            constexpr int vectors_per_batch = row_vectors / (2 * kWaveSize);
            constexpr int bulk_vectors = 2 * kWaveSize * vectors_per_batch;
            const int lane = threadIdx.x % kWaveSize;
            const int vector_lane = row_vectors >= kWaveSize ? lane : lane % row_vectors;
            const int wave = threadIdx.x / kWaveSize;
#if MEGAMOE_DEDUP_REMOTE_PULL
            unsigned filled_rows = 0;
#endif

            for (int row = wave; row < b.metadata()[block].rows; row += waves) {
                const auto key = rows[row];
                if (key.rank < 0)
                    continue;
#if MEGAMOE_DEDUP_REMOTE_PULL
                if (cache_rows[row] == CacheRow::Reuse)
                    continue;
#endif

                // Read the ingress rank in our own group, retaining the origin
                // edge for the reverse path and deterministic route order.
                int cross=(key.rank ^ p.rank)&8;
#if DS41_EP16_MX_RELAY
                const int mirror = use_mx_peer(key.rank, p.rank);
                const int plane = mirror | int(cross != 0);
                const Counter input = plane ? Counter(mirror) : epoch;
                const auto* src = reinterpret_cast<const Vector128*>(
                    b.bank(key.rank ^ cross ^ mirror, input) + b.peer.input)
                    + (key.edge / kTopK + plane * p.max_tokens) * 336 + vector_lane;
#else
                const auto* src=reinterpret_cast<const Vector128*>(
                    b.bank(key.rank^cross,epoch)+b.peer.input)
                    +(key.edge/kTopK+(cross?p.max_tokens:0))*336+vector_lane;
#endif
                auto* dst = dest + row * row_vectors + vector_lane;
#if MEGAMOE_DEDUP_REMOTE_PULL
                if (cache_rows[row] == CacheRow::Fill) {
                    dst = cache_input + size_t(cache_index(p, key)) * row_vectors + vector_lane;
                    filled_rows |= 1u << (row / waves);
                }
#endif
                const auto* row_source = reinterpret_cast<const uint8_t*>(src-vector_lane);
                static_assert(kHidden==5120 && kWaveSize==64 && kTopK==6);
                const int meta_index=lane==40 ? 42+(key.edge%kTopK) : lane;
                const auto meta=(lane<20||lane==40) ? __builtin_nontemporal_load(
                    reinterpret_cast<const uint32_t*>(row_source+kHidden)+meta_index) : 0u;
                Vector128 fetched[5];
                #pragma unroll
                for(int i=0;i<5;++i)
                    fetched[i]=__builtin_nontemporal_load(reinterpret_cast<const Vector128*>(row_source)+lane+i*64);
                auto* tile_base=reinterpret_cast<uint8_t*>(dest)+size_t(row/16)*40*2112;
                if(lane==40)b.weight[slot*kPoolBlockM+row]=__uint_as_float(meta);
                if(lane<20)reinterpret_cast<uint32_t*>(tile_base+2*lane*2112+2048)[row%16]=meta;
                #pragma unroll
                for(int i=0;i<5;++i){
                    const int g=lane/8+i*8;
                    const int first=2*(lane%8);
                    const auto values=fetched[i];
                    constexpr size_t tile_values = 16 * 128;
                    constexpr size_t tile_bytes = tile_values + 16 * sizeof(uint32_t);
                    auto* stage_out = tile_base + g * tile_bytes;
                    uint64_t pair[2];
                    __builtin_memcpy(pair, &values, sizeof(pair));
                    #pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int v = first + half;
                        size_t offset = ((v % 4) * 16 + row % 16) * 32 + v / 4 * 8;
                        *reinterpret_cast<uint64_t*>(stage_out + offset) = pair[half];
                    }
                }
            }
#if MEGAMOE_DEDUP_REMOTE_PULL
            if (filled_rows) {
                // Each wave publishes only the cache rows copied by all its lanes.
                __builtin_mxc_fence(__ATOMIC_RELEASE, "device");
                __syncwarp();
                if (lane == 0) {
                    for (auto remaining = filled_rows; remaining; remaining &= remaining - 1) {
                        const int row = wave + (__ffs(remaining) - 1) * waves;
                        store_release(cache_flags + cache_index(p, rows[row]), kCacheReady);
                    }
                }
            }
#endif
#else
            for (int item = threadIdx.x; item < kPoolBlockM * row_vectors; item += blockDim.x) {
                const auto key = rows[item / row_vectors];
                if (key.rank >= 0) {
                    const auto* src = reinterpret_cast<const Vector128*>(b.bank(key.rank, epoch) + b.peer.input);
                    dest[item] = __builtin_nontemporal_load(src + key.edge / kTopK * row_vectors + item % row_vectors);
                }
            }
#endif
            __syncthreads();
            finish_writes();
#if MEGAMOE_DEDUP_REMOTE_PULL
            if (has_cache_rows) {
                // All waves have published their owned rows before the CTA waits.
#if MEGAMOE_TRACE_PHASES && !MEGAMOE_TRACE_BOUNDARIES_ONLY
                const uint64_t wait_begin = threadIdx.x == 0 ? __builtin_mxc_get_realtime() : 0;
#endif
                const bool ready = mode != CacheRow::Reuse ||
                    wait_count(cache_flags + cache_index(p, rows[threadIdx.x]), kCacheReady,
                               poll, Failure::RemoteCacheReady);
                const bool failed = __syncthreads_or(!ready);
#if MEGAMOE_TRACE_PHASES && !MEGAMOE_TRACE_BOUNDARIES_ONLY
                if (threadIdx.x == 0) {
                    auto* stamps = trace_row(b);
                    const int tiles = static_cast<int>(Phase::RemoteCacheTiles);
                    const int ticks = static_cast<int>(Phase::RemoteCacheWaitTicks);
                    stamps[tiles] = stamps[tiles] + 1;
                    stamps[ticks] = stamps[ticks] + (__builtin_mxc_get_realtime() - wait_begin);
                }
#endif
                if (failed)
                    return false;
            }
#endif
#if MEGAMOE_TRACE_PHASES && !MEGAMOE_TRACE_BOUNDARIES_ONLY
            if (threadIdx.x == 0) {
                auto* stamps = trace_row(b);
                for (int row = 0; row < kPoolBlockM; ++row) {
                    if (rows[row].rank < 0 || rows[row].rank == p.rank)
                        continue;
#if MEGAMOE_DEDUP_REMOTE_PULL
                    const bool reused = cache_rows[row] == CacheRow::Reuse;
#else
                    constexpr bool reused = false;
#endif
                    const auto counter = reused ? Phase::RemoteRowsReused : Phase::RemoteRowsPulled;
                    auto& stamp = stamps[static_cast<int>(counter)];
                    stamp = stamp + 1;
                }
            }
#endif
            if (threadIdx.x == 0)
                store_release(&b.ring[slot].l1_ready, generation + 1);
            mark<Phase::FirstTileReady, true>(b);
            mark<Phase::LastTileReady>(b);
            __syncthreads();
        }
    }

    mark<Phase::DispatchEnd>(b);
    return true;
}

#include "c600u_megamoe_expert_tasks.cuh"



#ifndef MEGAMOE_GATEUP_PAIR
#define MEGAMOE_GATEUP_PAIR 0
#endif

#if MEGAMOE_EP16_M48_PROFILE
template <typename Primary, typename Weight, typename Activation>
struct RowStageView {
    Primary& primary;
    Weight& secondary;
    Activation* upper;
};

template <typename Primary, typename Weight, typename Activation>
__device__ __forceinline__ RowStageView<Primary, Weight, Activation> make_row_stage(
    Primary& primary, Weight& secondary, Activation* upper) {
    return {primary, secondary, upper};
}

#endif

struct ComputeStorage {
    Fp4TileStorage primary[2];
#if MEGAMOE_GATEUP_PAIR || MEGAMOE_L2_N128
    Fp4WeightStage secondary[2];
#endif
#if MEGAMOE_BLOCK_M32 || MEGAMOE_BLOCK_M64
    static_assert(MEGAMOE_GATEUP_PAIR);
    alignas(16) Fp4ActivationStage upper[2][2];

#if MEGAMOE_EP16_M48_PROFILE
    __device__ __forceinline__ auto row_stage(int stage) {
        return make_row_stage(primary[stage], secondary[stage], upper[stage]);
    }
    __device__ __forceinline__ auto row_stage(int stage) const {
        return make_row_stage(primary[stage], secondary[stage], upper[stage]);
    }
#endif
#endif
};
#if MEGAMOE_EP16_M48_PROFILE
struct alignas(16) GateupRowStage {
    Fp4TileStorage primary;
    Fp4WeightStage secondary;
    alignas(16) Fp4ActivationStage upper[2];
};

struct GroupedGateupStorage {
    GateupRowStage slots[2];

    __device__ __forceinline__ auto row_stage(int stage) {
        auto& slot = slots[stage];
        return make_row_stage(slot.primary, slot.secondary, slot.upper);
    }
    __device__ __forceinline__ auto row_stage(int stage) const {
        const auto& slot = slots[stage];
        return make_row_stage(slot.primary, slot.secondary, slot.upper);
    }
};
static_assert(sizeof(GateupRowStage) == 20992);
static_assert(sizeof(GroupedGateupStorage) == sizeof(ComputeStorage));
static_assert(offsetof(GateupRowStage, upper) % 16 == 0);
#endif
static_assert(!MEGAMOE_BLOCK_M48 || (MEGAMOE_L2_N128 && !MEGAMOE_L2_N192 && !MEGAMOE_L2_N256));

#if MEGAMOE_L2_N256 || MEGAMOE_L2_N192 || defined(MEGAMOE_PROJECTION_WIDE)
constexpr int kWideParts = MEGAMOE_L2_N192 ? 3 : 4;

struct WideStorage {
    alignas(16) Fp4ActivationStage activation[2][kPoolRowTiles];
    Fp4WeightStage weight[2][kWideParts];
};


#if MEGAMOE_SHORT_W2_N256
struct ShortDownStorage {
    alignas(16) Fp4ActivationStage activation[2][1];
    alignas(16) uint8_t packed[2][4][kTileN][kStageK / 2];
    uint8_t exponent[4][kTileN][kStageK / 32];
};
static_assert(sizeof(ShortDownStorage) <= sizeof(WideStorage));
#endif

#endif

// One M16 activation feeds two adjacent gate/up column pairs.
struct ShortGateupStorage {
    alignas(16) Fp4ActivationStage activation[2];
    alignas(16) uint8_t packed[2][4][kTileN][kStageK / 2];
    uint8_t exponent[4][kTileN][kStageK / 32];
};

struct ShortGateupAccum {
    Accumulator fragments[4];
};

#if MEGAMOE_LONG_N256_A64
// Keep both B128 slots; only A is handed over twice per weight stage.
// 8 KiB A + 34 KiB packed B/scales fits the three-CTA LDS envelope.
struct LongGateupStorage {
    alignas(16) uint16_t activation[2][2 * kTileM][64];
    Fp4WeightStage weight[2][4];
};
static_assert(sizeof(LongGateupStorage) == 43008);
static_assert(MEGAMOE_BLOCK_M32 && MEGAMOE_L2_N192 && !MEGAMOE_PACKED_COLUMN_SCALES);
#endif

union alignas(16) KernelStorage {
    int route_counts[768];
    unsigned char compute[16384];
};
static_assert(sizeof(KernelStorage)==16384);
#ifndef MEGAMOE_PACKED_K32
#define MEGAMOE_PACKED_K32 0
#endif

#ifndef MEGAMOE_A_LDS_XOR
#define MEGAMOE_A_LDS_XOR 0
#endif

#ifndef MEGAMOE_B_LDS_XOR
#define MEGAMOE_B_LDS_XOR 0
#endif

#ifndef MEGAMOE_EARLY_SCALES
#define MEGAMOE_EARLY_SCALES 0
#endif

static_assert(!MEGAMOE_BLOCK_M64 || (MEGAMOE_PACKED_K32 && MEGAMOE_L2_N128));
static_assert(!MEGAMOE_STAGE_MAJOR_WEIGHTS || (MEGAMOE_GATEUP_PAIR && MEGAMOE_PACKED_K32 && MEGAMOE_L2_N128));
static_assert(!(MEGAMOE_L2_N256 || MEGAMOE_L2_N192) ||
    (kPoolBlockM <= 2 * kTileM && MEGAMOE_PACKED_K32 && MEGAMOE_STAGE_MAJOR_WEIGHTS &&
     MEGAMOE_EARLY_SCALES && MEGAMOE_L2_N128));
static_assert(!MEGAMOE_L2_N192 || (MEGAMOE_BLOCK_M32 && !MEGAMOE_L2_N256));

#if MEGAMOE_GATEUP_PAIR || MEGAMOE_L2_N128

#ifndef MEGAMOE_GATEUP_VECTOR_LDS
#define MEGAMOE_GATEUP_VECTOR_LDS 0
#endif
#if MEGAMOE_GATEUP_VECTOR_LDS
static_assert(kStageK == 128 && MEGAMOE_PACKED_K32 && MEGAMOE_GATEUP_PAIR &&
              MEGAMOE_STAGE_MAJOR_WEIGHTS &&
              ((MEGAMOE_BLOCK_M32 && MEGAMOE_L2_N192) ||
               (MEGAMOE_BLOCK_M48 && MEGAMOE_L2_N128) ||
               (MEGAMOE_BLOCK_M64 && MEGAMOE_L2_N128)));
#endif

#endif

#if MEGAMOE_L2_N256 || MEGAMOE_L2_N192 || defined(MEGAMOE_PROJECTION_WIDE)
#include "c600u_fp4_wide.cuh"

#endif

#if MEGAMOE_BLOCK_M32 || MEGAMOE_BLOCK_M64
constexpr bool kRowLaneGroupedK = false;
constexpr int kVectorRowFirstTailK = 0;
#include "c600u_fp4_rows.cuh"
#endif

constexpr bool kSingleRowLaneGroupedK = false;
constexpr int kSingleRowFirstTailK = 0;
#define MEGAMOE_SINGLE_ROW_WIDE 0
#include "c600u_fp4_single_row.cuh"
#undef MEGAMOE_SINGLE_ROW_WIDE

#if MEGAMOE_LONG_N256_A64
__device__ __forceinline__ WideAccum<2, 4> project_long_gateup(
    LongGateupStorage& storage, const uint16_t* input, const Projection& weight,
    int expert, int n_begin, int rows) {
    static_assert(kStageK == 128 && MEGAMOE_GATEUP_VECTOR_LDS);
    const int tid = threadIdx.x;
    const int a_row = tid / 8;
    const int a_column = (tid % 8) * 8;
    const int b_row = tid / 4;
    const int b_group = tid % 4;
    constexpr int offsets[4] = {0, kTileN, kIntermediate, kIntermediate + kTileN};
    const auto packed = reinterpret_cast<uintptr_t>(weight.weight) +
                        size_t(expert) * (2 * kIntermediate) * (kHidden / 2) +
                        (n_begin + b_row) * (kStageK / 2) + weight_lds_group(b_row, b_group) * 16;
    const auto* scale = weight.scale + size_t(expert) * weight.expert_stride +
                        (n_begin + b_row) * weight.n_stride;
    auto load_a = [&](int stage, int base_k) {
        copy_b128_to_lds(&storage.activation[stage][a_row][a_column],
            reinterpret_cast<uintptr_t>(input + size_t(a_row) * kHidden + base_k +
                                       activation_lds_k(a_row, a_column)), a_row < rows);
    };
    auto load_b = [&](int stage, int base_k, uint8_t (&exponents)[4]) {
        const auto displacement = weight_stage_offset<2 * kIntermediate>(base_k);
        #pragma unroll
        for (int part = 0; part < 4; ++part)
            copy_b128_to_lds(&storage.weight[stage][part].packed[b_row][b_group * 16],
                             packed + displacement + offsets[part] * (kStageK / 2), true);
        #pragma unroll
        for (int part = 0; part < 4; ++part)
            exponents[part] = scale[(base_k / 32 + b_group) * weight.group_stride +
                                    offsets[part] * weight.n_stride];
    };
    auto store_scales = [&](int stage, const uint8_t (&exponents)[4]) {
        #pragma unroll
        for (int part = 0; part < 4; ++part)
            store_fp4_exponent(storage.weight[stage][part], exponents[part]);
    };
    WideAccum<2, 4> acc{};
    auto multiply = [&](int a_stage, int b_stage, int half) {
        const int lane = tid % kWaveSize;
        const int row = lane % kTileM;
        const int b = (tid / kWaveSize) * kWaveTileN + lane % kWaveTileN;
        #pragma unroll
        for (int group = 0; group < 2; ++group) {
            Vector128 activation[2];
            #pragma unroll
            for (int tile = 0; tile < 2; ++tile) {
                const auto* src = &storage.activation[a_stage][tile * kTileM + row][
                    activation_lds_k(row, group * 32 + (lane / kTileM) * 8)];
                __builtin_memcpy(&activation[tile], __builtin_assume_aligned(src, 16), 16);
            }
            #pragma unroll
            for (int part = 0; part < 4; ++part) {
                uint32_t bits;
                const auto* src = &storage.weight[b_stage][part].packed[b][
                    weight_lds_group(b, lane / kTileM) * 16 + half * 8 + group * 4];
                __builtin_memcpy(&bits, __builtin_assume_aligned(src, 4), 4);
                const uint16_t exponent = storage.weight[b_stage][part].exponent[b][half * 2 + group];
                const Words b0 = decode_fp4_k8<false>(bits, exponent);
                const Words b1 = decode_fp4_k8<true>(bits, exponent);
                #pragma unroll
                for (int tile = 0; tile < 2; ++tile) {
                    const auto a = activation[tile];
                    acc.fragments[tile][part] = __builtin_mxc_mma_16x16x16bf16(
                        b0, Words{a[0], a[1]}, acc.fragments[tile][part]);
                    acc.fragments[tile][part] = __builtin_mxc_mma_16x16x16bf16(
                        b1, Words{a[2], a[3]}, acc.fragments[tile][part]);
                }
            }
        }
    };
    uint8_t exponents[4];
    load_a(0, 0);
    load_b(0, 0, exponents);
    store_scales(0, exponents);
    __builtin_mxc_arrive_gvmcnt(0);
    __syncthreads();
    #pragma unroll 1
    for (int base_k = 64; base_k < kHidden; base_k += 64) {
        const int next_a = (base_k / 64) & 1;
        const int next_b = (base_k / kStageK) & 1;
        load_a(next_a, base_k);
        if (next_a == 0)
            load_b(next_b, base_k, exponents);
        multiply(next_a ^ 1, ((base_k - 64) / kStageK) & 1, next_a ^ 1);
        if (next_a == 0)
            store_scales(next_b, exponents);
        __builtin_mxc_arrive_gvmcnt(0);
        __syncthreads();
    }
    multiply(1, ((kHidden - 1) / kStageK) & 1, 1);
    __syncthreads();
    return acc;
}
#endif

struct PrivatePair {
    Vector128 packed[2];
    uint32_t scale[2];
};

template<int Tiles> struct ProbeActivation { Words fragment[Tiles][4]; float scale[Tiles]; };
template<int Tiles>
__device__ __forceinline__ ProbeActivation<Tiles> load_fragment_order_activation(
    const uint16_t* input, int rows, int k, int lane) {
    ProbeActivation<Tiles> value{};
    #pragma unroll
    for(int tile=0;tile<Tiles;++tile){
        const auto* packed=reinterpret_cast<const uint8_t*>(input)+size_t(tile)*kTileM*(2*kHidden);
        if(tile*kTileM+lane%kTileM<rows){
            const auto* data=__builtin_assume_aligned(packed+((k/kStageK)*kWaveSize+lane)*32,16);
            __builtin_memcpy(value.fragment[tile],data,32);
            value.scale[tile]=reinterpret_cast<const float*>(packed+kTileM*kHidden)[(k/kStageK)*kTileM+lane%kTileM];
        }
    }
    return value;
}
__device__ __forceinline__ PrivatePair load_fragment_order_weights(
    const Projection& w, int e, int n, int h, int lane) {
    PrivatePair b;
    const int panel=n/128, stage=h/2, gu=h%2;
    const int wave=threadIdx.x/64, row=lane%16, klane=lane/16;
    const size_t sc=(size_t(e)*160+stage*4+klane)*4608+(panel*64+wave*16+row)*4+2*gu;
    const unsigned pair=*reinterpret_cast<const uint16_t*>(w.scale+sc)+0x0707u;
    unsigned first=0,second=0;
    const auto mask=__activemask();
    #pragma unroll
    for(int g=0;g<4;++g){
        const unsigned pp=__shfl_sync(mask,pair,16*g+row,64);
        first |= (pp & 255u)<<(8*g);
        second |= (pp>>8)<<(8*g);
    }
    b.scale[0]=first;b.scale[1]=second;
    const size_t vi=((((((size_t(e)*40+stage)*2+gu)*18+panel)*2)*4+wave)*16+row)*4+klane;
    const auto* base=reinterpret_cast<const Vector128*>(w.weight)+vi;
    b.packed[0]=base[0];b.packed[1]=base[256];
    return b;
}
__device__ __forceinline__ int g32_exponent(float peak) {
    int exp;
    float fraction = frexpf(peak, &exp);
    // 448 = 0.875 * 2^9. Choose the smallest power-of-two scale that fits.
    return exp - 9 + (fraction > 0.875f);
}
template<int T> struct FragmentAccum { Accumulator fragments[T][4]; };
template <int Tiles, int First, bool PrivateB>
__device__ __forceinline__ void consume_private_activation(
    const ProbeActivation<Tiles>& a, const PrivatePair& pair,
    FragmentAccum<Tiles>& acc) {
    const int lane = threadIdx.x % kWaveSize;
    const int row = threadIdx.x / kWaveSize * kWaveTileN + lane % kTileM;
    constexpr int slot = First / 2;
    const auto mask = __activemask();
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        uint32_t scale=pair.scale[p];
        Accumulator partial[Tiles]{};
        #pragma unroll
        for (int group = 0; group < 4; ++group) {
            Words b;
            b = routed_fp8_expand(pair.packed[p][group],122+((scale>>(8+4*group))&15u));
            #pragma unroll
            for (int t = 0; t < Tiles; ++t)
                partial[t] = __builtin_mxc_mma_16x16x32f8(b, a.fragment[t][group], partial[t]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int anchor = __shfl_sync(mask, int(scale & 255u), lane / kTileM * 4 + j, kWaveSize);
            const float s = routed_fp8_weight_scale(anchor);
            #pragma unroll
            for (int t = 0; t < Tiles; ++t)
                acc.fragments[t][First+p][j] = fmaf(partial[t][j], a.scale[t] * s, acc.fragments[t][First+p][j]);
        }
    }
}
template<int Tiles, bool Full=false>
__device__ __forceinline__ FragmentAccum<Tiles> project_fragment_tile(
    const uint16_t* input, Projection weight, int rows, int expert, int n, int lane, KernelStorage& storage) {

    // Like the contiguous C600U grouped GEMM, allow the newer global loads
    // to stay outstanding while consuming an older fully issued set.
    if constexpr(Tiles<=3){
    const int wave=threadIdx.x/64;
    const auto* wp=reinterpret_cast<const Vector128*>(weight.weight)
        +((unsigned(expert)*80*18+n/128)*512+threadIdx.x);
    FragmentAccum<Tiles> acc{};
    unsigned units[Tiles];

    auto rebase=[&](int t, unsigned next,int f) {
        const float factor=__uint_as_float(next);
        using F2=__NATIVE_VECTOR__(2,float);
        const F2 scale={factor,factor};
        {
            auto v=acc.fragments[t][f];
            const auto lo=__builtin_mxc_pk_mul_f32(__builtin_shufflevector(v,v,0,1),scale);
            const auto hi=__builtin_mxc_pk_mul_f32(__builtin_shufflevector(v,v,2,3),scale);
            acc.fragments[t][f]=__builtin_shufflevector(lo,hi,0,1,2,3);
        }

    };
    // Only the last piece can be partial. Map unused lanes to row 0
    // of that piece. Row-dependent epilogue stores remain predicated.
    int source_row[Tiles];
    #pragma unroll
    for(int t=0;t<Tiles;++t)
        source_row[t]=(Full || t+1<Tiles || t*16+lane%16<rows) ? lane%16 : 0;
    if constexpr(Tiles<=2){
    static_assert(kHidden==40*128);
    for(int first=0;first<40;first+=2){
        unsigned pairedExp[Tiles];
        for(int t=0;t<Tiles;t++){
            const auto* data=reinterpret_cast<const uint8_t*>(input)+size_t(t)*40*2112;
            pairedExp[t]=reinterpret_cast<const unsigned*>(data+first*2112+2048)[source_row[t]];
        }
        {
            const int stage=first+0;
        const Vector128 set[4]={wp[stage*18432],wp[stage*18432+256],wp[stage*18432+9216],wp[stage*18432+9472]};
        uint32_t column_exponents[4];
        const int group_column=((n/128)*64+(threadIdx.x/64)*16+lane%16)*4;
        const auto* src=weight.scale+((unsigned(expert)*40+stage)*18432+group_column*4);
        const unsigned unique=*reinterpret_cast<const unsigned*>(src+4*(lane/16));
        #pragma unroll
        for(int g=0;g<4;++g)column_exponents[g]=__shfl_sync(__activemask(),unique,16*g+lane%16,64);
        #pragma unroll
        for(int g=0;g<4;++g) column_exponents[g]+=0x04040404u;
        Words a[Tiles][4]{};
        for(int t=0;t<Tiles;++t){
            const auto* data=reinterpret_cast<const uint8_t*>(input)+size_t(t)*(kHidden/128)*2112;
            const auto* slab=data+stage*(16*128+16*sizeof(unsigned));
            const unsigned dual=pairedExp[t];
            const unsigned factor=(dual>>((stage&1)*16))<<23;
            units[t]=factor;
            __builtin_memcpy(a[t],__builtin_assume_aligned(slab+((lane/16)*16+source_row[t])*32,16),32);
        }
        asm volatile("":::"memory");
#if MEGAMOE_VERIFY_ROWS == 16
        {
{
Words z0=decode_two_scales(set[0][0],column_exponents[0]>>0,0);
unsigned long long r0;__builtin_memcpy(&r0,&z0,8);
Words z1=decode_two_scales(set[0][1],column_exponents[1]>>0,0);
unsigned long long r1;__builtin_memcpy(&r1,&z1,8);
asm volatile("" : "+r"(r0),"+r"(r1));
__builtin_memcpy(&z0,&r0,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][0]=__builtin_mxc_mma_16x16x32f8(z0,a[t][0],acc.fragments[t][0]);
__builtin_memcpy(&z1,&r1,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][0]=__builtin_mxc_mma_16x16x32f8(z1,a[t][1],acc.fragments[t][0]);
}
{
Words z0=decode_two_scales(set[0][2],column_exponents[2]>>0,0);
unsigned long long r0;__builtin_memcpy(&r0,&z0,8);
Words z1=decode_two_scales(set[0][3],column_exponents[3]>>0,0);
unsigned long long r1;__builtin_memcpy(&r1,&z1,8);
asm volatile("" : "+r"(r0),"+r"(r1));
__builtin_memcpy(&z0,&r0,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][0]=__builtin_mxc_mma_16x16x32f8(z0,a[t][2],acc.fragments[t][0]);
__builtin_memcpy(&z1,&r1,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][0]=__builtin_mxc_mma_16x16x32f8(z1,a[t][3],acc.fragments[t][0]);
}
{
Words z0=decode_two_scales(set[1][0],column_exponents[0]>>0,1);
unsigned long long r0;__builtin_memcpy(&r0,&z0,8);
Words z1=decode_two_scales(set[1][1],column_exponents[1]>>0,1);
unsigned long long r1;__builtin_memcpy(&r1,&z1,8);
asm volatile("" : "+r"(r0),"+r"(r1));
__builtin_memcpy(&z0,&r0,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][1]=__builtin_mxc_mma_16x16x32f8(z0,a[t][0],acc.fragments[t][1]);
__builtin_memcpy(&z1,&r1,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][1]=__builtin_mxc_mma_16x16x32f8(z1,a[t][1],acc.fragments[t][1]);
}
{
Words z0=decode_two_scales(set[1][2],column_exponents[2]>>0,1);
unsigned long long r0;__builtin_memcpy(&r0,&z0,8);
Words z1=decode_two_scales(set[1][3],column_exponents[3]>>0,1);
unsigned long long r1;__builtin_memcpy(&r1,&z1,8);
asm volatile("" : "+r"(r0),"+r"(r1));
__builtin_memcpy(&z0,&r0,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][1]=__builtin_mxc_mma_16x16x32f8(z0,a[t][2],acc.fragments[t][1]);
__builtin_memcpy(&z1,&r1,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][1]=__builtin_mxc_mma_16x16x32f8(z1,a[t][3],acc.fragments[t][1]);
}
{
Words z0=decode_two_scales(set[2][0],column_exponents[0]>>16,0);
unsigned long long r0;__builtin_memcpy(&r0,&z0,8);
Words z1=decode_two_scales(set[2][1],column_exponents[1]>>16,0);
unsigned long long r1;__builtin_memcpy(&r1,&z1,8);
asm volatile("" : "+r"(r0),"+r"(r1));
__builtin_memcpy(&z0,&r0,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][2]=__builtin_mxc_mma_16x16x32f8(z0,a[t][0],acc.fragments[t][2]);
__builtin_memcpy(&z1,&r1,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][2]=__builtin_mxc_mma_16x16x32f8(z1,a[t][1],acc.fragments[t][2]);
}
{
Words z0=decode_two_scales(set[2][2],column_exponents[2]>>16,0);
unsigned long long r0;__builtin_memcpy(&r0,&z0,8);
Words z1=decode_two_scales(set[2][3],column_exponents[3]>>16,0);
unsigned long long r1;__builtin_memcpy(&r1,&z1,8);
asm volatile("" : "+r"(r0),"+r"(r1));
__builtin_memcpy(&z0,&r0,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][2]=__builtin_mxc_mma_16x16x32f8(z0,a[t][2],acc.fragments[t][2]);
__builtin_memcpy(&z1,&r1,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][2]=__builtin_mxc_mma_16x16x32f8(z1,a[t][3],acc.fragments[t][2]);
}
{
Words z0=decode_two_scales(set[3][0],column_exponents[0]>>16,1);
unsigned long long r0;__builtin_memcpy(&r0,&z0,8);
Words z1=decode_two_scales(set[3][1],column_exponents[1]>>16,1);
unsigned long long r1;__builtin_memcpy(&r1,&z1,8);
asm volatile("" : "+r"(r0),"+r"(r1));
__builtin_memcpy(&z0,&r0,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][3]=__builtin_mxc_mma_16x16x32f8(z0,a[t][0],acc.fragments[t][3]);
__builtin_memcpy(&z1,&r1,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][3]=__builtin_mxc_mma_16x16x32f8(z1,a[t][1],acc.fragments[t][3]);
}
{
Words z0=decode_two_scales(set[3][2],column_exponents[2]>>16,1);
unsigned long long r0;__builtin_memcpy(&r0,&z0,8);
Words z1=decode_two_scales(set[3][3],column_exponents[3]>>16,1);
unsigned long long r1;__builtin_memcpy(&r1,&z1,8);
asm volatile("" : "+r"(r0),"+r"(r1));
__builtin_memcpy(&z0,&r0,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][3]=__builtin_mxc_mma_16x16x32f8(z0,a[t][2],acc.fragments[t][3]);
__builtin_memcpy(&z1,&r1,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][3]=__builtin_mxc_mma_16x16x32f8(z1,a[t][3],acc.fragments[t][3]);
}
}

#pragma unroll
for(int t=0;t<Tiles;++t){
#pragma unroll
for(int f=0;f<4;++f) rebase(t,units[t],f);
}

#else
        for(int gu=0;gu<2;++gu){
            const Vector128 panels[2]={set[gu*2],set[gu*2+1]};
            for(int part=0;part<2;++part){
                const int f=2*gu+part;

                    for(int g=0;g<4;++g){
                        // Each column carries its exact decode exponent.
                        const unsigned pair=column_exponents[g]>>(16*gu);
                        const auto b=decode_two_scales(panels[part][g],pair,part!=0);
                        for(int t=0;t<Tiles;++t)
                            acc.fragments[t][f]=__builtin_mxc_mma_16x16x32f8(b,a[t][g],acc.fragments[t][f]);
                    }

            }
            #pragma unroll
            for(int part=0;part<2;++part)
                for(int t=0;t<Tiles;++t)rebase(t,units[t],2*gu+part);
        }
#endif

        }
        {
            const int stage=first+1;
        const Vector128 set[4]={wp[stage*18432],wp[stage*18432+256],wp[stage*18432+9216],wp[stage*18432+9472]};
        uint32_t column_exponents[4];
        const int group_column=((n/128)*64+(threadIdx.x/64)*16+lane%16)*4;
        const auto* src=weight.scale+((unsigned(expert)*40+stage)*18432+group_column*4);
        const unsigned unique=*reinterpret_cast<const unsigned*>(src+4*(lane/16));
        #pragma unroll
        for(int g=0;g<4;++g)column_exponents[g]=__shfl_sync(__activemask(),unique,16*g+lane%16,64);
        #pragma unroll
        for(int g=0;g<4;++g) column_exponents[g]+=0x04040404u;
        Words a[Tiles][4]{};
        for(int t=0;t<Tiles;++t){
            const auto* data=reinterpret_cast<const uint8_t*>(input)+size_t(t)*(kHidden/128)*2112;
            const auto* slab=data+stage*(16*128+16*sizeof(unsigned));
            const unsigned dual=pairedExp[t];
            const unsigned factor=(dual>>((stage&1)*16))<<23;
            units[t]=factor;
            __builtin_memcpy(a[t],__builtin_assume_aligned(slab+((lane/16)*16+source_row[t])*32,16),32);
        }
        asm volatile("":::"memory");
#if MEGAMOE_VERIFY_ROWS == 16
        {
{
Words z0=decode_two_scales(set[0][0],column_exponents[0]>>0,0);
unsigned long long r0;__builtin_memcpy(&r0,&z0,8);
Words z1=decode_two_scales(set[0][1],column_exponents[1]>>0,0);
unsigned long long r1;__builtin_memcpy(&r1,&z1,8);
asm volatile("" : "+r"(r0),"+r"(r1));
__builtin_memcpy(&z0,&r0,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][0]=__builtin_mxc_mma_16x16x32f8(z0,a[t][0],acc.fragments[t][0]);
__builtin_memcpy(&z1,&r1,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][0]=__builtin_mxc_mma_16x16x32f8(z1,a[t][1],acc.fragments[t][0]);
}
{
Words z0=decode_two_scales(set[0][2],column_exponents[2]>>0,0);
unsigned long long r0;__builtin_memcpy(&r0,&z0,8);
Words z1=decode_two_scales(set[0][3],column_exponents[3]>>0,0);
unsigned long long r1;__builtin_memcpy(&r1,&z1,8);
asm volatile("" : "+r"(r0),"+r"(r1));
__builtin_memcpy(&z0,&r0,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][0]=__builtin_mxc_mma_16x16x32f8(z0,a[t][2],acc.fragments[t][0]);
__builtin_memcpy(&z1,&r1,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][0]=__builtin_mxc_mma_16x16x32f8(z1,a[t][3],acc.fragments[t][0]);
}
{
Words z0=decode_two_scales(set[1][0],column_exponents[0]>>0,1);
unsigned long long r0;__builtin_memcpy(&r0,&z0,8);
Words z1=decode_two_scales(set[1][1],column_exponents[1]>>0,1);
unsigned long long r1;__builtin_memcpy(&r1,&z1,8);
asm volatile("" : "+r"(r0),"+r"(r1));
__builtin_memcpy(&z0,&r0,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][1]=__builtin_mxc_mma_16x16x32f8(z0,a[t][0],acc.fragments[t][1]);
__builtin_memcpy(&z1,&r1,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][1]=__builtin_mxc_mma_16x16x32f8(z1,a[t][1],acc.fragments[t][1]);
}
{
Words z0=decode_two_scales(set[1][2],column_exponents[2]>>0,1);
unsigned long long r0;__builtin_memcpy(&r0,&z0,8);
Words z1=decode_two_scales(set[1][3],column_exponents[3]>>0,1);
unsigned long long r1;__builtin_memcpy(&r1,&z1,8);
asm volatile("" : "+r"(r0),"+r"(r1));
__builtin_memcpy(&z0,&r0,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][1]=__builtin_mxc_mma_16x16x32f8(z0,a[t][2],acc.fragments[t][1]);
__builtin_memcpy(&z1,&r1,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][1]=__builtin_mxc_mma_16x16x32f8(z1,a[t][3],acc.fragments[t][1]);
}
{
Words z0=decode_two_scales(set[2][0],column_exponents[0]>>16,0);
unsigned long long r0;__builtin_memcpy(&r0,&z0,8);
Words z1=decode_two_scales(set[2][1],column_exponents[1]>>16,0);
unsigned long long r1;__builtin_memcpy(&r1,&z1,8);
asm volatile("" : "+r"(r0),"+r"(r1));
__builtin_memcpy(&z0,&r0,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][2]=__builtin_mxc_mma_16x16x32f8(z0,a[t][0],acc.fragments[t][2]);
__builtin_memcpy(&z1,&r1,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][2]=__builtin_mxc_mma_16x16x32f8(z1,a[t][1],acc.fragments[t][2]);
}
{
Words z0=decode_two_scales(set[2][2],column_exponents[2]>>16,0);
unsigned long long r0;__builtin_memcpy(&r0,&z0,8);
Words z1=decode_two_scales(set[2][3],column_exponents[3]>>16,0);
unsigned long long r1;__builtin_memcpy(&r1,&z1,8);
asm volatile("" : "+r"(r0),"+r"(r1));
__builtin_memcpy(&z0,&r0,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][2]=__builtin_mxc_mma_16x16x32f8(z0,a[t][2],acc.fragments[t][2]);
__builtin_memcpy(&z1,&r1,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][2]=__builtin_mxc_mma_16x16x32f8(z1,a[t][3],acc.fragments[t][2]);
}
{
Words z0=decode_two_scales(set[3][0],column_exponents[0]>>16,1);
unsigned long long r0;__builtin_memcpy(&r0,&z0,8);
Words z1=decode_two_scales(set[3][1],column_exponents[1]>>16,1);
unsigned long long r1;__builtin_memcpy(&r1,&z1,8);
asm volatile("" : "+r"(r0),"+r"(r1));
__builtin_memcpy(&z0,&r0,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][3]=__builtin_mxc_mma_16x16x32f8(z0,a[t][0],acc.fragments[t][3]);
__builtin_memcpy(&z1,&r1,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][3]=__builtin_mxc_mma_16x16x32f8(z1,a[t][1],acc.fragments[t][3]);
}
{
Words z0=decode_two_scales(set[3][2],column_exponents[2]>>16,1);
unsigned long long r0;__builtin_memcpy(&r0,&z0,8);
Words z1=decode_two_scales(set[3][3],column_exponents[3]>>16,1);
unsigned long long r1;__builtin_memcpy(&r1,&z1,8);
asm volatile("" : "+r"(r0),"+r"(r1));
__builtin_memcpy(&z0,&r0,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][3]=__builtin_mxc_mma_16x16x32f8(z0,a[t][2],acc.fragments[t][3]);
__builtin_memcpy(&z1,&r1,8);
#pragma unroll
for(int t=0;t<Tiles;++t)acc.fragments[t][3]=__builtin_mxc_mma_16x16x32f8(z1,a[t][3],acc.fragments[t][3]);
}
}

#pragma unroll
for(int t=0;t<Tiles;++t){
#pragma unroll
for(int f=0;f<4;++f) rebase(t,units[t],f);
}

#else
        for(int gu=0;gu<2;++gu){
            const Vector128 panels[2]={set[gu*2],set[gu*2+1]};
            for(int part=0;part<2;++part){
                const int f=2*gu+part;

                    for(int g=0;g<4;++g){
                        // Each column carries its exact decode exponent.
                        const unsigned pair=column_exponents[g]>>(16*gu);
                        const auto b=decode_two_scales(panels[part][g],pair,part!=0);
                        for(int t=0;t<Tiles;++t)
                            acc.fragments[t][f]=__builtin_mxc_mma_16x16x32f8(b,a[t][g],acc.fragments[t][f]);
                    }

            }
            #pragma unroll
            for(int part=0;part<2;++part)
                for(int t=0;t<Tiles;++t)rebase(t,units[t],2*gu+part);
        }
#endif

        }
    }

    }else{
    for(int stage=0;stage<kHidden/128;++stage){
        const Vector128 set[4]={wp[stage*18432],wp[stage*18432+256],wp[stage*18432+9216],wp[stage*18432+9472]};
        uint32_t column_exponents[4];
        const int group_column=((n/128)*64+(threadIdx.x/64)*16+lane%16)*4;
        const auto* src=weight.scale+((unsigned(expert)*40+stage)*18432+group_column*4);
        const unsigned one640=*reinterpret_cast<const unsigned*>(src+4*(lane/16));
        #pragma unroll
        for(int g=0;g<4;++g)column_exponents[g]=__shfl_sync(__activemask(),one640,16*g+lane%16,64);
        #pragma unroll
        for(int g=0;g<4;++g) column_exponents[g]+=0x04040404u;
        constexpr bool share640=true;
        unsigned exp640=0;
        if constexpr(share640){
            const unsigned u=lane/16<Tiles?lane/16:0;
            const unsigned r640=lane<rows?lane%16:0;
            auto* ptr640=reinterpret_cast<const uint8_t*>(input)+(u*40u+(unsigned(stage)&~1u))*2112u+2048u;
            exp640=reinterpret_cast<const unsigned*>(ptr640)[r640];
        }
        Words a[Tiles][4]{};
        for(int t=0;t<Tiles;++t){
            const auto* data=reinterpret_cast<const uint8_t*>(input)+size_t(t)*(kHidden/128)*2112;
            const auto* slab=data+stage*(16*128+16*sizeof(unsigned));
            const unsigned dual=share640?__shfl_sync(__activemask(),exp640,t*16+lane%16,64):reinterpret_cast<const unsigned*>(data+(stage&~1)*2112+2048)[source_row[t]];
            const unsigned factor=(dual>>((stage&1)*16))<<23;
            units[t]=factor;
            __builtin_memcpy(a[t],__builtin_assume_aligned(slab+((lane/16)*16+source_row[t])*32,16),32);
        }
        asm volatile("":::"memory");
        for(int gu=0;gu<2;++gu){
            const Vector128 panels[2]={set[gu*2],set[gu*2+1]};
            for(int part=0;part<2;++part){
                const int f=2*gu+part;

                    for(int g=0;g<4;++g){
                        // Each column carries its exact decode exponent.
                        const unsigned pair=column_exponents[g]>>(16*gu);
                        const auto b=decode_two_scales(panels[part][g],pair,part!=0);
                        for(int t=0;t<Tiles;++t)
                            acc.fragments[t][f]=__builtin_mxc_mma_16x16x32f8(b,a[t][g],acc.fragments[t][f]);
                    }

            }
            #pragma unroll
            for(int part=0;part<2;++part)
                for(int t=0;t<Tiles;++t)rebase(t,units[t],2*gu+part);
        }

    }


    }
    return acc;
    }else{
    static_assert(Tiles==4);
    const auto* wp519=reinterpret_cast<const Vector128*>(weight.weight)
        +((unsigned(expert)*80*18+n/128)*512+threadIdx.x);
    FragmentAccum<Tiles> acc{};
    unsigned units[Tiles];

    auto rebase=[&](int t, unsigned next,int f) {
        const float factor=__uint_as_float(next);
        using F2=__NATIVE_VECTOR__(2,float);
        const F2 scale={factor,factor};
        {
            auto v=acc.fragments[t][f];
            const auto lo=__builtin_mxc_pk_mul_f32(__builtin_shufflevector(v,v,0,1),scale);
            const auto hi=__builtin_mxc_pk_mul_f32(__builtin_shufflevector(v,v,2,3),scale);
            acc.fragments[t][f]=__builtin_shufflevector(lo,hi,0,1,2,3);
        }

    };
    // Only the last piece can be partial. Map unused lanes to row 0
    // of that piece. Row-dependent epilogue stores remain predicated.
    int source_row[Tiles];
    #pragma unroll
    for(int t=0;t<Tiles;++t)
        source_row[t]=(Full || t+1<Tiles || t*16+lane%16<rows) ? lane%16 : 0;
    using Cache520=Vector128[2][4][2][64];
    static_assert(sizeof(Cache520)==16384 && sizeof(Cache520)<=sizeof(KernelStorage));
    auto& slots520=*reinterpret_cast<Cache520*>(&storage);
    const unsigned wave520=threadIdx.x/64;
    const unsigned rr520=(wave520*16u+lane%16<rows)?unsigned(lane%16):0u;
    const auto* src520=reinterpret_cast<const uint8_t*>(input)+wave520*40u*2112u+
                       ((lane/16)*16u+rr520)*32u;
    auto load520=[&](unsigned k,int h){
        copy_b128_to_lds(&slots520[k&1u][wave520][h][lane],
                          reinterpret_cast<uintptr_t>(src520+k*2112u+16u*h),true);
    };
    load520(0,0);load520(0,1);
    #pragma unroll 1
    for(int stage=0;stage<kHidden/128;++stage){
        const Vector128* wt519=wp519+stage*18432;
        const Vector128 set519[4]={wt519[0],wt519[256],wt519[9216],wt519[9472]};
        uint32_t column_exponents[4];
        const int group_column=((n/128)*64+(threadIdx.x/64)*16+lane%16)*4;
        const auto* src=weight.scale+((unsigned(expert)*40+stage)*18432+group_column*4);
        __builtin_memcpy(column_exponents,__builtin_assume_aligned(src,16),16);
        static_assert(Tiles==4);
        const unsigned xx344=lane/16;
        const unsigned rr344=(lane<rows)?lane%16:0u;
        const auto* one344=reinterpret_cast<const uint8_t*>(input)
           +(xx344*40u+(unsigned(stage)&~1u))*2112u+2048u;
        const unsigned packed344=reinterpret_cast<const unsigned*>(one344)[rr344];
        asm volatile("":::"memory");
        __builtin_mxc_arrive_gvmcnt(4);
        __syncthreadshared();
        #pragma unroll
        for(int g=0;g<4;++g) column_exponents[g]+=0x04040404u;
        Words a[Tiles][4]{};
        #pragma unroll
        for(int t=0;t<Tiles;++t){
            const auto* data=reinterpret_cast<const uint8_t*>(input)+size_t(t)*(kHidden/128)*2112;
            const auto* slab=data+stage*(16*128+16*sizeof(unsigned));
            const unsigned dual=__shfl_sync(__activemask(),packed344,t*16+lane%16,64);
            const unsigned factor=(dual>>((stage&1)*16))<<23;
            units[t]=factor;
            const auto lo344=slots520[stage&1][t][0][lane];
            const auto hi344=slots520[stage&1][t][1][lane];
            __builtin_memcpy(&a[t][0],&lo344,16);
            __builtin_memcpy(&a[t][2],&hi344,16);
        }
        #pragma unroll
        for(int step596=0;step596<4;++step596){
            constexpr int order596[4]={0,3,1,2};
            const int f=order596[step596];
            #pragma unroll
            for(int g=0;g<4;++g){
                const unsigned pair=column_exponents[g]>>(16*(f>>1));
                if(step596==0 && g==2 && stage<39){
#if MEGAMOE_VERIFY_ROWS == 32 || MEGAMOE_VERIFY_ROWS == 64 || MEGAMOE_VERIFY_ROWS == 128
                    load520(stage+1,0);
                }
                if(step596==1 && g==0 && stage<39){
                    load520(stage+1,1);
#else
                    load520(stage+1,0);asm volatile("":::"memory");
                }
                if(step596==1 && g==0 && stage<39){
                    load520(stage+1,1);asm volatile("":::"memory");
#endif
                }
                const auto b=decode_two_scales(set519[f][g],pair,(f&1)!=0);
                #pragma unroll
                for(int t=0;t<Tiles;++t)
                    acc.fragments[t][f]=__builtin_mxc_mma_16x16x32f8(b,a[t][g],acc.fragments[t][f]);
            }
            if(step596&1){
                #pragma unroll
                for(int t=0;t<Tiles;++t){
                    rebase(t,units[t],order596[step596-1]);rebase(t,units[t],f);
                }
            }
        }
    }

    static_assert(kHidden==5120 && sizeof(Vector128)==16 && sizeof(float[2][4][16])<=8192);
    return acc;
    }
}

__device__ bool linear1(
    const Buffers& b, Task task, KernelStorage& kernel_storage,
    const Poll& poll, int& ok, int& shared_rows) {
    if(task.n_tile%2) return true;
    const int slots = b.args.shape.ring_slots;
    const int slot = task.block % slots;
    const int generation = task.block / slots;
    auto& ring = b.ring[slot];
    if (!block_wait(&ring.l1_ready, generation + 1, poll, Failure::L1Ready, ok))
        return false;
    const int rows = rows_in_block(b, task.block, shared_rows);
    const auto* input=b.activation+size_t(slot)*kPoolBlockM*(kHidden/128)*66;
    const int column=task.n_tile*kTileN;
    unsigned tid112=threadIdx.x;asm volatile("" : "+r"(tid112));const int lane=tid112%kWaveSize;
    auto& wave_peak = *reinterpret_cast<float (*)[2][4][16]>(&kernel_storage);
    auto calculate=[&](auto tile_count,auto full) {
        constexpr int T=decltype(tile_count)::value;
        auto acc=project_fragment_tile<T,decltype(full)::value>(input,b.args.gateup,rows,task.expert,column,lane,kernel_storage);
        if (generation && !block_wait(&ring.l2_empty,generation*kLinear2Tiles,poll,Failure::L2Reuse,ok)) return false;
        unsigned sid112=threadIdx.x;
        asm volatile("" : "+r"(sid112));
        const int rlane=sid112%kWaveSize;
        const int wave112=__builtin_mxc_readfirstlane(int(sid112/64));
        for(int t=0;t<T;++t) {
            int row=t*kTileM+rlane%kTileM;
            const int r=rlane%16, wave=wave112;
            const bool valid=row<rows;
            const float weight=valid ? b.weight[slot*kPoolBlockM+row]*b.expert_route_scale : 0.f;
            PackedBf16 val[2];
            float peak=1.e-4f;
            #pragma unroll
            for(int part=0;part<2;++part){
                val[part].bits=weighted_swiglu(acc.fragments[t][part],acc.fragments[t][part+2],weight,b.args.shape.clamp);
                #pragma unroll
                for(int i=0;i<4;++i) {
                    unsigned val16=unsigned(val[part].bits>>(16*i))&0x7fffu;
                    peak=__uint_as_float(__float_as_uint(peak)>(val16<<16)?__float_as_uint(peak):(val16<<16));
                }
            }
            #pragma unroll
            for(int delta=16;delta<=32;delta*=2)
                peak=fmaxf(peak,__shfl_xor_sync(__activemask(),peak,delta,64));
            if(rlane<16)wave_peak[t&1][wave][r]=peak;
            __syncthreads();
            float max128=1.e-4f;
            #pragma unroll
            for(int j=0;j<4;++j)max128=fmaxf(max128,wave_peak[t&1][j][r]);
            const unsigned bits128=__float_as_uint(max128);
            const int exp=int(bits128>>23)-135+((bits128&0x7fffffu)>0x600000u);
            const float inv=__uint_as_float(unsigned(127-exp)<<23);
            #pragma unroll
            for(int part=0;part<2;++part){
                if(!valid)continue;
                const int k=column+wave*16+(rlane/16)*4+part*kTileN;
                const int g=(k%128)/32;
                const int in_group=k%32;
                auto* block=reinterpret_cast<uint8_t*>(b.hidden)
                    +((size_t(slot)*(kPoolBlockM/16)+t)*(kIntermediate/128)+k/128)*2112;
                auto* dst=block+((in_group/8)*16+r)*32+g*8+in_group%8;
                using Scaled4=float __attribute__((ext_vector_type(4)));
                const Scaled4 z={float(val[part].bf16[0])*inv,float(val[part].bf16[1])*inv,
                                 float(val[part].bf16[2])*inv,float(val[part].bf16[3])*inv};
                const uint32_t word=__builtin_mxc_cvt_pk4_f32tof8_cfg(z,
                    _MACA_FROUND_TO_NEAREST_EVEN,_MACA_DENORMAL_FLUSH_NONE,
                    _MACA_SRC_NO_MODIFIER,false,true);
                if constexpr(T<=1) {
                    const unsigned other=__shfl_xor_sync(__activemask(),word,16,64);
                    if (!(rlane&16)){
                        const uint32_t words[2]={word,other};
                        __builtin_memcpy(__builtin_assume_aligned(dst,8),words,8);
                    }
                }else{
                    *reinterpret_cast<uint32_t*>(dst)=word;
                }
                if((k&127)==0) reinterpret_cast<uint32_t*>(block+2048)[r]=uint32_t(exp+123)<<23;
            }

        }
        return true;
    };
    const bool done=
        rows>48?calculate(std::integral_constant<int,4>{},std::false_type{}):

        rows>32?calculate(std::integral_constant<int,3>{},std::false_type{}):
        rows>16?calculate(std::integral_constant<int,2>{},std::false_type{}):
        calculate(std::integral_constant<int,1>{},std::false_type{});
    if(!done) return false;
    finish_writes();
    if(threadIdx.x==0) {
        atomicXor(&ring.l2_ready,Mask{3}<<task.n_tile);
        if(b.control.pool_blocks>slots) {
            __builtin_mxc_fence(__ATOMIC_RELEASE,"device");
            atomicAdd(&ring.l1_empty,2u);
        }
    }
    return true;
}

struct AwaitL2Stage {
    const Buffers& buffers;
    const RingState& ring;
    int generation;
    const Poll& poll;
#if MEGAMOE_L2_MASK_CACHE
    Mask& snapshot;
    mutable Mask pending = kL2Full;
    __device__ __forceinline__ bool operator()(int base_k) const {
        const bool ready = wait_l2_stage_cached(ring, generation, base_k, poll, pending, snapshot);
        if (base_k == 0 && ready)
            mark<Phase::Linear2Begin, true>(buffers);
        return ready;
    }
#else
    int& ok;
    __device__ __forceinline__ bool operator()(int base_k) const {
        const bool ready = wait_l2_stage(ring, generation, base_k, poll, ok);
        if (base_k == 0 && ready)
            mark<Phase::Linear2Begin, true>(buffers);
        return ready;
    }
#endif
};

template<bool Short>
__device__ bool linear2(
    const Buffers& b, Task task, KernelStorage& storage,
    const Poll& poll, Counter epoch, int& ok, int& shared_rows) {
    static_assert(kLinear2Tiles%2==0);
#if MEGAMOE_SHORT_W2_N256 || MEGAMOE_RETURN_SHADOW
#error incompatible tile configuration
#endif
    if(task.n_tile%1)return true;
    const int slots = b.args.shape.ring_slots;
    const int slot = task.block % slots;
    const int generation = task.block / slots;
    auto& ring = b.ring[slot];
#if MEGAMOE_SHORT_W2_N256
    static_assert(MEGAMOE_BLOCK_M32 && MEGAMOE_L2_N192 && MEGAMOE_TILE_METADATA);
    static_assert(!MEGAMOE_RETURN_SHADOW && !MEGAMOE_AUDIT_FAULTS);
    constexpr int short_tasks = kHidden / 256;
    static_assert(kHidden % 256 == 0 && short_tasks < kLinear2Tiles);
    // Tile metadata is published with started and remains immutable this epoch.
    // Twenty real tasks cover all columns; seven logical tasks are empty.
    if (b.metadata()[task.block].rows <= kTileM && task.n_tile >= short_tasks)
        return true;
#endif
    ProjectionTiming tail_timing;
    ProjectionTiming* timing = nullptr;
#if MEGAMOE_TRACE_PHASES && !MEGAMOE_TRACE_BOUNDARIES_ONLY
    if (threadIdx.x == 0 && task.block >= b.control.pool_blocks - 2)
        timing = &tail_timing;
#endif
    const auto ready_start = ProjectionTiming::begin(timing);
    // L1 issue order protects worker progress; ring readiness identifies
    // the right generation before interpreting its alternating L2 bits.
    if (b.control.pool_blocks>slots) {
        if (!block_wait(&b.control.linear1, (task.block + 1) * kLinear1Tiles, poll, Failure::L1Issued, ok))
            return false;
        if (!block_wait(&ring.l1_ready, generation + 1, poll, Failure::L1Ready, ok))
            return false;
    }
    ProjectionTiming::add<&ProjectionTiming::ready>(timing, ready_start);
    const int rows = rows_in_block(b, task.block, shared_rows);
    const auto* input = b.hidden + size_t(slot)*kPoolBlockM*(kIntermediate/128)*66;
#if MEGAMOE_L2_MASK_CACHE
    __shared__ Mask snapshot;
    const AwaitL2Stage ready{b, ring, generation, poll, snapshot};
#else
    const AwaitL2Stage ready{b, ring, generation, poll, ok};
#endif
    // Readers hold their slot until the last W2 epilogue releases it.
    if(task.n_tile&1){__syncthreads();return true;}
    const Mask expected=(generation&1)?0:kL2Full;
    if(threadIdx.x==0) {
        ok=1;
        while((load_acquire(&ring.l2_ready)&kL2Full)!=expected) {
            if(!poll.alive(Failure::L2Ready)){ok=0;break;}
        }
    }
    __syncthreads();
    if(!ok)return false;
    mark<Phase::Linear2Begin,true>(b);
    static_assert(kLinear2TileN==128 && kPoolRowTiles==4);
    const auto& w=b.args.down;
    const int tile_start=__builtin_mxc_readfirstlane(int(task.n_tile&~1));
    const int stripe_rows=__builtin_mxc_readfirstlane(int(rows));
    const int e101=__builtin_mxc_readfirstlane(int(task.expert));
    const int s101=__builtin_mxc_readfirstlane(int(slot));
    constexpr int row_base=0;
    auto wide_compute=[&](auto count){
        constexpr int T=decltype(count)::value;
        unsigned tid=threadIdx.x;
        asm volatile("" : "+r"(tid));
        const int wave=__builtin_mxc_readfirstlane(tid/64),li=tid%64,sub=li/16;
        Accumulator accum[T][4]{};
        const int c=tile_start*128,br=wave*16+li%16;
        static_assert(kPoolBlockM==64 && kIntermediate==2304);
        const auto* const hidden41=reinterpret_cast<const uint8_t*>(b.hidden);
#if MEGAMOE_VERIFY_ROWS == 512
        constexpr bool cache141=false;
#else
        constexpr bool cache141=T>=3;
#endif
        static_assert(4*256*sizeof(Vector128)<=sizeof(KernelStorage));
        auto* const stash141=reinterpret_cast<Vector128*>(&storage);
        auto fetch141=[&](unsigned phase,unsigned u){
            const auto* base141=reinterpret_cast<const Vector128*>(w.weight)
                +(((unsigned(e101)*18+phase)*5120+c+16*wave)*4+li);
            copy_b128_to_lds(stash141+(256*u+tid),reinterpret_cast<uintptr_t>(base141+256*u),true);
        };
        if constexpr(cache141){
            #pragma unroll
            for(int u=0;u<4;++u)fetch141(0,u);
        }
        for(int stage=0;stage<kIntermediate/128;++stage){
            const auto* s105=reinterpret_cast<const uint32_t*>(w.scale);
            const unsigned paired_exponents=s105[
              ((unsigned(e101)*18+stage)*4+sub)*1280+(c/256)*64+br]+0x04040404u;
            Words a[T][4]{};
            uint32_t scale_bytes[T]{};
            // Only the final 16-row piece can contain padding.
            #pragma unroll
            for(int t=0;t<T;++t) {
                const int source_row=(t+1<T || t*16+li%16<stripe_rows)?li%16:0;
                const auto* block=hidden41
                    +((unsigned(s101)*(kPoolBlockM/16)+t+row_base/16)*(kIntermediate/128)+stage)*2112;
                const void* row267=block+unsigned(sub*16+source_row)*32u;
                const auto l267=__builtin_mxc_ldg_b128((void*)row267,0,-1,true,true,false,false);
                const auto h267=__builtin_mxc_ldg_b128((void*)row267,16,-1,true,true,false,false);
                __builtin_memcpy(&a[t][0],&l267,16);
                __builtin_memcpy(&a[t][2],&h267,16);
                if constexpr(T==1)scale_bytes[t]=reinterpret_cast<const uint32_t*>(block+2048)[source_row];
            }
            if constexpr(T>1){
                const int tt=sub<T?sub:0;
                const int sr=(tt*16+li%16<stripe_rows)?li%16:0;
                const auto* sc267=hidden41+((unsigned(s101)*4+tt)*18+stage)*2112+2048;
                const uint32_t one267=reinterpret_cast<const uint32_t*>(sc267)[sr];
                #pragma unroll
                for(int t=0;t<T;++t)
                    scale_bytes[t]=__shfl_sync(__activemask(),one267,16*t+li%16,64);
            }

            const auto* ptr=reinterpret_cast<const Vector128*>(w.weight)
                    +(((unsigned(e101)*18+stage)*5120+c+16*wave)*4+li);

            static_assert(kTileN==64 && kLinear2TileN==2*kTileN);
            if constexpr(cache141){
                asm volatile("":::"memory");
                __builtin_mxc_arrive_gvmcnt(0);
                __syncwarp();
            }
            Vector128 burst107[4];
#if MEGAMOE_VERIFY_ROWS == 512
            if constexpr(T<=4) {
#else
            if constexpr(T<3) {
#endif
                #pragma unroll
                for(int j=0;j<4;j++)burst107[j]=ptr[j*256];
            }
            asm volatile("":::"memory");
            if constexpr(T<=2){
            Accumulator carry268[T]{};
            auto consume268=[&](int last){
                #pragma unroll
                for(int t=0;t<T;++t){
                    const float sc128=__uint_as_float(scale_bytes[t]);
                    using F2=__NATIVE_VECTOR__(2,float);
                    const F2 factor{sc128,sc128};
                    const auto old=accum[t][last];
                    auto lo=__builtin_mxc_pk_fma_f32(__builtin_shufflevector(carry268[t],carry268[t],0,1),factor,
                                                    __builtin_shufflevector(old,old,0,1));
                    auto hi=__builtin_mxc_pk_fma_f32(__builtin_shufflevector(carry268[t],carry268[t],2,3),factor,
                                                    __builtin_shufflevector(old,old,2,3));
                    accum[t][last]=__builtin_shufflevector(lo,hi,0,1,2,3);
                }
            };
            #pragma unroll
            for(int q=0;q<4;++q){
                Vector128 packed;
                if constexpr(cache141)packed=stash141[256*q+tid];
#if MEGAMOE_VERIFY_ROWS == 512
                else if constexpr(T<=4) packed=burst107[q];
#else
                else if constexpr(T<3) packed=burst107[q];
#endif
                else { packed=ptr[q*256];if(q&1)asm volatile("":::"memory"); }
                if constexpr(cache141){
                    if((q+1)%2==0 && stage<17){
                        asm volatile(""::"r"(packed[0]),"r"(packed[1]),"r"(packed[2]),"r"(packed[3]):"memory");
                        asm volatile("":::"memory");
                        __syncwarp();
                        __builtin_mxc_arrive_bsmcnt(0);
                        asm volatile("":::"memory");
                        #pragma unroll
                        for(int u=q+1-2;u<q+1;++u)fetch141(stage+1,u);
                    }
                }
                Accumulator sums[T]{};
                #pragma unroll
                for(int g=0;g<4;++g){
                    const unsigned pair=__shfl_sync(__activemask(),paired_exponents,16*g+li%16,64);
                    const auto weight=decode_two_scales(packed[g],pair>>(16*(q>>1)),(q&1)!=0);
                    #pragma unroll
                    for(int t=0;t<T;++t)
                        sums[t]=__builtin_mxc_mma_16x16x32f8(weight,a[t][g],sums[t]);
                    if(q>0 && g==1)consume268(q-1);
                }
                #pragma unroll
                for(int t=0;t<T;++t)carry268[t]=sums[t];
            }
            consume268(3);
            }else{
            #pragma unroll
            for(int q=0;q<4;++q){
                Vector128 packed;
                if constexpr(cache141)packed=stash141[256*q+tid];
#if MEGAMOE_VERIFY_ROWS == 512
                else if constexpr(T<=4) packed=burst107[q];
#else
                else if constexpr(T<3) packed=burst107[q];
#endif
                else { packed=ptr[q*256];if(q&1)asm volatile("":::"memory"); }
                if constexpr(cache141){
                    if((q+1)%2==0 && stage<17){
                        asm volatile(""::"r"(packed[0]),"r"(packed[1]),"r"(packed[2]),"r"(packed[3]):"memory");
                        asm volatile("":::"memory");
                        __syncwarp();
                        __builtin_mxc_arrive_bsmcnt(0);
                        asm volatile("":::"memory");
                        #pragma unroll
                        for(int u=q+1-2;u<q+1;++u)fetch141(stage+1,u);
                    }
                }
                Accumulator sums[T]{};
                #pragma unroll
                for(int g=0;g<4;++g){
                    const unsigned pair=__shfl_sync(__activemask(),paired_exponents,16*g+li%16,64);
                    const auto weight=decode_two_scales(packed[g],pair>>(16*(q>>1)),(q&1)!=0);
                    #pragma unroll
                    for(int t=0;t<T;++t)
                        sums[t]=__builtin_mxc_mma_16x16x32f8(weight,a[t][g],sums[t]);
                }
                #pragma unroll
                for(int t=0;t<T;++t){
                    const float sc128=__uint_as_float(scale_bytes[t]);
                    using F2=__NATIVE_VECTOR__(2,float);
                    const F2 factor{sc128,sc128};
                    const auto old=accum[t][q];
                    auto lo=__builtin_mxc_pk_fma_f32(__builtin_shufflevector(sums[t],sums[t],0,1),factor,
                                                    __builtin_shufflevector(old,old,0,1));
                    auto hi=__builtin_mxc_pk_fma_f32(__builtin_shufflevector(sums[t],sums[t],2,3),factor,
                                                    __builtin_shufflevector(old,old,2,3));
                    accum[t][q]=__builtin_shufflevector(lo,hi,0,1,2,3);
                }
            }
            }
        }
        if constexpr(cache141)__syncthreads();
        auto* tiles=reinterpret_cast<uint64_t*>(&storage);
        static_assert(sizeof(KernelStorage)>=2*1024*sizeof(uint64_t));
        unsigned writeid=threadIdx.x;
        asm volatile("" : "+r"(writeid));
        const int wl=writeid%64,ww=writeid/64;
        #pragma unroll
        for(int a0=0;a0<T;a0+=2){
            #pragma unroll
            for(int t=0;t<2;++t){
                const int row=t*16+(wl%16);
                if(a0+t<T && a0*16+row<stripe_rows){
                    #pragma unroll
                    for(int part=0;part<4;++part){
                        PackedBf16 packed;
                        #pragma unroll
                        for(int j=0;j<4;++j)packed.bf16[j]=static_cast<__bf16>(accum[a0+t][part][j]);
                        const int v=part*8+2*ww+(wl>>5);
                        tiles[t*1024+v*32+((wl&31)^(v&15))]=packed.bits;
                    }
                }
            }
            __syncthreads();
            for(int i=writeid;i<min(32,stripe_rows-a0*16)*32;i+=256){
        const int row=i/32,vec=i%32;
        uintptr_t address;
#if MEGAMOE_VERIFY_ROWS == 512
        __builtin_memcpy(&address,b.source+__builtin_mxc_readfirstlane(int(task.block))*kPoolBlockM+a0*16+row,sizeof(address));
#else
        __builtin_memcpy(&address,b.source+task.block*kPoolBlockM+a0*16+row,sizeof(address));
#endif
        if(!address){atomicCAS(poll.error,0u,static_cast<Counter>(Failure::BadSource));continue;}
        auto* dst=reinterpret_cast<uint16_t*>(address);
        const auto* base=reinterpret_cast<const uint64_t*>(&storage)+(row/16)*1024+vec*32+((row&15)^(vec&15));
        uint64_t halves[2]={base[0],base[16]};
        Vector128 data;__builtin_memcpy(&data,halves,16);
        __builtin_nontemporal_store(data,reinterpret_cast<Vector128*>(dst+tile_start*128+vec*8));
    }

            if(a0+2<T)__syncthreadshared();
        }
    };
    if(stripe_rows>48)wide_compute(std::integral_constant<int,4>{});
    else if(stripe_rows>32)wide_compute(std::integral_constant<int,3>{});
    else if(stripe_rows>16)wide_compute(std::integral_constant<int,2>{});
    else if(stripe_rows>0)wide_compute(std::integral_constant<int,1>{});
    if(!block_ok(__builtin_nontemporal_load(poll.error)==0,ok))return false;
    mark<Phase::Linear2End>(b);
    if(!threadIdx.x && b.control.pool_blocks>slots){
        __builtin_mxc_fence(__ATOMIC_RELEASE,"device");
        atomicAdd(&ring.l2_empty,2u);
    }
    return true;
}

template<bool Gate>
__device__ __forceinline__ void tiny_project(const Fp8Projection& w, const uint8_t* x, const float* scales,
    int panel, int rows, int start, Accumulator (&out)[Gate?4:2]) {
    constexpr int K=Gate?5120:2304, N=Gate?4608:5120;
    const int lane=threadIdx.x%64, wave=threadIdx.x/64, r=lane%16, sub=lane/16;
    const int valid=r+start<rows?r+start:0;
    #pragma unroll 1
    for(int stage=0;stage<K/128;++stage){
        Words av[4];
        __builtin_memcpy(av,__builtin_assume_aligned(x+valid*K+stage*128+sub*32,16),32);
#if MEGAMOE_VERIFY_ROWS == 16
        const float s41=scales[stage*rows+valid];
        const float sx=Gate?__uint_as_float((__float_as_uint(s41)&255u)<<23):s41;
#else
        const float sx=scales[stage*rows+valid];
#endif
        #pragma unroll
        for(int part=0;part<(Gate?4:2);++part) {
            const int n=(panel+18*(part/2))*128+(part%2)*64+wave*16+r;
            Words bv[4];
            __builtin_memcpy(bv,__builtin_assume_aligned(w.weight+n*K+stage*128+sub*32,16),32);
            Accumulator sum{};
            #pragma unroll
            for(int k=0;k<4;++k)sum=__builtin_mxc_mma_16x16x32f8(bv[k],av[k],sum);
            const float factor=sx*w.scale[stage*(N/128)+panel+18*(part/2)];
            #pragma unroll
            for(int j=0;j<4;++j)out[part][j]=fmaf(sum[j],factor,out[part][j]);
        }
    }
}

__device__ __forceinline__ void tiny_gate(const SharedKernelArgs& shared,const uint8_t* x,const float* scale,
        uint8_t* q2,int rows,int panel,float clamp,KernelStorage& scratch,int start) {
    auto& maxima=*reinterpret_cast<float (*)[8][16]>(&scratch);
    const int lane=threadIdx.x%64,wave=threadIdx.x/64,r=lane%16,sub=lane/16;
    Accumulator accum[4]{};
    tiny_project<true>(shared.gate_up,x,scale,panel,rows,start,accum);
    PackedBf16 val[2];
    #pragma unroll
    for(int p=0;p<2;++p) {
        val[p].bits=weighted_swiglu(accum[p],accum[p+2],1.f,clamp);
        float peak=1.e-4f;
        #pragma unroll
        for(int j=0;j<4;++j)peak=fmaxf(peak,fabsf(float(val[p].bf16[j])));
        peak=fmaxf(peak,__shfl_xor_sync(__activemask(),peak,16,64));
        peak=fmaxf(peak,__shfl_xor_sync(__activemask(),peak,32,64));
        if(lane<16)maxima[p*4+wave][r]=peak;
    }
    __syncthreads();
    if(start+r<rows) {
        float peak=1.e-4f;
        #pragma unroll
        for(int v=0;v<8;++v)peak=fmaxf(peak,maxima[v][r]);
        const unsigned ab=__float_as_uint(peak);
        const int exp=int(ab>>23)-135+((ab&0x7fffffu)>0x600000u);
        const float inv=__uint_as_float(unsigned(127-exp)<<23);
        if(threadIdx.x<16)shared.hidden_scales[panel*rows+start+r]=__uint_as_float(unsigned(127+exp)<<23);
        for(int p=0;p<2;++p) {
            using F4=float __attribute__((ext_vector_type(4)));
            F4 v={float(val[p].bf16[0])*inv,float(val[p].bf16[1])*inv,
                  float(val[p].bf16[2])*inv,float(val[p].bf16[3])*inv};
            const uint32_t word=__builtin_mxc_cvt_pk4_f32tof8_cfg(v,_MACA_FROUND_TO_NEAREST_EVEN,
                      _MACA_DENORMAL_FLUSH_NONE,_MACA_SRC_NO_MODIFIER,false,true);
            *reinterpret_cast<uint32_t*>(q2+(start+r)*2304+panel*128+p*64+wave*16+sub*4)=word;
        }
    }
}

__device__ __forceinline__ Counter* tiny_ready(const SharedKernelArgs& shared,int rows){
    return reinterpret_cast<Counter*>(shared.hidden_scales+18*rows);
}

__device__ __forceinline__ void tiny_down(const SharedKernelArgs& shared,const uint8_t* q2,int rows,int panel,int start) {
    Accumulator accum[2]{};
    tiny_project<false>(shared.down,q2,shared.hidden_scales,panel,rows,start,accum);
    const int lane=threadIdx.x%64,wave=threadIdx.x/64,r=lane%16,sub=lane/16;
    if(start+r<rows) {
        for(int p=0;p<2;++p){
            PackedBf16 v;
            for(int j=0;j<4;++j)v.bf16[j]=static_cast<__bf16>(accum[p][j]);
            auto* y=reinterpret_cast<__bf16*>(shared.hidden)+(start+r)*5120+panel*128+p*64+wave*16+sub*4;
            *reinterpret_cast<uint64_t*>(y)=v.bits;
        }
    }
    finish_writes();
    if(threadIdx.x==0)arrive(tiny_ready(shared,rows));
}

#if MEGAMOE_MCTLASS_SHARED
__device__ __forceinline__ void combine(const Buffers& b, Counter epoch, const Poll& poll, int& ok,
                                       const SharedKernelArgs& shared) {
#else
__device__ void combine(const Buffers& b, Counter epoch, const Poll& poll, int& ok) {
#endif
    const auto& a = b.args;
    const auto& p = a.shape;
    if(p.tokens<=16 && !block_wait(tiny_ready(shared,p.tokens),40*((p.tokens+15)/16),poll,Failure::InputReady,ok))return;
    const auto* returned = reinterpret_cast<const __bf16*>(b.bank(p.rank, epoch) + b.peer.returned);
#if DS41_EP16_MX_RELAY
    const auto* neighbor = reinterpret_cast<const __bf16*>(
        b.bank(p.rank ^ 1, epoch ^ 1u) + b.peer.returned);
    static_assert(kTopK==6 && MEGAMOE_VECTOR_COMBINE==1);
#endif
    const auto& signals = b.signal(p.rank);
    constexpr int chunks = ModelShape::combine_chunks;
    constexpr int width = ModelShape::combine_width;
    static_assert(width % kTileThreads == 0);
#if MEGAMOE_VECTOR_COMBINE == 2
    uint32_t acquired_owners = 0;
#endif
    static_assert(width==1024 && chunks==5 && kHidden==5120);
    constexpr int bundles=1;
    for(int ticket=blockIdx.x-1;ticket<p.tokens*bundles;ticket+=gridDim.x-1){
        mark<Phase::CombineWaitBegin,true>(b);
        const int token=ticket/bundles;
        const int left=(ticket%bundles)*5;
        const int end=min(5,left+5);
        if(token>=b.live_rows){
            for(int tile=left;tile<end;++tile)
                *reinterpret_cast<uint64_t*>(a.output+size_t(token)*kHidden+tile*width+4*threadIdx.x)=0;
            continue;
        }
        bool ready = true;
        int active = 0;
        static_assert(kTopK==6);
        if(threadIdx.x<64){
            const unsigned lane=threadIdx.x;
            const int logical=lane<kTopK?int(a.experts[token*kTopK+lane]):-1;
            const int expert=unsigned(logical)<384?int(b.placement[logical]):-1;
            const unsigned mask=unsigned(__ballot_sync(__activemask(),expert>=0));
#if DS41_EP16_MX_RELAY
            bool paired = false;
            if (expert >= 0) {
                const int index = expert / p.local_experts + 16 * int(epoch & 1u);
                Counter stamp;
                while ((stamp = load_acquire(signals.returned + index)) < epoch) {
                    if (!poll.alive(Failure::ReturnReady)) {
                        ready = false;
                        break;
                    }
                }
                paired = stamp > epoch;
            }
#else
            if(expert>=0)
                ready=wait_count(signals.returned+expert/p.local_experts,epoch,poll,Failure::ReturnReady);
#endif
            const unsigned failed=unsigned(__ballot_sync(__activemask(),!ready));
#if DS41_EP16_MX_RELAY
            // Read after the original writer's ready signal, without a second dispatch.
            const bool via = paired && expert >= 0 && use_mx_peer(p.rank, expert / p.local_experts);
            const unsigned remote=unsigned(__ballot_sync(__activemask(),via));
            if (!lane) ok = failed ? -1 : int(mask | (remote << 8));
#else
            if(!lane)ok=failed?-1:int(mask);
#endif
        }
#if MEGAMOE_VECTOR_COMBINE
        if constexpr (kTopK == 32) {
            // The 32nd route owns bit 31. Broadcast failure separately
            // before reading any payload, preserving the full route mask.
            if (__syncthreads_or(!ready))
                return;
            active = reinterpret_cast<const uint32_t&>(ok);
            __syncthreads();
        } else {
            __syncthreads();
            active = ok;
            __syncthreads();
            if (active < 0)
                return;
        }
#else
        if (!block_ok(ready, ok))
            return;
#endif
#if MEGAMOE_MCTLASS_SHARED
        const int shared_block = token / kMctlassBlockRows;
        auto& shared_state = mctlass_state(shared, shared_block);

#endif
#if DS41_EP16_MX_RELAY
        const unsigned via_mask = unsigned(active) >> 8;
        active &= 63;
#endif
        mark<Phase::CombineBegin, true>(b);
        #pragma unroll 1
        for(int tile=left;tile<end;++tile){
        auto* output = reinterpret_cast<__bf16*>(a.output) + size_t(token) * kHidden;
        const int col = tile*width + threadIdx.x * 4;
        if constexpr (kHidden % width != 0) {
            if (col >= kHidden)
                continue;
        }
        PackedBf16 result;
        float routed_sum[4]{};
#if MEGAMOE_VECTOR_COMBINE
        float sum[4]{};
        if(active==63) {
            #pragma unroll
            for(int route=0;route<6;++route){
#if DS41_EP16_MX_RELAY
                const auto* ptr = ((via_mask >> route) & 1u ? neighbor : returned)
                    + size_t(token*6+route) * kHidden + col;
#else
                const auto* ptr=returned+size_t(token*6+route)*kHidden+col;
#endif
                PackedBf16 v;
                __builtin_memcpy(&v.bits,__builtin_assume_aligned(ptr,8),8);
                #pragma unroll
                for(int i=0;i<4;++i)sum[i]+=float(v.bf16[i]);
            }
        } else {
        #pragma unroll
        for (int route = 0; route < kTopK; ++route) {
            if (active & (ModelShape::CombineRoutes{1} << route)) {
                const int edge = token * kTopK + route;
#if DS41_EP16_MX_RELAY
                const auto* src = ((via_mask >> route) & 1u ? neighbor : returned)
                    + size_t(edge) * kHidden + col;
#else
                const auto* src = returned + size_t(edge) * kHidden + col;
#endif
                PackedBf16 value;
                __builtin_memcpy(&value.bits, __builtin_assume_aligned(src, 8), sizeof(value.bits));
#if MEGAMOE_EP16_M48_PROFILE
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    sum[i] += float(value.bf16[i]);
#else
#if MEGAMOE_ROUTE_WEIGHT_IN_COMBINE
                // Match DeepEP: weight each returned BF16 value in the FP32 reduction.
                const float weight = a.routing_weight[edge];
#endif
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
#if MEGAMOE_ROUTE_WEIGHT_IN_COMBINE
                    sum[i] = fmaf(static_cast<float>(value.bf16[i]), weight, sum[i]);
#else
                    sum[i] += static_cast<float>(value.bf16[i]);
#endif
                }
#endif
            }
        }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            routed_sum[i]=sum[i];
#else
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float sum = 0;
            #pragma unroll
            for (int route = 0; route < kTopK; ++route) {
                const int edge = token * kTopK + route;
#if MEGAMOE_EP16_M48_PROFILE
                if (a.experts[edge] >= 0)
                    sum += float(returned[size_t(edge) * kHidden + col + i]);
#else
                if (a.experts[edge] >= 0) {
                    const float value = static_cast<float>(returned[size_t(edge) * kHidden + col + i]);
#if MEGAMOE_ROUTE_WEIGHT_IN_COMBINE
                    sum = fmaf(value, a.routing_weight[edge], sum);
#else
                    sum += value;
#endif
                }
#endif
            }
            routed_sum[i]=sum;
        }
#endif
#if MEGAMOE_MCTLASS_SHARED
        const int block_rows = mctlass_rows_in_block(p.tokens, shared_block);
        const int row = token % kMctlassBlockRows;
        const size_t offset = (size_t(col / kMctlassPanel) * block_rows + row) * kMctlassPanel
                            + col % kMctlassPanel;
        PackedBf16 local;
        local.bits = *reinterpret_cast<const uint64_t*>(reinterpret_cast<const __bf16*>(shared.hidden) + size_t(token)*kHidden + col);
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            result.bf16[i] = static_cast<__bf16>(float(local.bf16[i])+routed_sum[i]);
#endif
        *reinterpret_cast<uint64_t*>(output + col) = result.bits;
        }
        mark<Phase::CombineEnd>(b);
    }
    finish_writes();
    if (threadIdx.x == 0)
        arrive(&b.control.workers_combined);
}

#if MEGAMOE_MCTLASS_SHARED
#if MEGAMOE_EP16_M48_PROFILE
struct ReadyRingTask {
    Task task;
    bool down;
};

__device__ __forceinline__ bool use_ready_ring(const Buffers& b) {
    const auto& shape = b.args.shape;
    const int blocks = b.control.pool_blocks;
    if (!bounded_m48_shape(shape) || blocks <= shape.ring_slots)
        return false;
    return true;
}

__device__ __forceinline__ ReadyRingTask claim_ready_ring(
    const Buffers& b, const Poll& poll, ReadyRingTask& published) {
    if (threadIdx.x == 0) {
        const int slots = b.args.shape.ring_slots;
        auto& control = b.control;
        const Counter up_limit = control.pool_blocks * kLinear1Tiles;
        const Counter down_limit = control.pool_blocks * kLinear2Tiles;
        published = {{-2, 0, 0}, false};
        for (;;) {
            const Counter down = __builtin_nontemporal_load(&control.linear2);
            if (down < down_limit) {
                const int block = down / kLinear2Tiles;
                const auto& ring = b.ring[block % slots];
                // W13 publishes the ready bits before releasing each input
                // credit. The current read cannot get overwritten after the
                // CAS because reuse requires this W2 task's release too.
                if (load_acquire(&ring.l1_empty) >= (block / slots + 1) * kLinear1Tiles &&
                    atomicCAS(&control.linear2, down, down + 1) == down) {
                    published = {{block, b.metadata()[block].expert, int(down % kLinear2Tiles)}, true};
                    break;
                }
            }
            const Counter up = __builtin_nontemporal_load(&control.linear1);
            if (up < up_limit) {
                const int block = up / kLinear1Tiles;
                const int generation = block / slots;
                const auto& ring = b.ring[block % slots];
                // Neither a delayed input nor an older W2 reader may park
                // a worker that could complete the other projection.
                if (load_acquire(&ring.l1_ready) >= generation + 1 &&
                    load_acquire(&ring.l2_empty) >= generation * kLinear2Tiles &&
                    atomicCAS(&control.linear1, up, up + 2) == up) {
                    published = {{block, b.metadata()[block].expert, int(up % kLinear1Tiles)}, false};
                    break;
                }
            } else if (down >= down_limit) {
                published.task.block = -1;
                break;
            }
            if (!poll.alive(Failure::L2Ready))
                break;
        }
    }
    __syncthreads();
    const ReadyRingTask task = published;
    __syncthreads();
    return task;
}

#endif

struct alignas(16) M48SharedStorage {
    // The donor uses CTA-relative LDS offsets starting at zero. Route
    // descriptors and all shared state live after the overlaid GEMM tiles.
    KernelStorage tiles;
    PeerLayout peer_layout;
    WorkLayout work_layout;
    SharedBufferPointers buffer_pointers;
    Counter epoch;
    int ok, rows;
    Task task;
    SharedKernelArgs config;
#if MEGAMOE_EP16_M48_PROFILE
    ReadyRingTask ready_task;
#endif
};
static_assert(MEGAMOE_SHARED_LAYOUT && MEGAMOE_SHARED_POINTERS);
static_assert(offsetof(M48SharedStorage, peer_layout) >= 16384);

template<bool Short,bool Tiny=false>
__device__ __forceinline__ void persistent_body(KernelArgs args, SharedKernelArgs shared,const int* valid,const int64_t* placement,const uint8_t* q,const float* scale,uint8_t* q2) {
    __shared__ M48SharedStorage lds;
    auto& peer_layout = lds.peer_layout;
    auto& work_layout = lds.work_layout;
    auto& buffer_pointers = lds.buffer_pointers;
    auto& epoch = lds.epoch;
    auto& ok = lds.ok;
    auto& rows = lds.rows;
    auto& shared_task = lds.task;
    auto& storage = lds.tiles;
    auto& shared_config = lds.config;
#else
__global__ void persistent_megamoe(KernelArgs args) {
#endif
#if MEGAMOE_SHARED_LAYOUT
    // Immutable for the complete invocation. Only the leader constructs the
    // layouts; all roles acquire them before entering their original protocol.
#if !MEGAMOE_MCTLASS_SHARED
    __shared__ PeerLayout peer_layout;
    __shared__ WorkLayout work_layout;
#if MEGAMOE_SHARED_POINTERS
    __shared__ SharedBufferPointers buffer_pointers;
#endif
#endif
    if (threadIdx.x == 0) {
        peer_layout = PeerLayout(args.shape);
        work_layout = WorkLayout(args.shape);
#if MEGAMOE_SHARED_POINTERS
        buffer_pointers.ring = reinterpret_cast<RingState*>(args.work + work_layout.ring);
        buffer_pointers.activation = reinterpret_cast<uint16_t*>(args.work + work_layout.activation);
        buffer_pointers.hidden = reinterpret_cast<uint16_t*>(args.work + work_layout.hidden);
        buffer_pointers.weight = reinterpret_cast<float*>(args.work + work_layout.route_weight);
        buffer_pointers.source = reinterpret_cast<SourceKey*>(args.work + work_layout.sources);
#endif
    }
    __syncthreads();
    Buffers b(args, peer_layout, work_layout
#if MEGAMOE_SHARED_POINTERS
        , buffer_pointers
#endif
    );
#else
    Buffers b(args);
#endif
    b.expert_route_scale=shared.routed_scale;
    b.placement=placement;
    b.live_rows=valid ? max(0,min(args.shape.tokens,*valid)) : args.shape.tokens;
#if !MEGAMOE_MCTLASS_SHARED
    __shared__ Counter epoch;
    __shared__ int ok, rows;
    __shared__ Task shared_task;
    __shared__ KernelStorage storage;
#endif
    if (threadIdx.x == 0) {
        auto& control = b.control;
        // Reject grid or arena layout reuse before touching any epoch
        // state. One owner serializes all eager and captured invocations.
        const Mask expected = workspace_layout_key(args.shape, gridDim.x);
        Mask layout = __builtin_nontemporal_load(&control.launch_layout);
        if (!layout) {
            const Mask previous = atomicCAS(&control.launch_layout, Mask{0}, expected);
            layout = previous ? previous : expected;
        }
        constexpr Counter specialization = workspace_specialization_key(kLinear2TileN);
        Counter compiled = __builtin_nontemporal_load(&control.launch_specialization);
        if (!compiled && layout == expected) {
            const Counter previous = atomicCAS(&control.launch_specialization, 0u, specialization);
            compiled = previous ? previous : specialization;
        }
        epoch = 0;
        if (layout != expected || compiled != specialization) {
            atomicCAS(&control.error, 0u, static_cast<Counter>(Failure::WorkspaceMismatch));
        } else if (!load_acquire(&control.error)) {
            epoch = ++control.cta_epoch[blockIdx.x];
#if MEGAMOE_MCTLASS_SHARED
            shared_config = shared;
#endif
            if (!epoch)
                atomicCAS(&control.error, 0u, static_cast<Counter>(Failure::EpochOverflow));
        }
    }
    __syncthreads();
    if (!epoch)
        return;
    reset_trace(b);
    const Poll poll(&b.control.error);
    const int batchRows=args.shape.tokens;
    constexpr bool useTiny=Tiny;
    auto* countsTiny=useTiny ? tiny_ready(shared,batchRows) : nullptr;
    if(useTiny && !blockIdx.x && !threadIdx.x) {
        countsTiny[0]=countsTiny[1]=0;
        __threadfence();
    }
    if (blockIdx.x == 0 && !prepare_dispatch(b, epoch, poll, ok, storage.route_counts, gridDim.x)) return;
#if MEGAMOE_PARALLEL_INPUT_COPY
    if (blockIdx.x > 0 && blockIdx.x <= 7) {
        // The controller opens the bank only after the previous consumers have acknowledged it.
        if (!block_wait(&b.control.input_copy_epoch, epoch, poll, Failure::InputReady, ok))
            return;

        const int me=args.shape.rank;
        const size_t plane=size_t(args.shape.max_tokens)*5376;
        uint8_t* local=b.bank(me,epoch)+b.peer.input;
#if DS41_EP16_MX_RELAY
        // Use the second input plane in each bank. Each slot has one writer.
        // Plane zero remains local and follows the epoch as before.
        uint8_t* remote = b.bank(me ^ 8, 0u) + b.peer.input + plane;
        uint8_t* companion = b.bank(me ^ 1, 1u) + b.peer.input + plane;
#else
        uint8_t* remote=b.bank(me^8,epoch)+b.peer.input+plane;
#endif
        const int tid=(blockIdx.x-1)*blockDim.x+threadIdx.x;
        const int lane=tid%64;
        for(int row=tid/64;row<b.live_rows;row+=7*blockDim.x/64){
            int logical=lane<kTopK?int(args.experts[row*kTopK+lane]):-1;
            bool send=unsigned(logical)<384 && ((int(b.placement[logical])/24 ^ me)&8);
            const bool cross=__ballot_sync(__activemask(),send)!=0;
#if DS41_EP16_MX_RELAY
            // At most one extra activation copy, independent of number of routes.
            // The existing producer release and input-ready stamp cover both copies.
            const bool need = unsigned(logical) < 384 &&
                use_mx_peer(me, int(b.placement[logical]) / 24);
            const bool mirror = __ballot_sync(__activemask(), need) != 0;
#endif
            const int offset=row*5376;
            #pragma unroll
            for(int i=lane;i<320;i+=64){
                const auto v=__builtin_nontemporal_load(reinterpret_cast<const Vector128*>(q)+row*320+i);
                __builtin_nontemporal_store(v,reinterpret_cast<Vector128*>(local+offset)+i);
                if(cross)__builtin_nontemporal_store(v,reinterpret_cast<Vector128*>(remote+offset)+i);
#if DS41_EP16_MX_RELAY
                if (mirror) __builtin_nontemporal_store(v,reinterpret_cast<Vector128*>(companion+offset)+i);
#endif
            }
            if(lane<kTopK){
                float w=args.routing_weight[row*kTopK+lane];
                reinterpret_cast<float*>(local+offset+5288)[lane]=w;
                if(cross)__builtin_nontemporal_store(w,reinterpret_cast<float*>(remote+offset+5288)+lane);
#if DS41_EP16_MX_RELAY
                if (mirror) __builtin_nontemporal_store(w,reinterpret_cast<float*>(companion+offset+5288)+lane);
#endif
            }
            // Encode changes of scale once on the source rank, keep the K128 grouping.
#if MEGAMOE_VERIFY_ROWS == 16
            const unsigned sf=lane<40?(__float_as_uint(scale[lane*args.shape.tokens+row])&255u):0u;
#else
            const unsigned sf=lane<40?((__float_as_uint(scale[lane*args.shape.tokens+row])>>23)&255u):0u;
#endif
            const unsigned other=__shfl_sync(__activemask(),sf,lane<39?lane+1:39,64);
            const unsigned code=(lane<39?127u+sf-other:sf-4u)&511u;
            const unsigned exp=code|(__shfl_xor_sync(__activemask(),code,1,64)<<16);
            if(lane<40&&!(lane&1)){
                reinterpret_cast<unsigned*>(local+offset+5120)[lane/2]=exp;
                if(cross)__builtin_nontemporal_store(exp,reinterpret_cast<unsigned*>(remote+offset+5120)+lane/2);
#if DS41_EP16_MX_RELAY
                if (mirror) __builtin_nontemporal_store(exp,reinterpret_cast<unsigned*>(companion+offset+5120)+lane/2);
#endif
            }
        }
        // Only signal input_copies_done after every writer has released its stripe.
        __builtin_mxc_fence(__ATOMIC_RELEASE,"system");
        finish_writes();
        if (threadIdx.x == 0)
            arrive(&b.control.input_copies_done);
        if(blockIdx.x==1) {
            if(!block_wait(&b.control.input_copies_done,7,poll,Failure::InputReady,ok))return;
            if(threadIdx.x<16)store_release(&b.signal(threadIdx.x).input[me],epoch);
            __syncthreads();
            mark<Phase::InputPublished>(b);
        }
    }
#endif

    if(useTiny){
        const int slices=(batchRows+15)/16;
        const int worker=int(blockIdx.x)-8;
        const int total=slices*18;
        if(worker>=0 && worker<20) {
            for(int job=worker;job<total;job+=20) {
                tiny_gate(shared,q,scale,q2,batchRows,job%18,args.shape.clamp,storage,(job/18)*16);
                finish_writes();
                if(!block_wait(&b.control.input_copy_epoch,epoch,poll,Failure::InputReady,ok))return;
                if(!threadIdx.x)arrive(countsTiny+1);
            }
            if(!block_wait(&b.control.input_copy_epoch,epoch,poll,Failure::InputReady,ok))return;
            if(!block_wait(countsTiny+1,total,poll,Failure::L1Ready,ok))return;
            for(int job=worker;job<40*slices;job+=20)
                tiny_down(shared,q2,batchRows,job%40,(job/40)*16);
        }
    }
    if (blockIdx.x == 0) {
        if(!pull_activation<Short>(b,epoch,poll,ok))return;

    }


    if (!block_wait(&b.control.started, epoch, poll, Failure::InputReady, ok) ||
        !block_ok(__builtin_nontemporal_load(poll.error) == 0, ok))
        return;
#if MEGAMOE_VERIFY_ROWS == 32
    if (blockIdx.x > 0 && blockIdx.x < (Short?12:12)) {
#else
    if (blockIdx.x > 0 && blockIdx.x < (Short?8:4)) {
#endif
        if(!pull_activation<Short>(b,epoch,poll,ok))return;
    }

#if MEGAMOE_MCTLASS_SHARED
    int assisted_up = 0, assisted_down = 0;
#endif
    auto& c = b.control;
#if MEGAMOE_EP16_M48_PROFILE && MEGAMOE_MCTLASS_SHARED
    const bool ready_only = true;
    int warmup_left = (args.shape.tokens==48 || args.shape.tokens==96 || args.shape.tokens==192) ? 1 : l1_warmup(c.pool_blocks, routed_ctas() - kDispatchCtas);
    bool take_up = warmup_left != 0;
    bool up_pending = true;
    while (true) {
        Task task;
        bool down;
        if (ready_only) {
            static_assert(kLinear1Tiles==36 && kLinear2Tiles==40);
            if(threadIdx.x==0) {
                int id=-1, col=0;
                bool d=false;
                if(!Short && c.pool_blocks<=args.shape.ring_slots){
                    const int nb=c.pool_blocks, ns=c.expert_offsets[25];
                    const int tail=ns==nb?0:min(ns,6), front=ns-tail;
                    const int nu=18*nb, nd=20*nb;
                    // One independent ticket per projection, no reused slots on this path.
                    const bool prefer_down=(int(blockIdx.x) < 32) && __builtin_nontemporal_load(&c.linear1) >= 2u*18*5;
                    int u=nu,v=nd;
                    if(prefer_down){
                        v=atomicAdd(&c.linear2,1u);
                        if(v>=nd)u=atomicAdd(&c.linear1,2u)/2;
                    }else{
                        u=atomicAdd(&c.linear1,2u)/2;
                        if(u>=nu)v=atomicAdd(&c.linear2,1u);
                    }
                    if(u<nu){id=u/18+tail;if(id>=nb)id-=nb;col=(u%18)*2;}
                    else if(v<nd){
                    d=true;
                    id=v/20+tail;
                    if(id>=nb)id-=nb;
                    col=2*(v%20);
                }
            }else{
                const int i=atomicAdd(&c.linear1,2u)/2;
                const int nb=c.pool_blocks;
                const int lead=min(nb,Short?7:5);
                const int ns=nb<=args.shape.ring_slots?c.expert_offsets[25]:0;
                const int defer=ns==nb?0:min(ns,Short?7:5);
                if(i<18*lead){id=i/18;col=2*(i%18);}
                else if(i<38*nb){
                    const int left=nb-lead;
                    const int j=i-18*lead;
                    if(j<38*left){
                        const int p=j/38,r=j%38;
                        d=r>=36 || (r%18)>=9;
                        id=d?p:p+lead;
                        col=2*(r>=36?r-18:(r/18*9+(r%9)));
                    }else{
                        d=true;
                        const int z=j-38*left;
                        id=left+z/20;
                        col=2*(z%20);
                    }
                }
                if(id>=0){id+=defer;if(id>=nb)id-=nb;}
            }
            if(d && (c.pool_blocks<=36 || !Short) && c.pool_blocks<=args.shape.ring_slots && id>=c.expert_offsets[25]){
                const int ns=c.expert_offsets[25];
                const int base=ns+((id-ns)/4)*4;
                if(base+4<=c.pool_blocks){
                    const int offset=(id-base)*20+col/2;
                    id=base+offset%4;col=2*(offset/4);
                }
            }
                lds.ready_task={{id,id<0?0:b.metadata()[id].expert,col},d};
            }
            __syncthreads();
            const auto ticket=lds.ready_task;
            if(ticket.task.block<0)break;
            task=ticket.task;
            down=ticket.down;
        } else if (take_up) {
            task = claim<kLinear1Tiles>(b, &c.linear1, shared_task);
            if (task.block < 0) {
                take_up = up_pending = false;
                continue;
            }
            if (warmup_left)
                --warmup_left;
            take_up = warmup_left != 0;
            down = false;
        } else {
            task = claim<kLinear2Tiles>(b, &c.linear2, shared_task);
            if (task.block < 0)
                break;
            take_up = up_pending && (!(args.shape.tokens==48 || args.shape.tokens==96 || args.shape.tokens==192) || ((assisted_down & 1) != 0));
            down = true;
        }
        if (down) {
            ++assisted_down;
            if (!linear2<Short>(b, task, storage, poll, epoch, ok, rows))
                return;
        } else {
            ++assisted_up;
            if (!linear1(b, task, storage, poll, ok, rows))
                return;
        }
    }
#else
#include "c600u_megamoe_expert_loop.cuh"
#endif
#if MEGAMOE_RETURN_SYSTEM_FENCE
    // Each wave drains its remote stores before the CTA contributes its
    // local completion. The controller publishes the peer epoch afterwards.
    __builtin_mxc_arrive_gvmcnt(0);
    __threadfence_system();
    __syncthreads();
#else
    finish_writes();
#endif
    mark<Phase::L2WritesDone>(b);
    // A poisoned epilogue has incomplete payload. Never let that CTA
    // contribute to the barrier that authorizes the peer ready flag.
    if (!block_ok(threadIdx.x != 0 || load_acquire(&c.error) == 0, ok))
        return;
    if (blockIdx.x == 0) {
        if(!await_peers(b.signal(args.shape.rank).input,epoch,poll,Failure::InputReady,16,ok))return;
        finish_exchange(b,epoch,poll,ok);
        return;
    }
    if (threadIdx.x == 0)
        arrive(&c.workers_returned);
#if MEGAMOE_MCTLASS_SHARED
    combine(b, epoch, poll, ok, shared_config);
#else
    combine(b, epoch, poll, ok);
#endif
}
__global__ void persistent_megamoe(KernelArgs args, SharedKernelArgs shared,const int* valid,const int64_t* placement,const uint8_t* q,const float* scale,uint8_t* q2){
    persistent_body<false>(args,shared,valid,placement,q,scale,q2);
}
namespace short_rows { namespace megamoe {
__global__ void persistent_megamoe(KernelArgs args, SharedKernelArgs shared,const int* valid,const int64_t* placement,const uint8_t* q,const float* scale,uint8_t* q2){
    persistent_body<true,true>(args,shared,valid,placement,q,scale,q2);
}
}}
namespace mid_rows { namespace megamoe {
__global__ void persistent_megamoe(KernelArgs args, SharedKernelArgs shared,const int* valid,const int64_t* placement,const uint8_t* q,const float* scale,uint8_t* q2){
    persistent_body<true,false>(args,shared,valid,placement,q,scale,q2);
}
}}
} // namespace megamoe

using namespace megamoe;

static bool valid_shape(const Problem& p) {
    return p.ranks >= 1 && p.ranks <= kMaxRanks && p.rank >= 0 && p.rank < p.ranks &&
        p.local_experts >= 1 && p.local_experts <= kMaxLocalExperts &&
        (!kCompactRoutes || p.ranks * p.local_experts <= kMaxCompactExperts) &&
        (!MEGAMOE_DEDUP_REMOTE_PULL || (p.ranks == kDedupRanks && p.local_experts == kDedupLocalExperts &&
                                      p.max_tokens <= kMaxDedupTokens)) &&
#if MEGAMOE_VERIFY_ROWS == 512
        p.max_tokens >= 1 && p.max_tokens <= 512 && p.tokens >= 0 && p.tokens <= p.max_tokens &&
#else
        p.max_tokens >= 1 && p.max_tokens <= kMaxTokens && p.tokens >= 0 && p.tokens <= p.max_tokens &&
#endif
        p.ring_slots >= 1 && p.ring_slots <= kMaxRingSlots &&
        p.ring_slots <= p.ranks * p.max_tokens * kTopK / kPoolBlockM + p.local_experts &&
        p.clamp > 0 && std::isfinite(p.clamp);
}

extern "C" int mm_persistent_debug_offsets(size_t* sizes) {
    sizes[0] = offsetof(Control, linear1);
    sizes[1] = offsetof(Control, linear2);
    sizes[2] = offsetof(Control, workers_returned);
    sizes[3] = offsetof(Control, workers_combined);
    sizes[4] = offsetof(Control, started);
    sizes[5] = offsetof(Control, pool_blocks);
    sizes[6] = offsetof(Control, error);
    return 0;
}

extern "C" int mm_fp8_shared_spare(const Problem* p,size_t* offset,size_t* capacity) {
    if(!p || !offset || !capacity || !valid_shape(*p) ||
#if MEGAMOE_VERIFY_ROWS == 512
       (kPoolBlockM!=48 && kPoolBlockM!=64) || (p->max_tokens!=192 && p->max_tokens!=512))
#else
       (kPoolBlockM!=48 && kPoolBlockM!=64) || p->max_tokens!=192)
#endif
        return -1;
    const WorkLayout layout(*p);
    // W13 and W2 use 2048 values and 64 exponent bytes for each 16x128 block.
    const size_t used=size_t(p->ring_slots)*(kPoolBlockM/16)*(kIntermediate/128)*2112;
    *offset=(layout.hidden+used+255)&~size_t(255);
    if(*offset>layout.route_weight) return -1;
    *capacity=layout.route_weight-*offset;
    return 0;
}
extern "C" int mm_persistent_layout(const Problem* shape, size_t* sizes) {
    if (!shape || !sizes || !valid_shape(*shape))
        return -1;
    sizes[0] = PeerLayout(*shape).bytes;
    sizes[1] = WorkLayout(*shape).bytes;
    sizes[2] = offsetof(Control, error);
    sizes[3] = offsetof(Control, pool_blocks);
    sizes[4] = sizeof(KernelArgs);
    const PeerLayout peer(*shape);
    sizes[5] = sizeof(PeerSignals) + peer.returned;
    sizes[6] = peer.bank_bytes;
    sizes[7] = WorkLayout(*shape).trace;
    sizes[8] = kPoolBlockM;
    sizes[9] = WorkLayout(*shape).shadow;
    sizes[10] = WorkLayout(*shape).sources;
#if MEGAMOE_AUDIT_FAULTS
    sizes[11] = offsetof(Control, audit_fault);
#else
    sizes[11] = 0;
#endif
    sizes[12] = offsetof(PeerSignals, returned);
    sizes[13] = offsetof(PeerSignals, consumed);
    sizes[14] = offsetof(Control, workers_returned);
    return 0;
}

extern "C" int mm_persistent_residency(int device, int requested, int* grid, int* limit) {
    if (!grid || !limit || requested < 1)
        return -1;
    int supported = 0, active = 0, multiprocessors = 0;
    auto rc = mcDeviceGetAttribute(&supported, mcDeviceAttributeCooperativeLaunch, device);
    if (rc != mcSuccess)
        return static_cast<int>(rc);
    if (!supported)
        return -2;
    rc = mcDeviceGetAttribute(&multiprocessors, mcDeviceAttributeMultiProcessorCount, device);
    if (rc != mcSuccess)
        return static_cast<int>(rc);
    rc = mcOccupancyMaxActiveBlocksPerMultiprocessor(
        &active, persistent_megamoe, kTileThreads, 0);
    if (rc != mcSuccess)
        return static_cast<int>(rc);
    int small=0;
    rc=mcOccupancyMaxActiveBlocksPerMultiprocessor(&small,short_rows::megamoe::persistent_megamoe,kTileThreads,0);
    if(rc!=mcSuccess || small<requested)return -3;
    *limit = active < small ? active : small;
    if (requested > active || multiprocessors <= kDispatchCtas / requested || multiprocessors > kMaxCtas / requested)
        return -3;
    *grid = multiprocessors * requested;
    return 0;
}

// The caller owns one workspace/peer arena and serializes all launches,
// including replay on other streams. A layout change requires a fresh arena.
extern "C" int mm_persistent_dispatch_ctas() {
    return kDispatchCtas;
}

extern "C" int mm_persistent_gateup_vector_weight() {
    return MEGAMOE_GATEUP_VECTOR_LDS;
}

extern "C" int mm_persistent_stage_major_weights() {
    return MEGAMOE_STAGE_MAJOR_WEIGHTS ? kStageK : 0;
}

extern "C" int mm_persistent_trace_columns() {
    return MEGAMOE_TRACE_PHASES ? static_cast<int>(Phase::Count) : 0;
}

extern "C" int mm_persistent_ring_capacity(const Problem* shape, int blocks) {
    if (!shape || !valid_shape(*shape) || blocks <= kDispatchCtas || blocks > kMaxCtas)
        return -1;
    const int pool_blocks = shape->ranks * shape->max_tokens * kTopK / kPoolBlockM + shape->local_experts;
    const int slots = live_ring_blocks(pool_blocks, blocks - kDispatchCtas);
#if MEGAMOE_EP16_M48_PROFILE && MEGAMOE_MCTLASS_SHARED
#if MEGAMOE_VERIFY_ROWS == 512
    if (shape->ranks == 16 && (shape->max_tokens == 192 || shape->max_tokens == 512) && pool_blocks >= 54)
#else
    if (shape->ranks == 16 && shape->max_tokens == 192 && pool_blocks >= 54)
#endif
        return 54;
#endif
    return slots <= kMaxRingSlots ? slots : -1;
}

extern "C" int mm_persistent_launch(const KernelArgs* src, int blocks, mcStream_t stream) {
#if MEGAMOE_MCTLASS_SHARED
    return -1;
#else
    if (!src || !valid_shape(src->shape) || blocks <= kDispatchCtas || blocks > kMaxCtas ||
        !src->work)
        return -1;
    if (src->shape.tokens && (!src->input || !src->output || !src->experts || !src->routing_weight))
        return -1;
    for (int i = 0; i < src->shape.ranks; ++i)
        if (!src->peers[i] || reinterpret_cast<uintptr_t>(src->peers[i]) % 16)
            return -1;
    for (const auto* w : {&src->gateup, &src->down})
        if (!w->weight || !w->scale || reinterpret_cast<uintptr_t>(w->weight) % 16 ||
            !w->expert_stride || !w->group_stride || !w->n_stride)
            return -1;
#if MEGAMOE_LONG_VECTOR_SCALES
    if (src->gateup.n_stride != 1 ||
        (reinterpret_cast<uintptr_t>(src->gateup.scale) | src->gateup.group_stride |
         src->gateup.expert_stride) % 4)
        return -1;
#endif
    if ((reinterpret_cast<uintptr_t>(src->input) | reinterpret_cast<uintptr_t>(src->work) |
         reinterpret_cast<uintptr_t>(src->output)) % 16)
        return -1;
    auto args = *src;
    void* params[] = {&args};
    return static_cast<int>(mcLaunchCooperativeKernel(
        reinterpret_cast<const void*>(persistent_megamoe),
        dim3(blocks), dim3(kTileThreads), params, 0, stream));
#endif
}

#if MEGAMOE_MCTLASS_SHARED


extern "C" int mm_persistent_shared_layout(const Problem* problem, int block_m, int slots,
                                           size_t* bytes, int count) {
    if (!problem || !valid_shape(*problem) || !bytes || count != 3 ||
        block_m < 1 || block_m > kTileM || slots < 1 || slots > ceil_div(problem->max_tokens, block_m))
        return -1;
    const SharedTasks tasks{problem->max_tokens, block_m, kSharedWidth / kTileN,
                            kHidden / kTileN, slots, kMaxCtas - kDispatchCtas};
    if (!tasks.valid())
        return -1;
#if MEGAMOE_MCTLASS_SHARED
    if (block_m != kTileM || slots != 1 || (!kMctlassDynamicRows && problem->tokens > kMctlassRows))
        return -1;
    const size_t rows = kMctlassDynamicRows || problem->max_tokens < kMctlassRows
        ? problem->max_tokens : kMctlassRows;
    const size_t state_bytes = kMctlassRowBlocks == 1
        ? sizeof(MctlassSharedState) + rows * kHidden * sizeof(__bf16)
        : size_t(mctlass_block_count(problem->max_tokens)) * kMctlassStateStride;
    bytes[2] = state_bytes + 2 * kMctlassSharedCtas * sizeof(unsigned);
#else
    const size_t rows = size_t(block_m) * slots;
    bytes[2] = sizeof(SharedRunState) + size_t(slots) * sizeof(SharedSlotState);
#endif
    bytes[0] = rows * kSharedWidth;
    bytes[1] = rows * (kSharedWidth / kFp8Group) * sizeof(float);
    return 0;
}

extern "C" int mm_persistent_shared_model_contract(int* values, int count) {
    if (!values || count != 8)
        return -1;
#if MEGAMOE_MCTLASS_SHARED
    constexpr int version = kMctlassDynamicRows ? 5 : (kMctlassRowBlocks == 1 ? 2 + MEGAMOE_MCTLASS_SEGMENTED : 4);
#else
    constexpr int version = 1;
#endif
    const int contract[]{version, kHidden, kIntermediate, kTopK, kSharedExperts,
                         kFp8Group, sizeof(SharedKernelArgs), kPoolBlockM};
    for (int i = 0; i < count; ++i)
        values[i] = contract[i];
    return 0;
}

#if MEGAMOE_MCTLASS_SHARED && MEGAMOE_MCTLASS_ROW_BLOCKS > 1
extern "C" int mm_persistent_shared_row_partition(size_t* values, int count) {
    if (!values || (count != 3 && count != 5))
        return -1;
    values[0] = kMctlassBlockRows;
    values[1] = kMctlassDynamicRows ? 0 : kMctlassRowBlocks;
    values[2] = kMctlassStateStride;
    if (count == 5) {
        values[3] = kMctlassWorkerGroups;
#if MEGAMOE_MCTLASS_COMBINE_HELP
        values[4] = 1;
#else
        values[4] = 0;
#endif
    }
    return 0;
}
#endif


static thread_local uint8_t* external_shared_result=nullptr;
static thread_local mcEvent_t shared_ready_event{};
extern "C" void bind_shared_ready_event(void* p) {
    shared_ready_event = reinterpret_cast<mcEvent_t>(p);
}

extern "C" void set_external_shared_result(void* p) {
    external_shared_result=static_cast<uint8_t*>(p);
}
template<bool SharedCopy>
__global__ void routed_prep_rows(const uint16_t* input,uint8_t* output,uint8_t* shared_q,float* shared_s){
    const int row=blockIdx.x;
    const auto* x=reinterpret_cast<const __bf16*>(input)+size_t(row)*kHidden;
    auto* q=output+size_t(row)*2*kHidden;

    constexpr int workers=512, waves=workers/64;
    static_assert(kHidden%(workers*2)==0);
    constexpr int count=kHidden/(workers*2);
    __shared__ float wave_peak[waves];
    unsigned cache[count];
    float row_peak=1.e-4f;
    #pragma unroll
    for(int n=0;n<count;++n){
        const unsigned word=reinterpret_cast<const unsigned*>(x)[n*workers+threadIdx.x];
        cache[n]=word;
        __bf16 v[2];__builtin_memcpy(v,&word,sizeof(word));
        row_peak=fmaxf(row_peak,fmaxf(fabsf(float(v[0])),fabsf(float(v[1]))));
    }
    for(int d=32;d;d>>=1)row_peak=fmaxf(row_peak,__shfl_xor_sync(__activemask(),row_peak,d,64));
    if(threadIdx.x%64==0)wave_peak[threadIdx.x/64]=row_peak;
    __syncthreads();
    float maximum=wave_peak[0];
    #pragma unroll
    for(int w=1;w<waves;++w)maximum=fmaxf(maximum,wave_peak[w]);
    const int row_exp=g32_exponent(maximum);
    #pragma unroll
    for(int n=0;n<count;++n){
        const int k=2*(n*workers+threadIdx.x);
        __bf16 v[2];__builtin_memcpy(v,&cache[n],sizeof(unsigned));
        float a=float(v[0]), b=float(v[1]);
        float peak = fmaxf(1.e-4f, fmaxf(fabsf(a), fabsf(b)));
        for (int delta = 1; delta < 16; delta *= 2)
            peak = fmaxf(peak, __shfl_xor_sync(__activemask(), peak, delta, 16));
        int exp = g32_exponent(peak);
        float inv = ldexpf(1.f, -exp);
        unsigned val = __maca_cvt_float2_to_fp8x2(make_float2(a*inv,b*inv),__MACA_SATFINITE,__MACA_E4M3);

        if constexpr(SharedCopy){
            *reinterpret_cast<uint16_t*>(shared_q+size_t(row)*kHidden+k)=uint16_t(val);
            if(k%32==0)shared_s[size_t(k/32)*gridDim.x+row]=__uint_as_float(unsigned(exp+127)<<23);
        }
        exp=row_exp;
        const float inverse_row=ldexpf(1.f,-row_exp);
        val=__maca_cvt_float2_to_fp8x2(make_float2(a*inverse_row,b*inverse_row),__MACA_SATFINITE,__MACA_E4M3);
        *reinterpret_cast<uint16_t*>(q+k) = uint16_t(val);
        // Retain the transport ABI. The former residual area carries only the exponent.
        if(k%32==0) q[kHidden+k/32]=uint8_t(exp+127);
    }
}

static thread_local const int* valid_rows_device=nullptr;
extern "C" void ep16_valid_rows(const int* v){valid_rows_device=v;}
static thread_local const int64_t* replica_map=nullptr;
static thread_local const void *bound_up=nullptr,*bound_down=nullptr,*scale_up=nullptr,*scale_down=nullptr;
extern "C" int bind_ep16_placement(const int64_t* map,int count,const void* u,const void* su,const void* d,const void* sd) {
    if(!map || count!=24 || !u || !su || !d || !sd || replica_map)return -1;
    replica_map=map;bound_up=u;bound_down=d;scale_up=su;scale_down=sd;return 0;
}
static thread_local const uint8_t* external_q=nullptr;
static thread_local const float* external_scale=nullptr;
#if MEGAMOE_VERIFY_ROWS == 16
extern "C" int mm_set_mhc_words41(const uint8_t* q,const float* scale) {
#else
extern "C" int mm_set_framework_pointers(const uint8_t* q,const float* scale) {
#endif
    if(!q || !scale || (reinterpret_cast<uintptr_t>(q)&15) || external_q)return -1;
    external_q=q;external_scale=scale;return 0;
}
static thread_local const void* prepared_input=nullptr;
static thread_local uint8_t* prepared_work=nullptr;
// External preparation preserves the existing rowwise routed-FP8 and K32
// shared-expert quantization contracts. The caller supplies the activation-ring
// bytes before publication on an ordered stream; this API launches no GPU work.
// Quantization is separate from input binding, so a caller can prepare two
// independent FP8 inputs once, or include source quantization in each replay.
// Output rows retain the existing transport ABI: 5120 E4M3 bytes, 160
// UE8M0 scale bytes, and a 10240-byte stride. Scales travel with the payload.
extern "C" int mm_quantize_external_fp8(int rows, const uint16_t* x,
        uint8_t* routed, uint8_t* shared_q, float* shared_s, mcStream_t stream) {
    if(rows <= 0 || !x || !routed || bool(shared_q) != bool(shared_s)) return -1;
    void* params[]={&x,&routed,&shared_q,&shared_s};
    const void* fn = shared_q ? reinterpret_cast<const void*>(routed_prep_rows<true>)
                             : reinterpret_cast<const void*>(routed_prep_rows<false>);
    return int(mcLaunchKernel(fn,dim3(rows),dim3(512),params,0,stream));
}
extern "C" int mm_external_fp8_layout(const Problem* shape, size_t* info, int count) {
    if (!shape || !info || count != 5 || shape->max_tokens <= 0) return -1;
    const WorkLayout layout(*shape);
    info[0] = layout.activation;
    info[1] = size_t(2) * kHidden;
    info[2] = kHidden;
    info[3] = kHidden / 32;
    info[4] = shape->max_tokens;
    return 0;
}
extern "C" int mm_bind_external_fp8(const Problem* shape, int rows,
                                    const uint16_t* bf16_route_input, uint8_t* work) {
    if (!shape || !bf16_route_input || !work || rows <= 0 ||
        rows > shape->max_tokens || rows > shape->ring_slots*kPoolBlockM ||
        prepared_input) return -1;
    prepared_input = bf16_route_input;
    prepared_work = work;
    return 0;
}
extern "C" int prepare_shared_and_routed(const Problem* shape,int rows,const uint16_t* x,
                                      uint8_t* work,uint8_t* shared_q,float* shared_s,mcStream_t stream){
    if(!shape || !x || !work || !shared_q || !shared_s || rows<=0 || rows>shape->max_tokens ||
       rows>shape->ring_slots*kPoolBlockM || prepared_input)return -1;
    const WorkLayout layout(*shape);
    auto* dst=work+layout.activation;
    void* params[]={&x,&dst,&shared_q,&shared_s};
    auto rc=mcLaunchKernel(reinterpret_cast<const void*>(routed_prep_rows<true>),dim3(rows),dim3(512),params,0,stream);
    if(rc==mcSuccess){prepared_input=x;prepared_work=work;}
    return int(rc);
}
extern "C" int mm_persistent_shared_launch(
    const KernelArgs* src, const SharedKernelArgs* opt, int blocks, mcStream_t stream) {
    size_t bytes[3];
    if (!src || !opt || blocks <= kDispatchCtas || blocks > kMaxCtas ||
        mm_persistent_shared_layout(&src->shape, opt->block_m, opt->slots, bytes, 3) ||
        !src->work || !opt->state || !opt->hidden || !opt->hidden_scales ||
        !std::isfinite(opt->routed_scale))
        return -1;
    if(src->down.group_stride!=5120 || src->down.expert_stride!=5120*72)return -1;
    if (src->shape.tokens) {
        if (!src->input || !src->output || !src->experts || !src->routing_weight)
            return -1;
        const auto input = reinterpret_cast<uintptr_t>(src->input);
        const auto output = reinterpret_cast<uintptr_t>(src->output);
        const size_t width = size_t(src->shape.tokens) * kHidden * sizeof(__bf16);
        if ((input > output ? input - output : output - input) < width)
            return -1;
    }
    for (int i = 0; i < src->shape.ranks; ++i)
        if (!src->peers[i] || reinterpret_cast<uintptr_t>(src->peers[i]) % 16)
            return -1;
    for (const auto* w : {&src->gateup, &src->down})
        if (!w->weight || !w->scale || reinterpret_cast<uintptr_t>(w->weight) % 16 ||
            !w->expert_stride || !w->group_stride || !w->n_stride)
            return -1;
    for (const auto* w : {&opt->gate_up, &opt->down})
        if (!w->weight || !w->scale || reinterpret_cast<uintptr_t>(w->weight) % 16 ||
            reinterpret_cast<uintptr_t>(w->scale) % alignof(float))
            return -1;
    if ((reinterpret_cast<uintptr_t>(src->input) | reinterpret_cast<uintptr_t>(src->work) |
         reinterpret_cast<uintptr_t>(src->output) | reinterpret_cast<uintptr_t>(opt->hidden)) % 16 ||
        reinterpret_cast<uintptr_t>(opt->state) % alignof(SharedRunState) ||
        reinterpret_cast<uintptr_t>(opt->hidden_scales) % alignof(float))
        return -1;
#if MEGAMOE_MCTLASS_SHARED
    if (blocks <= kDispatchCtas + kMctlassSharedCtas ||
        reinterpret_cast<uintptr_t>(opt->state) % alignof(MctlassSharedState))
        return -1;
#endif
    auto args = *src;
    auto shared = *opt;
    if (!external_shared_result) return -1;
    shared.hidden=external_shared_result;
    if(prepared_input){
        const bool match=prepared_input==args.input && prepared_work==args.work;
        prepared_input=nullptr;prepared_work=nullptr;
        if(!match)return -1;
    }else if(args.shape.tokens>0){
        if(args.shape.tokens>args.shape.ring_slots*kPoolBlockM)return -1;
        const WorkLayout layout(args.shape);
        auto* scratch=args.work+layout.activation;
        uint8_t* unused_q=nullptr;float* unused_s=nullptr;
        void* prep_args[]={&args.input,&scratch,&unused_q,&unused_s};
        auto rc=mcLaunchKernel(reinterpret_cast<const void*>(routed_prep_rows<false>),
                         dim3(args.shape.tokens),dim3(512),prep_args,0,stream);
        if(rc!=mcSuccess)return int(rc);
    }
    // Null event means shared work was enqueued on the caller stream.
    const int* bound=valid_rows_device; valid_rows_device=nullptr;
    const int64_t* placement=replica_map;replica_map=nullptr;
    if(!placement || bound_up!=args.gateup.weight || bound_down!=args.down.weight ||
       scale_up!=args.gateup.scale || scale_down!=args.down.scale)return -1;
    const uint8_t* q=external_q;const float* scale=external_scale;
    external_q=nullptr;external_scale=nullptr;
    if(!q||!scale)return -1;
    auto wait_rc = shared_ready_event ? mcStreamWaitEvent(stream, shared_ready_event, 0) : mcSuccess;
    if (wait_rc != mcSuccess) return int(wait_rc);
    auto* q2=opt->hidden;
    void* params[] = {&args, &shared,&bound,&placement,&q,&scale,&q2};
    if(args.shape.tokens<=16)
        return static_cast<int>(mcLaunchCooperativeKernel(
            reinterpret_cast<const void*>(short_rows::megamoe::persistent_megamoe),
            dim3(blocks),dim3(kTileThreads),params,0,stream));
    if(args.shape.tokens<=32)
        return static_cast<int>(mcLaunchCooperativeKernel(
            reinterpret_cast<const void*>(mid_rows::megamoe::persistent_megamoe),
            dim3(blocks),dim3(kTileThreads),params,0,stream));
    return static_cast<int>(mcLaunchCooperativeKernel(
        reinterpret_cast<const void*>(persistent_megamoe),
        dim3(blocks), dim3(kTileThreads), params, 0, stream));
}

#endif

extern "C" unsigned long long mm_persistent_timeout_cycles() {
    return MEGAMOE_TIMEOUT_CYCLES;
}

// Host-only description of the compiled model/layout. Query before allocation;
// runtime token count and clamp remain per-launch values.
extern "C" int mm_persistent_model_contract(int* output, int count) {
    if (!output || count != 16)
        return -1;
    const int values[16] = {1, kHidden, kIntermediate, kTopK, 1,
        MEGAMOE_STAGE_MAJOR_WEIGHTS ? kStageK : 0, MEGAMOE_GATEUP_VECTOR_LDS,
        kPoolBlockM, kTileN, kLinear2TileN, int(sizeof(KernelArgs)), kMaxRanks,
        kMaxLocalExperts, kDispatchCtas, 1, 32};
    for (int i = 0; i < 16; ++i)
        output[i] = values[i];
    return 0;
}

extern "C" int ep16_same_stream(){return 1;}

// A single dedicated fine-grained allocation per rank and band. Never export
// the torch allocator's pages. Export / import using the installed runtime ABI.
#if DS41_EP16_MX_RELAY
extern "C" int ep16_requires_mx_islands() { return 1; }
#endif
extern "C" int ep16_handle_bytes(){return sizeof(mcIpcMemHandle_t);}
extern "C" int ep16_export_ipc(void** ptr,size_t bytes,void* dst){
    auto err=mcExtMallocWithFlags(ptr,bytes,mcDeviceMallocFinegrained);
    if(err!=mcSuccess)return int(err);
    return int(mcIpcGetMemHandle(static_cast<mcIpcMemHandle_t*>(dst),*ptr));
}
extern "C" int ep16_import_ipc(void** ptr,const void* src){
    return int(mcIpcOpenMemHandle(ptr,*static_cast<const mcIpcMemHandle_t*>(src),mcIpcMemLazyEnablePeerAccess));
}

extern "C" int ep16_shared_16(){return 16;}
