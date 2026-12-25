// Respect the serving build's watchdog, as the large kernel does.
// The standalone small-kernel test still defaults to a short timeout.
#ifndef MEGAMOE_TIMEOUT_CYCLES
#define MEGAMOE_TIMEOUT_CYCLES 100000000ull
#endif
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

__device__ void finish_exchange(const Buffers& b, Counter epoch, const Poll& poll, int& ok) {
    const auto& p = b.args.shape;
    auto& c = b.control;
#if MEGAMOE_MCTLASS_SHARED && !MEGAMOE_MCTLASS_COMBINE_HELP
    const int workers = m16_combine_ctas() - kDispatchCtas;
#else
    const int workers = gridDim.x - 2;
#endif
#if MEGAMOE_MCTLASS_SHARED && !MEGAMOE_MCTLASS_SEGMENTED
    if (!block_wait(&c.workers_returned, gridDim.x - 2, poll, Failure::LocalReturned, ok))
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


// This protocol is selected from the common EP capacity, independently of local tokens.
__device__ __forceinline__ bool sparse_owner_inbox(const Problem& p) {
    return MEGAMOE_TILE_METADATA && use_peer_route_inbox(p) && p.ranks == 16 &&
           p.local_experts == 24 && p.max_tokens * kTopK < 2048;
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
            auto* received = reinterpret_cast<uint16_t*>(b.bank(dst, epoch) + b.peer.edges);
            __builtin_nontemporal_store(uint16_t(((int(expert) % 24) << 11) | edge),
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
    if(threadIdx.x<16)store_release(&b.signal(threadIdx.x).input[p.rank+16],epoch);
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
    return kPoolBlockM == 64 && shape.ranks == 16 && shape.max_tokens <= 192
        && shape.ring_slots >= kDispatchCtas;
}
#endif

__device__ __forceinline__ bool prepare_dispatch(const Buffers& b, Counter epoch, const Poll& poll, int& ok, int* expert_counts, int full_grid) {
    const auto& p = b.args.shape;
    auto& c = b.control;
    auto& local = b.signal(p.rank);
    mark<Phase::DispatchPrepBegin>(b);
    if (epoch > 2 && !await_peers(local.consumed, epoch - 2, poll, Failure::InputReuse, p.ranks, ok))
        return false;
    if (!publish_input(b, epoch, poll, ok, expert_counts) ||
        !await_peers(local.input+16, epoch, poll, Failure::InputReady, p.ranks, ok))
        return false;
    mark<Phase::PeersReady>(b);

    for (int slot = threadIdx.x; slot < max(32,p.ring_slots); slot += blockDim.x)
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
    const auto* packed_edges = reinterpret_cast<const uint16_t*>(inbox + b.peer.edges);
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
            if ((packet >> 11) >= 24 || (packet & 2047) >= stride)
                atomicCAS(&c.error, 0u, static_cast<Counter>(Failure::BadSource));
            else atomicAdd(expert_counts + (packet >> 11), 1);
        }
        __syncthreads();
        if (threadIdx.x < 24) {
            const int expert = int(threadIdx.x);
            const int own = expert_counts[expert];
            int position = 0;
            for (int peer = 0; peer < 24; ++peer) {
                const int other = expert_counts[peer];
                position += other>own || (other==own && peer<expert);
            }
            expert_counts[48 + expert] = position;
            expert_counts[24 + position] = own;
        }
    } else if(threadIdx.x < p.local_experts) {
        const int count=expert_count(b,threadIdx.x,epoch);
        expert_counts[threadIdx.x]=count;
        expert_counts[24+threadIdx.x]=count;
        expert_counts[48+threadIdx.x]=threadIdx.x;
    }
    __syncthreads();
    __shared__ int row_shift;
    // This image is used only for EP16, 24 experts/rank and capacity <=12.
    if(p.local_experts!=24 || p.max_tokens>12 || p.ranks!=16){
        if(!threadIdx.x)atomicCAS(poll.error,0u,static_cast<Counter>(Failure::BadSource));
        return false;
    }
    if (threadIdx.x<64) {
        const int i=threadIdx.x;
        const int rows=i<24?expert_counts[24+i]:0;
        const unsigned own=unsigned((rows+15)/16) | (unsigned((rows+31)/32)<<10) | (unsigned((rows+63)/64)<<20);
        const auto mask=__activemask();
        unsigned scan=own;
        #pragma unroll
        for(int s=1;s<=16;s*=2) {
            const unsigned prev=__shfl_sync(mask,scan,i>=s?i-s:0,64);
            if(i>=s)scan+=prev;
        }
        const unsigned totals=__shfl_sync(mask,scan,23,64);
        const int total16=int(totals&1023u);
        const int physical_capacity=p.ranks*p.max_tokens*kTopK/kPoolBlockM+p.local_experts;
        int shift=sparse && total16<=32 && total16<=physical_capacity && total16<=4*p.ring_slots ? 5 : 6;
        const int bits=10*(shift-4);
        const int blocks=(totals>>bits)&1023u;
        const int first=((scan-own)>>bits)&1023u;
        const int first16=(scan-own)&1023u;
        const bool compact=blocks>p.ring_slots && blocks<=32 && total16<=4*p.ring_slots;
        if(i==0){
            row_shift=shift;
            c.expert_offsets[p.local_experts]=blocks;
            c.pool_blocks=blocks;
            c.active_slots=compact ? 32:p.ring_slots;
            c.linear1=c.linear2=c.workers_returned=c.workers_combined=0;
            if(blocks>physical_capacity || (!bounded_m48_shape(p) &&
                    live_ring_blocks(blocks,full_grid-kDispatchCtas)>p.ring_slots))
                atomicCAS(&c.error,0u,static_cast<Counter>(Failure::RingCapacity));
        }
        if(i<24){
            c.expert_offsets[i]=first;
            expert_counts[24+i]=0;
            const int count=((own>>bits)&1023u);
            for(int k=0;k<count && first+k<physical_capacity;++k)
                b.metadata()[first+k].first_tile=compact?first16+(k<<(shift-4)):((first+k)%p.ring_slots)*4;
        }
    }
    __syncthreads();
    if (threadIdx.x < 24 && !__builtin_nontemporal_load(&c.error)) {
        const int e=threadIdx.x;
        const int pos=expert_counts[48+e];
        const int first=c.expert_offsets[pos];
        for(int block=first;block<c.expert_offsets[pos+1];++block) {
            b.metadata()[block].expert=e;
            b.metadata()[block].rows=min(expert_counts[e]-((block-first)<<row_shift),1<<row_shift);
        }
    }
    if (sparse && !__builtin_nontemporal_load(&c.error)) {

        // Each packet gets one output slot in its own expert's row range.
        // The original source rank and edge are retained for the fixed-order combine.
        for(int j=sender_lane;j<received;j+=blockDim.x/16) {
            const unsigned packet=packed_edges[src_rank*stride+j];
            const int expert=packet>>11;
            const int position=expert_counts[48+expert];
            const int ordinal=atomicAdd(expert_counts+24+expert,1);
            b.source[(c.expert_offsets[position]+(ordinal>>row_shift))*kPoolBlockM+(ordinal&((1<<row_shift)-1))]={src_rank,int(packet&2047)};
        }
    }
    if(!await_peers(local.input,epoch,poll,Failure::InputReady,16,ok))return false;
    finish_writes();
    if (threadIdx.x == 0)
        store_release(&c.started, epoch);
    __syncthreads();
    return block_ok(__builtin_nontemporal_load(&c.error) == 0, ok);
}

constexpr int kDispatchPrefix = 0;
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
    const int bound=c.active_slots;
    for(int block=id;block<total;++block) {
        if((block%(block<bound?8:int(kDispatchCtas)))==id){
            const int slot = block % c.active_slots;
            const int generation = block / c.active_slots;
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
                rows[threadIdx.x] = key;
                static_assert(sizeof(SourceKey)==sizeof(uintptr_t));
                // rows[] still owns the input key. The logical metadata entry is private
                // to this block until the controller resets the next dispatch epoch.
                uintptr_t address=0;
                if(key.rank>=0)
                    address=reinterpret_cast<uintptr_t>(b.bank(key.rank,epoch)+b.peer.returned)
                            +size_t(key.edge)*kHidden*sizeof(uint16_t);
                __builtin_memcpy(b.source+block*kPoolBlockM+threadIdx.x,&address,sizeof(address));

            }
#if MEGAMOE_DEDUP_REMOTE_PULL
            const bool has_cache_rows = __syncthreads_or(mode != CacheRow::Direct);
#else
            __syncthreads();
#endif

            constexpr int row_vectors = kHidden * sizeof(uint16_t) / sizeof(Vector128);
            auto* dest = reinterpret_cast<Vector128*>(b.activation + size_t(b.metadata()[block].first_tile)*40*1056);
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
                const auto* src=reinterpret_cast<const Vector128*>(
                    b.bank(key.rank^cross,epoch)+b.peer.input)
                    +(key.edge/kTopK+(cross?p.max_tokens:0))*336+vector_lane;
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
                const auto meta=(lane<10||lane==40) ? __builtin_nontemporal_load(
                    reinterpret_cast<const uint32_t*>(row_source+kHidden)+meta_index) : 0u;
                Vector128 fetched[5];
                #pragma unroll
                for(int i=0;i<5;++i)
                    fetched[i]=__builtin_nontemporal_load(reinterpret_cast<const Vector128*>(row_source)+lane+i*64);
                auto* tile_base=reinterpret_cast<uint8_t*>(dest)+size_t(row/16)*40*2112;
                if(lane==40)b.weight[slot*kPoolBlockM+row]=__uint_as_float(meta);
                const unsigned here=__shfl_sync(__activemask(),meta,lane/4,64);
                const unsigned sf=(here>>(8*(lane&3)))&255u;
                const unsigned next=__shfl_sync(__activemask(),sf,lane<39?lane+1:39,64);
                const unsigned delta=lane<39 ? 127u+sf-next : sf-4u;
                const unsigned pair=(delta&511u)|(__shfl_xor_sync(__activemask(),delta,1,64)<<16);
                if(lane<40 && !(lane&1))reinterpret_cast<uint32_t*>(tile_base+lane*2112+2048)[row%16]=pair;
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

union KernelStorage {
#if MEGAMOE_MCTLASS_SHARED
    __bf16 shared_quant[kTileM][kTileN];
#endif
    ShortGateupStorage short_gateup;
#if MEGAMOE_LONG_N256_A64
    LongGateupStorage long_gateup;
#endif
    ComputeStorage gemm;
#if MEGAMOE_EP16_M48_PROFILE
    GroupedGateupStorage grouped_gateup;
#endif
#if MEGAMOE_L2_N256 || MEGAMOE_L2_N192
    WideStorage wide;
#if MEGAMOE_SHORT_W2_N256
    ShortDownStorage short_down;
#endif
#endif
    int route_counts[96 + 4 * 24 * 64];
};
#if MEGAMOE_L2_N256 || MEGAMOE_L2_N192
#if MEGAMOE_LONG_N256_A64
static_assert(sizeof(KernelStorage) == sizeof(LongGateupStorage));
static_assert(sizeof(KernelStorage) <= sizeof(WideStorage) + 512);
#else
static_assert(sizeof(KernelStorage) == sizeof(WideStorage));
#endif
#else
static_assert(sizeof(KernelStorage) == sizeof(ComputeStorage));
#endif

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

union alignas(16) CompactLds {
    int route_counts[768];
    unsigned char compute[16384];
};
static_assert(sizeof(CompactLds)==16384);
template<int Tiles, bool Full=false>
__device__ __forceinline__ FragmentAccum<Tiles> project_fragment_tile(
    const uint16_t* input, Projection weight, int rows, int expert, int n, int lane, CompactLds& storage) {

    // Like the contiguous C600U grouped GEMM, allow the newer global loads
    // to stay outstanding while consuming an older fully issued set.
#if MEGAMOE_VERIFY_ROWS == 4
    if constexpr(Tiles<=2){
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
#else
    if constexpr(Tiles==1){
    const auto* wp=reinterpret_cast<const Vector128*>(weight.weight)
        +(size_t(expert)*80*18+n/128)*512+threadIdx.x;
    FragmentAccum<Tiles> acc{};
    unsigned units[Tiles];
    auto rebase=[&](int t, unsigned next) {
        const float factor=__uint_as_float(next);
        using F2=__NATIVE_VECTOR__(2,float);
        const F2 scale={factor,factor};
        for(int f=0;f<4;++f){
#endif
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
#if MEGAMOE_VERIFY_ROWS == 4
    if constexpr(Tiles<=1){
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
        for(int gu=0;gu<2;++gu){
            const Vector128 panels[2]={set[gu*2],set[gu*2+1]};
#else
    for(int stage=0;stage<kHidden/128;++stage){
            const Vector128 pg[4]={wp[stage*18432+0],wp[stage*18432+256],wp[stage*18432+9216],wp[stage*18432+9472]};

        Words a[Tiles][4]{};
        for(int t=0;t<Tiles;++t){
            const auto* data=reinterpret_cast<const uint8_t*>(input)+size_t(t)*40*2112;
            const auto* slab=data+stage*(16*128+16*sizeof(unsigned));
            const unsigned pair=reinterpret_cast<const unsigned*>(data+(stage&~1)*2112+2048)[source_row[t]];
            units[t]=(pair>>((stage&1)*16))<<23;
            __builtin_memcpy(a[t],__builtin_assume_aligned(slab+((lane/16)*16+source_row[t])*32,16),32);
        }
        const int col=(n/128)*64+(threadIdx.x/64)*16+lane%16;
        const auto* sp=weight.scale+(size_t(expert)*40+stage)*18432+col*16;
        const unsigned scale=reinterpret_cast<const unsigned*>(sp)[lane/16]+0x04040404u;
        #pragma unroll
        for(int gu=0;gu<2;++gu){
            const Vector128 panels[2]={pg[2*gu],pg[2*gu+1]};
#endif
            for(int part=0;part<2;++part){
                const int f=2*gu+part;

                    for(int g=0;g<4;++g){
                        // Each column carries its exact decode exponent.
#if MEGAMOE_VERIFY_ROWS == 4
                        const unsigned pair=column_exponents[g]>>(16*gu);
#else
                        const unsigned pair=__shfl_sync(__activemask(),scale,16*g+lane%16,64)>>(16*gu);
#endif
                        const auto b=decode_two_scales(panels[part][g],pair,part!=0);
                        for(int t=0;t<Tiles;++t)
                            acc.fragments[t][f]=__builtin_mxc_mma_16x16x32f8(b,a[t][g],acc.fragments[t][f]);
                    }

            }
#if MEGAMOE_VERIFY_ROWS == 4
            #pragma unroll
            for(int part=0;part<2;++part)
                for(int t=0;t<Tiles;++t)rebase(t,units[t],2*gu+part);
        }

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
#else
        }
        for(int t=0;t<Tiles;++t)rebase(t,units[t]);
    }
    __syncwarp();
#endif
    return acc;
    }else{
    constexpr int lookahead=1;
    constexpr int slots=lookahead+1;
    using Slab=Vector128[slots][2][4][64];
    static_assert(sizeof(Slab)<=sizeof(CompactLds));
    auto& staged=*reinterpret_cast<Slab*>(&storage);
    const int wave=threadIdx.x/64;
    auto pull=[&](int half){
        const size_t base=((size_t(expert)*80+half)*18+n/128)*512+wave*64;
        for(int part=0;part<2;++part)
            copy_b128_to_lds(&staged[half%slots][part][wave][lane],
                reinterpret_cast<uintptr_t>(reinterpret_cast<const Vector128*>(weight.weight)+base+part*256+lane),true);
    };
    for(int i=0;i<lookahead;++i)pull(i);
    FragmentAccum<Tiles> acc{};
    unsigned units[Tiles];
    auto rebase=[&](int t, unsigned next) {
        const float factor=__uint_as_float(next);
        using F2=__NATIVE_VECTOR__(2,float);
        const F2 scale={factor,factor};
        for(int f=0;f<4;++f){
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
    for(int stage=0;stage<kHidden/128;++stage){
        Words a[Tiles][4]{};
        for(int t=0;t<Tiles;++t){
            const auto* data=reinterpret_cast<const uint8_t*>(input)+size_t(t)*40*2112;
            const auto* slab=data+stage*(16*128+16*sizeof(unsigned));
            const unsigned pair=reinterpret_cast<const unsigned*>(data+(stage&~1)*2112+2048)[source_row[t]];
            units[t]=(pair>>((stage&1)*16))<<23;
            __builtin_memcpy(a[t],__builtin_assume_aligned(slab+((lane/16)*16+source_row[t])*32,16),32);
        }
        uint32_t column_exponents[4];
        const int group_column=((n/128)*64+(threadIdx.x/64)*16+lane%16)*4;
        const auto* src=weight.scale+(size_t(expert)*40+stage)*18432+group_column*4;
        __builtin_memcpy(column_exponents,__builtin_assume_aligned(src,16),16);
        #pragma unroll
        for(int g=0;g<4;++g) column_exponents[g]+=0x04040404u;
        for(int gu=0;gu<2;++gu){
            const int half=stage*2+gu;
            if(half+lookahead<80)pull(half+lookahead);
            asm volatile("":::"memory");
            if(lookahead==2 && half+2<80)__builtin_mxc_arrive_gvmcnt(4);
            else if(half+1<80)__builtin_mxc_arrive_gvmcnt(2);
            else __builtin_mxc_arrive_gvmcnt(0);
            __syncwarp();
            const int original_lane=lane;
            const Vector128 panels[2]={staged[half%slots][0][wave][original_lane],
                                       staged[half%slots][1][wave][original_lane]};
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
        }
        for(int t=0;t<Tiles;++t)rebase(t,units[t]);
    }
    __syncthreads();
    return acc;
    }
}

__device__ bool linear1(
    const Buffers& b, Task task, CompactLds& kernel_storage,
    const Poll& poll, int& ok, int& shared_rows) {
    if(task.n_tile%2) return true;
    const int slots = b.control.active_slots;
    const int slot = task.block % slots;
    const int generation = task.block / slots;
    auto& ring = b.ring[slot];
    if (!block_wait(&ring.l1_ready, generation + 1, poll, Failure::L1Ready, ok))
        return false;
    const int rows = rows_in_block(b, task.block, shared_rows);
    const auto* input=b.activation+size_t(b.metadata()[task.block].first_tile)*40*1056;
    const int column=task.n_tile*kTileN;
    const int lane=threadIdx.x%kWaveSize;
    auto& wave_peak = *reinterpret_cast<float (*)[2][4][16]>(&kernel_storage);
    auto calculate=[&](auto count,int skip) {
        if(skip) __syncthreads(); // protect peak before next W13 preload
        constexpr int T=decltype(count)::value;
        auto acc=project_fragment_tile<T,false>(input+skip*40*1056,b.args.gateup,rows-16*skip,task.expert,column,lane,kernel_storage);
        if (generation && !block_wait(&ring.l2_empty,generation*kLinear2Tiles,poll,Failure::L2Reuse,ok)) return false;
        for(int t=0;t<T;++t) {
            int row=(skip+t)*kTileM+lane%kTileM;
            const int r=lane%16, wave=threadIdx.x/64;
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
            if(lane<16)wave_peak[t&1][wave][r]=peak;
            __syncthreads();
            float max128=1.e-4f;
            #pragma unroll
            for(int j=0;j<4;++j)max128=fmaxf(max128,wave_peak[t&1][j][r]);
            const unsigned bits128=__float_as_uint(max128);
            const int exp=int(bits128>>23)-135+((bits128&0x7fffffu)>0x600000u);
            const float inv=__uint_as_float(unsigned(127-exp)<<23);
            uint32_t pair_out[2];
            #pragma unroll
            for(int part=0;part<2;++part){
                using Scaled4=float __attribute__((ext_vector_type(4)));
                const Scaled4 z={float(val[part].bf16[0])*inv,float(val[part].bf16[1])*inv,
                                 float(val[part].bf16[2])*inv,float(val[part].bf16[3])*inv};
                const uint32_t word=__builtin_mxc_cvt_pk4_f32tof8_cfg(z,
                    _MACA_FROUND_TO_NEAREST_EVEN,_MACA_DENORMAL_FLUSH_NONE,
                    _MACA_SRC_NO_MODIFIER,false,true);
                pair_out[part]=word;
            }
            const int group=(wave&1)*2+(lane>>5);
            const unsigned hi0=__shfl_xor_sync(__activemask(),pair_out[0],16,64);
            const unsigned hi1=__shfl_xor_sync(__activemask(),pair_out[1],16,64);
            if(valid && !(lane&16)){
                auto* block=reinterpret_cast<uint8_t*>(b.hidden)
                    +((size_t(b.metadata()[task.block].first_tile)+skip+t)*(kIntermediate/128)+column/128)*2112;
                uint32_t quad[4]={pair_out[0],hi0,pair_out[1],hi1};
                __builtin_memcpy(__builtin_assume_aligned(block+((group*16+r)*32+(wave>>1)*16),16),quad,16);
                if(!wave && lane<16)reinterpret_cast<uint32_t*>(block+2048)[r]=uint32_t(exp+123)<<23;
            }

        }
        return true;
    };
    const int pieces=(rows+15)/16;
    int piece=0;
    if(pieces>=2) {
        if(!calculate(std::integral_constant<int,2>{},0))return false;
        piece=2;
    }
    for(;piece<pieces;++piece)
        if(!calculate(std::integral_constant<int,1>{},piece))return false;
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

#if MEGAMOE_VERIFY_ROWS == 4
__attribute__((always_inline)) __device__ bool linear2(
#else
__device__ bool linear2(
#endif
    const Buffers& b, Task task, CompactLds& storage,
    const Poll& poll, Counter epoch, int& ok, int& shared_rows) {
    static_assert(kLinear2Tiles%2==0);
#if MEGAMOE_SHORT_W2_N256 || MEGAMOE_RETURN_SHADOW
#error incompatible tile configuration
#endif
    if(task.n_tile%1)return true;
    const int slots = b.control.active_slots;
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
#if MEGAMOE_VERIFY_ROWS == 4
    const int rows = __builtin_mxc_readfirstlane(int(rows_in_block(b, task.block, shared_rows)));
#else
    const int rows = rows_in_block(b, task.block, shared_rows);
#endif
    const auto* input = b.hidden + size_t(slot) * kPoolBlockM * kIntermediate;
#if MEGAMOE_L2_MASK_CACHE
    __shared__ Mask snapshot;
    const AwaitL2Stage ready{b, ring, generation, poll, snapshot};
#else
    const AwaitL2Stage ready{b, ring, generation, poll, ok};
#endif
    // Readers hold their slot until the last W2 epilogue releases it.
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
    const int lane=threadIdx.x%64;
#if MEGAMOE_VERIFY_ROWS == 4
    using Staged=uint64_t[32][kLinear2TileN/2];
    static_assert(sizeof(Staged)<=sizeof(CompactLds));
    auto& staged=*reinterpret_cast<Staged*>(&storage);
    const auto& w=b.args.down;
    unsigned tid=threadIdx.x;
    asm volatile("" : "+r"(tid));
    const int wave=__builtin_mxc_readfirstlane(tid/64),li=tid%64,sub=li/16;
    const int fixed_expert=__builtin_mxc_readfirstlane(int(task.expert));
    const int fixed_tile=__builtin_mxc_readfirstlane(int(task.n_tile));
    auto compute=[&](auto count,int skip) __attribute__((always_inline)) {
        constexpr int T=decltype(count)::value;
        const unsigned first_saved=__builtin_mxc_readfirstlane(unsigned(b.metadata()[task.block].first_tile));
        Accumulator accum[T][4]{};
        const int c=fixed_tile*128,br=wave*16+li%16;
        static_assert(kHidden==5120 && kIntermediate==2304 && sizeof(Vector128)==16);
        const auto* wp=reinterpret_cast<const Vector128*>(w.weight+
            ((unsigned(fixed_expert)*(kIntermediate/128))*kHidden+c+16*wave)*64)+li;
        for(int stage=0;stage<kIntermediate/128;++stage){
            const unsigned scales=reinterpret_cast<const uint32_t*>(w.scale)[((unsigned(fixed_expert)*18+stage)*4+sub)*1280+(c/256)*64+br]+0x04040404u;
            static_assert(kTileN==64 && kIntermediate==2304);
#else
    using Staged=uint64_t[16][kLinear2TileN/2];
    static_assert(sizeof(Staged)<=sizeof(CompactLds));
    auto& staged=*reinterpret_cast<Staged*>(&storage);
    const auto& w=b.args.down;
    const int wave=threadIdx.x/64,li=threadIdx.x%64,sub=li/16;
    auto compute=[&](auto count,int skip){
        constexpr int T=decltype(count)::value;
        const unsigned first_saved=b.metadata()[task.block].first_tile;
        Accumulator accum[T][4]{};
        const int c=task.n_tile*128,br=wave*16+li%16;
        static_assert(kHidden==5120 && kIntermediate==2304 && sizeof(Vector128)==16);
        const auto* wp=reinterpret_cast<const Vector128*>(w.weight+
            ((unsigned(task.expert)*(kIntermediate/128))*kHidden+c+16*wave)*64)+li;
        for(int stage=0;stage<kIntermediate/128;++stage){
            const auto* sp=w.scale+size_t(task.expert)*w.expert_stride
                           +(stage*4+sub)*w.group_stride+(c/256)*256+br*4;
            const unsigned scales=(*reinterpret_cast<const unsigned*>(sp))+0x04040404u;
            const Vector128 packed[4]={__builtin_nontemporal_load(wp+0+(stage)*20480),__builtin_nontemporal_load(wp+256+(stage)*20480),__builtin_nontemporal_load(wp+512+(stage)*20480),__builtin_nontemporal_load(wp+768+(stage)*20480)};
            static_assert(kTileN==64);
#endif
            Words a[T][4]{};
            uint32_t scale_bytes[T]{};
            // Only the final 16-row piece can contain padding.
            #pragma unroll
            for(int t=0;t<T;++t) {
                const int source_row=(t+1<T || (skip+t)*16+li%16<rows)?li%16:0;
                const auto* block=reinterpret_cast<const uint8_t*>(b.hidden)
#if MEGAMOE_VERIFY_ROWS == 4
                    +((first_saved+unsigned(skip+t))*18u+unsigned(stage))*2112u;

                const auto* origin=block+unsigned(sub*16+source_row)*32u;
                const auto x0=__builtin_mxc_ldg_b128((void*)origin,0,-1,true,true,false,false);
                const auto x1=__builtin_mxc_ldg_b128((void*)origin,16,-1,true,true,false,false);
                __builtin_memcpy(&a[t][0],&x0,16);
                __builtin_memcpy(&a[t][2],&x1,16);
                auto sw=a[t][1];a[t][1]=a[t][2];a[t][2]=sw;
                scale_bytes[t]=reinterpret_cast<const uint32_t*>(block+2048)[source_row];
            }

            Vector128 packed[4];
            if constexpr(T==1){
                #pragma unroll
                for(int u=0;u<4;++u)packed[u]=__builtin_nontemporal_load(wp+u*256+stage*20480);
            }
            asm volatile("":::"memory");
            static_assert(T==1 || T==2);Accumulator carry[T]{};
            auto consume=[&](int q){
#else
                    +((size_t(first_saved)+skip+t)*(kIntermediate/128)+stage)*2112;
                uint32_t in[2][4];
                const auto* origin=block+(sub*16+source_row)*32;
                #pragma unroll
                for(int j=0;j<2;++j) {
                    __builtin_memcpy(in[j],__builtin_assume_aligned(origin+j*16,16),16);
                    a[t][j]=Words{in[j][0],in[j][1]};
                    a[t][j+2]=Words{in[j][2],in[j][3]};
                }
                scale_bytes[t]=reinterpret_cast<const uint32_t*>(block+2048)[source_row];
            }

            #pragma unroll
            for(int q=0;q<4;++q){
                Accumulator sums[T]{};
                #pragma unroll
                for(int g=0;g<4;++g){
                    const unsigned pair=__shfl_sync(__activemask(),scales,16*g+li%16,64)>>(16*(q/2));
                    const auto weight=decode_two_scales(packed[q][g],pair,(q&1)!=0);
                    #pragma unroll
                    for(int t=0;t<T;++t)
                        sums[t]=__builtin_mxc_mma_16x16x32f8(weight,a[t][g],sums[t]);
                }
#endif
                #pragma unroll
                for(int t=0;t<T;++t){
                    const float sc128=__uint_as_float(scale_bytes[t]);
                    using F2=__NATIVE_VECTOR__(2,float);
                    const F2 factor{sc128,sc128};
                    const auto old=accum[t][q];
#if MEGAMOE_VERIFY_ROWS == 4
                    auto lo=__builtin_mxc_pk_fma_f32(__builtin_shufflevector(carry[t],carry[t],0,1),factor,
                                                    __builtin_shufflevector(old,old,0,1));
                    auto hi=__builtin_mxc_pk_fma_f32(__builtin_shufflevector(carry[t],carry[t],2,3),factor,
                                                    __builtin_shufflevector(old,old,2,3));
                    accum[t][q]=__builtin_shufflevector(lo,hi,0,1,2,3);
                }
            };
            #pragma unroll
            for(int q=0;q<4;++q){
                if constexpr(T>1){
                    if(q%2==0){
                        #pragma unroll
                        for(int x=0;x<2;++x)packed[q+x]=__builtin_nontemporal_load(wp+(q+x)*256+stage*20480);
                        asm volatile("":::"memory");
                    }
                }
                Accumulator sums[T]{};
{
const unsigned pair0=__shfl_sync(__activemask(),scales,0*16+li%16,64);
Words zz0=decode_two_scales(packed[q][0],pair0>>(16*(q>>1)),(q&1)!=0);
unsigned long long r0;__builtin_memcpy(&r0,&zz0,8);
const unsigned pair1=__shfl_sync(__activemask(),scales,1*16+li%16,64);
Words zz1=decode_two_scales(packed[q][1],pair1>>(16*(q>>1)),(q&1)!=0);
unsigned long long r1;__builtin_memcpy(&r1,&zz1,8);
const unsigned pair2=__shfl_sync(__activemask(),scales,2*16+li%16,64);
Words zz2=decode_two_scales(packed[q][2],pair2>>(16*(q>>1)),(q&1)!=0);
unsigned long long r2;__builtin_memcpy(&r2,&zz2,8);
const unsigned pair3=__shfl_sync(__activemask(),scales,3*16+li%16,64);
Words zz3=decode_two_scales(packed[q][3],pair3>>(16*(q>>1)),(q&1)!=0);
unsigned long long r3;__builtin_memcpy(&r3,&zz3,8);
asm volatile("" : "+r"(r0),"+r"(r1),"+r"(r2),"+r"(r3));
__builtin_memcpy(&zz0,&r0,8);
#pragma unroll
for(int t=0;t<T;++t)sums[t]=__builtin_mxc_mma_16x16x32f8(zz0,a[t][0],sums[t]);
__builtin_memcpy(&zz1,&r1,8);
#pragma unroll
for(int t=0;t<T;++t)sums[t]=__builtin_mxc_mma_16x16x32f8(zz1,a[t][1],sums[t]);
__builtin_memcpy(&zz2,&r2,8);
#pragma unroll
for(int t=0;t<T;++t)sums[t]=__builtin_mxc_mma_16x16x32f8(zz2,a[t][2],sums[t]);
__builtin_memcpy(&zz3,&r3,8);
#pragma unroll
for(int t=0;t<T;++t)sums[t]=__builtin_mxc_mma_16x16x32f8(zz3,a[t][3],sums[t]);
if constexpr(T==1){if(q>0) consume(q-1);}
}
                for(int k=0;k<T;++k)carry[k]=sums[k];
                if constexpr(T>1)consume(q);
            }
            if constexpr(T==1)consume(3);
#else
                    auto lo=__builtin_mxc_pk_fma_f32(__builtin_shufflevector(sums[t],sums[t],0,1),factor,
                                                    __builtin_shufflevector(old,old,0,1));
                    auto hi=__builtin_mxc_pk_fma_f32(__builtin_shufflevector(sums[t],sums[t],2,3),factor,
                                                    __builtin_shufflevector(old,old,2,3));
                    accum[t][q]=__builtin_shufflevector(lo,hi,0,1,2,3);
                }
            }
#endif
        }
    #pragma unroll
    for(int tile=0;tile<T;++tile){
        const int row=(skip+tile)*16+lane%16;
        if(row>=rows)continue;
        #pragma unroll
        for(int part=0;part<4;++part){
            PackedBf16 v;
            for(int j=0;j<4;++j)v.bf16[j]=static_cast<__bf16>(accum[tile][part][j]);
#if MEGAMOE_VERIFY_ROWS == 4
            reinterpret_cast<uint64_t*>(&staged)[tile*1024+(part*4+wave)*64+((part*4+wave)^lane)]=v.bits;
        }
    }
        __syncthreads();
    constexpr int groups=kLinear2TileN/4;
    for(int i=threadIdx.x;i<min(16*T,rows-16*skip)*groups;i+=blockDim.x){
#else
            reinterpret_cast<uint64_t*>(&staged)[((tile*4+part)*4+threadIdx.x/64)*64+lane]=v.bits;
        }
    }
        __syncthreads();
    constexpr int groups=kLinear2TileN/4;
    for(int i=threadIdx.x;i<min(16,rows-16*skip)*groups;i+=blockDim.x){
#endif
        const int row=16*skip+i/groups,vec=i%groups;
        uintptr_t address;
        __builtin_memcpy(&address,b.source+task.block*kPoolBlockM+row,sizeof(address));
        if(!address){
            atomicCAS(poll.error,0u,static_cast<Counter>(Failure::BadSource));
            continue;
        }
        auto* dst=reinterpret_cast<uint16_t*>(address);
#if MEGAMOE_VERIFY_ROWS == 4
        const int t=i/(16*groups),r=row%16,q=vec/8,w=(vec%8)/2,s=(vec%2)*2;
        const auto* base=reinterpret_cast<const uint64_t*>(&staged)+t*1024+(q*4+w)*64+s*16+((q*4+w)^r);
#else
        const int t=0,r=row%16,q=vec/8,w=(vec%8)/2,s=(vec%2)*2;
        const auto* base=reinterpret_cast<const uint64_t*>(&staged)+((t*4+q)*4+w)*64+s*16+r;
#endif
        uint64_t halves[2]={base[0],base[16]};
        Vector128 data; __builtin_memcpy(&data,halves,16);
        __builtin_nontemporal_store(data,reinterpret_cast<Vector128*>(dst+task.n_tile*128+vec*8));
    }
    if(16*(skip+T)<rows)__syncthreadshared();
        return true;
    };
#if MEGAMOE_VERIFY_ROWS == 4
    const int tiles=__builtin_mxc_readfirstlane(int((rows+15)/16));
    int skip=0;
    if(tiles>=2){
        if(!compute(std::integral_constant<int,2>{},0))return false;
        skip=2;
    }
#else
    const int tiles=(rows+15)/16;
    int skip=0;
#endif
    for(;skip<tiles;++skip)
        if(!compute(std::integral_constant<int,1>{},skip))return false;
    __syncthreads();
    if (!block_ok(__builtin_nontemporal_load(poll.error) == 0, ok))
        return false;
    mark<Phase::Linear2End>(b);
#if MEGAMOE_TRACE_PHASES && !MEGAMOE_TRACE_BOUNDARIES_ONLY
    if (timing && (kPoolBlockM > kTileM || kLinear2TileN > kTileN)) {
        auto* stamps = trace_row(b);
        stamps[static_cast<int>(Phase::L2TailTaskEnd)] = stamps[static_cast<int>(Phase::Linear2End)];
        stamps[static_cast<int>(Phase::L2TailReadyTicks)] = timing->ready;
        stamps[static_cast<int>(Phase::L2TailSupplyTicks)] = timing->supply;
        stamps[static_cast<int>(Phase::L2TailMmaTicks)] = timing->mma;
    }
#endif
    // The last LDS consumer has returned. The peer epilogue reads only
    // registers and logical source metadata, so the L2 slot can be reused.
    if (threadIdx.x == 0 && b.control.pool_blocks>slots)
        {__builtin_mxc_fence(__ATOMIC_RELEASE,"device"); atomicAdd(&ring.l2_empty,2u);}

    __syncthreads();
    return true;
}

template<bool Gate>
__device__ __forceinline__ void tiny_project(const Fp8Projection& w, const uint8_t* x, const float* scales,
    int panel, int rows, Accumulator (&out)[Gate?4:2]) {
    constexpr int K=Gate?5120:2304, N=Gate?4608:5120;
    const int lane=threadIdx.x%64, wave=threadIdx.x/64, r=lane%16, sub=lane/16;
    const int valid=r<rows?r:0;
    #pragma unroll 2
    for(int stage=0;stage<K/128;++stage){
        Words av[4];
        __builtin_memcpy(av,__builtin_assume_aligned(x+valid*K+stage*128+sub*32,16),32);
#if MEGAMOE_VERIFY_ROWS == 4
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
        uint8_t* q2,int rows,int panel,float clamp,CompactLds& scratch) {
    auto& maxima=*reinterpret_cast<float (*)[8][16]>(&scratch);
    const int lane=threadIdx.x%64,wave=threadIdx.x/64,r=lane%16,sub=lane/16;
    Accumulator accum[4]{};
    tiny_project<true>(shared.gate_up,x,scale,panel,rows,accum);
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
    if(r<rows) {
        float peak=1.e-4f;
        #pragma unroll
        for(int v=0;v<8;++v)peak=fmaxf(peak,maxima[v][r]);
        const unsigned ab=__float_as_uint(peak);
        const int exp=int(ab>>23)-135+((ab&0x7fffffu)>0x600000u);
        const float inv=__uint_as_float(unsigned(127-exp)<<23);
        if(threadIdx.x<16)shared.hidden_scales[panel*rows+r]=__uint_as_float(unsigned(127+exp)<<23);
        for(int p=0;p<2;++p) {
            using F4=float __attribute__((ext_vector_type(4)));
            F4 v={float(val[p].bf16[0])*inv,float(val[p].bf16[1])*inv,
                  float(val[p].bf16[2])*inv,float(val[p].bf16[3])*inv};
            const uint32_t word=__builtin_mxc_cvt_pk4_f32tof8_cfg(v,_MACA_FROUND_TO_NEAREST_EVEN,
                      _MACA_DENORMAL_FLUSH_NONE,_MACA_SRC_NO_MODIFIER,false,true);
            *reinterpret_cast<uint32_t*>(q2+r*2304+panel*128+p*64+wave*16+sub*4)=word;
        }
    }
}

__device__ __forceinline__ Counter* tiny_ready(const SharedKernelArgs& shared,int rows){
    return reinterpret_cast<Counter*>(shared.hidden_scales+18*rows);
}

__device__ __forceinline__ void tiny_down(const SharedKernelArgs& shared,const uint8_t* q2,int rows,int panel) {
    Accumulator accum[2]{};
    tiny_project<false>(shared.down,q2,shared.hidden_scales,panel,rows,accum);
    const int lane=threadIdx.x%64,wave=threadIdx.x/64,r=lane%16,sub=lane/16;
    if(r<rows) {
        for(int p=0;p<2;++p){
            PackedBf16 v;
            for(int j=0;j<4;++j)v.bf16[j]=static_cast<__bf16>(accum[p][j]);
            auto* y=reinterpret_cast<__bf16*>(shared.hidden)+r*5120+panel*128+p*64+wave*16+sub*4;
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
    if (!block_wait(tiny_ready(shared,p.tokens),40,poll,Failure::InputReady,ok))return;
    const auto* returned = reinterpret_cast<const __bf16*>(b.bank(p.rank, epoch) + b.peer.returned);
    const auto& signals = b.signal(p.rank);
    constexpr int chunks = ModelShape::combine_chunks;
    constexpr int width = ModelShape::combine_width;
    static_assert(width % kTileThreads == 0);
#if MEGAMOE_VECTOR_COMBINE == 2
    uint32_t acquired_owners = 0;
#endif
    static_assert(width==1024 && chunks==5 && kHidden==5120);
    constexpr int bundles=5;
    for(int ticket=blockIdx.x-2;ticket<p.tokens*bundles;ticket+=gridDim.x-2){
        mark<Phase::CombineWaitBegin,true>(b);
        const int token=ticket/bundles;
        const int left=(ticket%bundles)*1;
        const int end=min(5,left+1);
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
            if(expert>=0)
                ready=wait_count(signals.returned+expert/p.local_experts,epoch,poll,Failure::ReturnReady);
            const unsigned failed=unsigned(__ballot_sync(__activemask(),!ready));
            if(!lane)ok=failed?-1:int(mask);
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
                const auto* ptr=returned+size_t(token*6+route)*kHidden+col;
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
                const auto* src = returned + size_t(edge) * kHidden + col;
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
    if (!bounded_m48_shape(shape) || blocks <= b.control.active_slots)
        return false;
    return true;
}

__device__ __forceinline__ ReadyRingTask claim_ready_ring(
    const Buffers& b, const Poll& poll, ReadyRingTask& published) {
    if (threadIdx.x == 0) {
        const int slots = b.control.active_slots;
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
                    atomicCAS(&control.linear2, down, down + 2) == down) {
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
    CompactLds tiles;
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

__global__ void persistent_megamoe(KernelArgs args, SharedKernelArgs shared,const int* valid,const int64_t* placement,uint8_t* q2,const uint8_t* q,const float* scale) {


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
    __shared__ CompactLds storage;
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

    auto* counters=tiny_ready(shared,args.shape.tokens);
    if(blockIdx.x==0 && threadIdx.x==0){
        counters[0]=0;
        counters[1]=0;
        __threadfence();
    }
    if (blockIdx.x == 0 && !prepare_dispatch(b, epoch, poll, ok, storage.route_counts, gridDim.x)) return;
#if MEGAMOE_PARALLEL_INPUT_COPY
    const int senders=max(1,min(24,(int(args.shape.tokens)+3)/4));
    if (blockIdx.x > 0 && blockIdx.x <= senders) {
        // The controller opens the bank only after the previous consumers have acknowledged it.
        if (!block_wait(&b.control.input_copy_epoch, epoch, poll, Failure::InputReady, ok))
            return;

        const int me=args.shape.rank;
        const size_t plane=size_t(args.shape.max_tokens)*5376;
        uint8_t* local=b.bank(me,epoch)+b.peer.input;
        uint8_t* remote=b.bank(me^8,epoch)+b.peer.input+plane;
        const int tid=(blockIdx.x-1)*blockDim.x+threadIdx.x;
        const int lane=tid%64;
        for(int row=tid/64;row<b.live_rows;row+=senders*blockDim.x/64){
            int logical=lane<kTopK?int(args.experts[row*kTopK+lane]):-1;
            bool send=unsigned(logical)<384 && ((int(b.placement[logical])/24 ^ me)&8);
            const bool cross=__ballot_sync(__activemask(),send)!=0;
            const int offset=row*5376;
            #pragma unroll
            for(int i=lane;i<320;i+=64){
                const auto v=__builtin_nontemporal_load(reinterpret_cast<const Vector128*>(q)+row*320+i);
                __builtin_nontemporal_store(v,reinterpret_cast<Vector128*>(local+offset)+i);
                if(cross)__builtin_nontemporal_store(v,reinterpret_cast<Vector128*>(remote+offset)+i);
            }
            if(lane<kTopK){
                float w=args.routing_weight[row*kTopK+lane];
                reinterpret_cast<float*>(local+offset+5288)[lane]=w;
                if(cross)__builtin_nontemporal_store(w,reinterpret_cast<float*>(remote+offset+5288)+lane);
            }
#if MEGAMOE_VERIFY_ROWS == 4
            const unsigned sf=lane<40?(__float_as_uint(scale[lane*args.shape.tokens+row])&255u):0u;
#else
            const unsigned sf=lane<40?((__float_as_uint(scale[lane*args.shape.tokens+row])>>23)&255u):0u;
#endif
            const unsigned pair=sf|(__shfl_xor_sync(__activemask(),sf,1,64)<<8);
            const unsigned exp=pair|(__shfl_xor_sync(__activemask(),pair,2,64)<<16);
            if(lane<40&&!(lane&3)){
                reinterpret_cast<unsigned*>(local+offset+5120)[lane/4]=exp;
                if(cross)__builtin_nontemporal_store(exp,reinterpret_cast<unsigned*>(remote+offset+5120)+lane/4);
            }
        }
        // Only signal input_copies_done after every writer has released its stripe.
        __builtin_mxc_fence(__ATOMIC_RELEASE,"system");
        finish_writes();
        if (threadIdx.x == 0)
            arrive(&b.control.input_copies_done);
        if(blockIdx.x==1){
            if(!block_wait(&b.control.input_copies_done,senders,poll,Failure::InputReady,ok))return;
            if(threadIdx.x<16)store_release(&b.signal(threadIdx.x).input[me],epoch);
            __syncthreads();
            mark<Phase::InputPublished>(b);
        }
    }
#endif

    if(blockIdx.x>=8 && blockIdx.x<26) {
        tiny_gate(shared,q,scale,q2,args.shape.tokens,int(blockIdx.x)-8,args.shape.clamp,storage);
        finish_writes();
        if(!block_wait(&b.control.input_copy_epoch,epoch,poll,Failure::InputReady,ok))return;
        if(threadIdx.x==0)arrive(counters+1);
    }
    if(blockIdx.x>=8 && blockIdx.x<28) {
        if(!block_wait(&b.control.input_copy_epoch,epoch,poll,Failure::InputReady,ok))return;
        if(!block_wait(counters+1,18,poll,Failure::L1Ready,ok))return;
        #pragma unroll 1
        for(int j=int(blockIdx.x)-8;j<40;j+=20) tiny_down(shared,q2,args.shape.tokens,j);
    }
    if(!block_wait(&b.control.started,epoch,poll,Failure::InputReady,ok))return;

    if(blockIdx.x==0){
        if(pull_activation(b,epoch,poll,ok))finish_exchange(b,epoch,poll,ok);
        return;
    }
    if (!block_wait(&b.control.started, epoch, poll, Failure::InputReady, ok) ||
        !block_ok(__builtin_nontemporal_load(poll.error) == 0, ok))
        return;
    if (blockIdx.x < 8) {
        if(!pull_activation(b,epoch,poll,ok))return;
        if(blockIdx.x < 2)return;
    }

#if MEGAMOE_MCTLASS_SHARED
    int assisted_up = 0, assisted_down = 0;
#endif
    auto& c = b.control;
#if MEGAMOE_EP16_M48_PROFILE && MEGAMOE_MCTLASS_SHARED
    const bool ready_only = use_ready_ring(b);
    int warmup_left = l1_warmup(c.pool_blocks, routed_ctas() - kDispatchCtas);
    bool take_up = warmup_left != 0;
    bool up_pending = true;
    while (true) {
        Task task;
        bool down;
        if (ready_only) {
            const auto next = claim_ready_ring(b, poll, lds.ready_task);
            if (next.task.block == -1)
                break;
            if (next.task.block < 0)
                return;
            task = next.task;
            down = next.down;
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
            task = claim<kLinear2Tiles/2>(b, &c.linear2, shared_task); task.n_tile*=2;
            if (task.block < 0)
                break;
            take_up = up_pending;
            down = true;
        }
        if (down) {
            ++assisted_down;
            if (!linear2(b, task, storage, poll, epoch, ok, rows))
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
    if (threadIdx.x == 0)
        arrive(&c.workers_returned);
#if MEGAMOE_MCTLASS_SHARED
    combine(b, epoch, poll, ok, shared_config);
#else
    combine(b, epoch, poll, ok);
#endif
}
} // namespace megamoe

using namespace megamoe;

static bool valid_shape(const Problem& p) {
    return p.ranks >= 1 && p.ranks <= kMaxRanks && p.rank >= 0 && p.rank < p.ranks &&
        p.local_experts >= 1 && p.local_experts <= kMaxLocalExperts &&
        (!kCompactRoutes || p.ranks * p.local_experts <= kMaxCompactExperts) &&
        (!MEGAMOE_DEDUP_REMOTE_PULL || (p.ranks == kDedupRanks && p.local_experts == kDedupLocalExperts &&
                                      p.max_tokens <= kMaxDedupTokens)) &&
        p.max_tokens >= 1 && p.max_tokens <= kMaxTokens && p.tokens >= 0 && p.tokens <= p.max_tokens &&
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
       (kPoolBlockM!=48 && kPoolBlockM!=64) || p->max_tokens>192)
        return -1;
    const WorkLayout layout(*p);
    // W13 and W2 use 2048 values and 64 exponent bytes for each 16x128 block.
    const size_t used=size_t(p->ring_slots)*(kPoolBlockM/16)*(kIntermediate/128)*2112;
    *offset=(layout.hidden+used+255)&~size_t(255);
    if(*offset>layout.route_weight) return -1;
    *capacity=layout.route_weight-*offset;
    if(*capacity < size_t(p->max_tokens)*23200+6144 || layout.route_weight>layout.bytes)return -1;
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
    *limit = active;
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
    if(shape->ranks==16 && shape->local_experts==24){
        if(shape->max_tokens==8)return 7;
        if(shape->max_tokens==12)return 9;
        if(shape->max_tokens==24)return 22;
        if(shape->max_tokens>=48)return 46;
    }
#if MEGAMOE_EP16_M48_PROFILE && MEGAMOE_MCTLASS_SHARED
    if (shape->ranks == 16 && shape->max_tokens <= 192 && slots > 32)
        return 32;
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
#if MEGAMOE_VERIFY_ROWS == 4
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
    if(args.shape.tokens>16 || args.shape.tokens<1)return -1; auto* q2=opt->hidden;
    const int* bound=valid_rows_device; valid_rows_device=nullptr;
    const int64_t* placement=replica_map;replica_map=nullptr;
    if(!placement || bound_up!=args.gateup.weight || bound_down!=args.down.weight ||
       scale_up!=args.gateup.scale || scale_down!=args.down.scale)return -1;
    const uint8_t* q=external_q;const float* scale=external_scale;
    external_q=nullptr;external_scale=nullptr;
    if(!q||!scale)return -1;
    if(blocks<48 || !bounded_m48_shape(args.shape))return -1;
    void* params[]={&args,&shared,&bound,&placement,&q2,&q,&scale};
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

extern "C" int debug_offset(){return offsetof(Control,error);}

extern "C" int ep16_same_stream(){return 1;}

// A single dedicated fine-grained allocation per rank and band. Never export
// the torch allocator's pages. Export / import using the installed runtime ABI.
extern "C" int ep16_handle_bytes(){return sizeof(mcIpcMemHandle_t);}
extern "C" int ep16_export_ipc(void** ptr,size_t bytes,void* dst){
    auto err=mcExtMallocWithFlags(ptr,bytes,mcDeviceMallocFinegrained);
    if(err!=mcSuccess)return int(err);
    return int(mcIpcGetMemHandle(static_cast<mcIpcMemHandle_t*>(dst),*ptr));
}
extern "C" int ep16_import_ipc(void** ptr,const void* src){
    return int(mcIpcOpenMemHandle(ptr,*static_cast<const mcIpcMemHandle_t*>(src),mcIpcMemLazyEnablePeerAccess));
}
#if MEGAMOE_VERIFY_ROWS == 4

namespace megamoe {
struct Micro {const uint16_t* aa; uint16_t* hh; const float* route; const uint64_t* destinations; unsigned* error; const int* meta; Projection w; int nb; };

__device__ __forceinline__ bool iso_up(const Micro& m,CompactLds& storage,int ticket) {
    auto& kernel_storage=storage;
    const int slot=ticket/18;
    const Task task{slot,m.meta[slot*2],(ticket%18)*2};
    const int rows=m.meta[slot*2+1];
    const auto* input=m.aa+size_t((slot*4))*40*1056;
    const int column=task.n_tile*kTileN;
    const int lane=threadIdx.x%kWaveSize;
    auto& wave_peak = *reinterpret_cast<float (*)[2][4][16]>(&kernel_storage);
    auto calculate=[&](auto count,int skip) {
        if(skip) __syncthreads(); // protect peak before next W13 preload
        constexpr int T=decltype(count)::value;
        auto acc=project_fragment_tile<T,false>(input+skip*40*1056,m.w,rows-16*skip,task.expert,column,lane,kernel_storage);
        for(int t=0;t<T;++t) {
            int row=(skip+t)*kTileM+lane%kTileM;
            const int r=lane%16, wave=threadIdx.x/64;
            const bool valid=row<rows;
            const float weight=valid ? m.route[slot*kPoolBlockM+row]*1.5f : 0.f;
            PackedBf16 val[2];
            float peak=1.e-4f;
            #pragma unroll
            for(int part=0;part<2;++part){
                val[part].bits=weighted_swiglu(acc.fragments[t][part],acc.fragments[t][part+2],weight,10.f);
                #pragma unroll
                for(int i=0;i<4;++i) {
                    unsigned val16=unsigned(val[part].bits>>(16*i))&0x7fffu;
                    peak=__uint_as_float(__float_as_uint(peak)>(val16<<16)?__float_as_uint(peak):(val16<<16));
                }
            }
            #pragma unroll
            for(int delta=16;delta<=32;delta*=2)
                peak=fmaxf(peak,__shfl_xor_sync(__activemask(),peak,delta,64));
            if(lane<16)wave_peak[t&1][wave][r]=peak;
            __syncthreads();
            float max128=1.e-4f;
            #pragma unroll
            for(int j=0;j<4;++j)max128=fmaxf(max128,wave_peak[t&1][j][r]);
            const unsigned bits128=__float_as_uint(max128);
            const int exp=int(bits128>>23)-135+((bits128&0x7fffffu)>0x600000u);
            const float inv=__uint_as_float(unsigned(127-exp)<<23);
            uint32_t pair_out[2];
            #pragma unroll
            for(int part=0;part<2;++part){
                using Scaled4=float __attribute__((ext_vector_type(4)));
                const Scaled4 z={float(val[part].bf16[0])*inv,float(val[part].bf16[1])*inv,
                                 float(val[part].bf16[2])*inv,float(val[part].bf16[3])*inv};
                const uint32_t word=__builtin_mxc_cvt_pk4_f32tof8_cfg(z,
                    _MACA_FROUND_TO_NEAREST_EVEN,_MACA_DENORMAL_FLUSH_NONE,
                    _MACA_SRC_NO_MODIFIER,false,true);
                pair_out[part]=word;
            }
            const int group=(wave&1)*2+(lane>>5);
            const unsigned hi0=__shfl_xor_sync(__activemask(),pair_out[0],16,64);
            const unsigned hi1=__shfl_xor_sync(__activemask(),pair_out[1],16,64);
            if(valid && !(lane&16)){
                auto* block=reinterpret_cast<uint8_t*>(m.hh)
                    +((size_t((slot*4))+skip+t)*(kIntermediate/128)+column/128)*2112;
                uint32_t quad[4]={pair_out[0],hi0,pair_out[1],hi1};
                __builtin_memcpy(__builtin_assume_aligned(block+((group*16+r)*32+(wave>>1)*16),16),quad,16);
                if(!wave && lane<16)reinterpret_cast<uint32_t*>(block+2048)[r]=uint32_t(exp+123)<<23;
            }

        }
        return true;
    };
    const int pieces=(rows+15)/16;
    int piece=0;
    if(pieces>=2) {
        if(!calculate(std::integral_constant<int,2>{},0))return false;
        piece=2;
    }
    for(;piece<pieces;++piece)
        if(!calculate(std::integral_constant<int,1>{},piece))return false;

    return true;
}
__global__ void micro_up(Micro m) {
    __shared__ CompactLds storage;
    for(int i=blockIdx.x;i<m.nb*18;i+=gridDim.x){
        iso_up(m,storage,i);
        __syncthreads();
    }
}

__device__ __forceinline__ bool iso_down(const Micro& m,CompactLds& storage,int ticket) {
    auto& kernel_storage=storage;
    const int slot=ticket/20;
    const Task task{slot,m.meta[slot*2],(ticket%20)*2};
    const int rows=m.meta[slot*2+1];
    static_assert(kLinear2TileN==128 && kPoolRowTiles==4);
    const int lane=threadIdx.x%64;
    using Staged=uint64_t[32][kLinear2TileN/2];
    static_assert(sizeof(Staged)<=sizeof(CompactLds));
    auto& staged=*reinterpret_cast<Staged*>(&storage);
    const auto& w=m.w;
    unsigned tid=threadIdx.x;
    asm volatile("" : "+r"(tid));
    const int wave=__builtin_mxc_readfirstlane(tid/64),li=tid%64,sub=li/16;
    const int fixed_expert=__builtin_mxc_readfirstlane(int(task.expert));
    const int fixed_tile=__builtin_mxc_readfirstlane(int(task.n_tile));
    auto compute=[&](auto count,int skip) __attribute__((always_inline)) {
        constexpr int T=decltype(count)::value;
        const unsigned first_saved=__builtin_mxc_readfirstlane(unsigned((slot*4)));
        Accumulator accum[T][4]{};
        const int c=fixed_tile*128,br=wave*16+li%16;
        static_assert(kHidden==5120 && kIntermediate==2304 && sizeof(Vector128)==16);
        const auto* wp=reinterpret_cast<const Vector128*>(w.weight+
            ((unsigned(fixed_expert)*(kIntermediate/128))*kHidden+c+16*wave)*64)+li;
        for(int stage=0;stage<kIntermediate/128;++stage){
            const unsigned scales=reinterpret_cast<const uint32_t*>(w.scale)[((unsigned(fixed_expert)*18+stage)*4+sub)*1280+(c/256)*64+br]+0x04040404u;
            static_assert(kTileN==64 && kIntermediate==2304);
            Words a[T][4]{};
            uint32_t scale_bytes[T]{};
            // Only the final 16-row piece can contain padding.
            #pragma unroll
            for(int t=0;t<T;++t) {
                const int source_row=(t+1<T || (skip+t)*16+li%16<rows)?li%16:0;
                const auto* block=reinterpret_cast<const uint8_t*>(m.hh)
                    +((first_saved+unsigned(skip+t))*18u+unsigned(stage))*2112u;

                const auto* origin=block+unsigned(sub*16+source_row)*32u;
                const auto x0=__builtin_mxc_ldg_b128((void*)origin,0,-1,true,true,false,false);
                const auto x1=__builtin_mxc_ldg_b128((void*)origin,16,-1,true,true,false,false);
                __builtin_memcpy(&a[t][0],&x0,16);
                __builtin_memcpy(&a[t][2],&x1,16);
                auto sw=a[t][1];a[t][1]=a[t][2];a[t][2]=sw;
                scale_bytes[t]=reinterpret_cast<const uint32_t*>(block+2048)[source_row];
            }

            Vector128 packed[4];
            if constexpr(T==1){
                #pragma unroll
                for(int u=0;u<4;++u)packed[u]=__builtin_nontemporal_load(wp+u*256+stage*20480);
            }
            asm volatile("":::"memory");
            static_assert(T==1 || T==2);Accumulator carry[T]{};
            auto consume=[&](int q){
                #pragma unroll
                for(int t=0;t<T;++t){
                    const float sc128=__uint_as_float(scale_bytes[t]);
                    using F2=__NATIVE_VECTOR__(2,float);
                    const F2 factor{sc128,sc128};
                    const auto old=accum[t][q];
                    auto lo=__builtin_mxc_pk_fma_f32(__builtin_shufflevector(carry[t],carry[t],0,1),factor,
                                                    __builtin_shufflevector(old,old,0,1));
                    auto hi=__builtin_mxc_pk_fma_f32(__builtin_shufflevector(carry[t],carry[t],2,3),factor,
                                                    __builtin_shufflevector(old,old,2,3));
                    accum[t][q]=__builtin_shufflevector(lo,hi,0,1,2,3);
                }
            };
            #pragma unroll
            for(int q=0;q<4;++q){
                if constexpr(T>1){
                    if(q%2==0){
                        #pragma unroll
                        for(int x=0;x<2;++x)packed[q+x]=__builtin_nontemporal_load(wp+(q+x)*256+stage*20480);
                        asm volatile("":::"memory");
                    }
                }
                Accumulator sums[T]{};
{
const unsigned pair0=__shfl_sync(__activemask(),scales,0*16+li%16,64);
Words zz0=decode_two_scales(packed[q][0],pair0>>(16*(q>>1)),(q&1)!=0);
unsigned long long r0;__builtin_memcpy(&r0,&zz0,8);
const unsigned pair1=__shfl_sync(__activemask(),scales,1*16+li%16,64);
Words zz1=decode_two_scales(packed[q][1],pair1>>(16*(q>>1)),(q&1)!=0);
unsigned long long r1;__builtin_memcpy(&r1,&zz1,8);
const unsigned pair2=__shfl_sync(__activemask(),scales,2*16+li%16,64);
Words zz2=decode_two_scales(packed[q][2],pair2>>(16*(q>>1)),(q&1)!=0);
unsigned long long r2;__builtin_memcpy(&r2,&zz2,8);
const unsigned pair3=__shfl_sync(__activemask(),scales,3*16+li%16,64);
Words zz3=decode_two_scales(packed[q][3],pair3>>(16*(q>>1)),(q&1)!=0);
unsigned long long r3;__builtin_memcpy(&r3,&zz3,8);
asm volatile("" : "+r"(r0),"+r"(r1),"+r"(r2),"+r"(r3));
__builtin_memcpy(&zz0,&r0,8);
#pragma unroll
for(int t=0;t<T;++t)sums[t]=__builtin_mxc_mma_16x16x32f8(zz0,a[t][0],sums[t]);
__builtin_memcpy(&zz1,&r1,8);
#pragma unroll
for(int t=0;t<T;++t)sums[t]=__builtin_mxc_mma_16x16x32f8(zz1,a[t][1],sums[t]);
__builtin_memcpy(&zz2,&r2,8);
#pragma unroll
for(int t=0;t<T;++t)sums[t]=__builtin_mxc_mma_16x16x32f8(zz2,a[t][2],sums[t]);
__builtin_memcpy(&zz3,&r3,8);
#pragma unroll
for(int t=0;t<T;++t)sums[t]=__builtin_mxc_mma_16x16x32f8(zz3,a[t][3],sums[t]);
if constexpr(T==1){if(q>0) consume(q-1);}
}
                for(int k=0;k<T;++k)carry[k]=sums[k];
                if constexpr(T>1)consume(q);
            }
            if constexpr(T==1)consume(3);
        }
    #pragma unroll
    for(int tile=0;tile<T;++tile){
        const int row=(skip+tile)*16+lane%16;
        if(row>=rows)continue;
        #pragma unroll
        for(int part=0;part<4;++part){
            PackedBf16 v;
            for(int j=0;j<4;++j)v.bf16[j]=static_cast<__bf16>(accum[tile][part][j]);
            reinterpret_cast<uint64_t*>(&staged)[tile*1024+(part*4+wave)*64+((part*4+wave)^lane)]=v.bits;
        }
    }
        __syncthreads();
    constexpr int groups=kLinear2TileN/4;
    for(int i=threadIdx.x;i<min(16*T,rows-16*skip)*groups;i+=blockDim.x){
        const int row=16*skip+i/groups,vec=i%groups;
        uintptr_t address;
        __builtin_memcpy(&address,m.destinations+task.block*kPoolBlockM+row,sizeof(address));
        if(!address){
            atomicCAS(m.error,0u,static_cast<Counter>(Failure::BadSource));
            continue;
        }
        auto* dst=reinterpret_cast<uint16_t*>(address);
        const int t=i/(16*groups),r=row%16,q=vec/8,w=(vec%8)/2,s=(vec%2)*2;
        const auto* base=reinterpret_cast<const uint64_t*>(&staged)+t*1024+(q*4+w)*64+s*16+((q*4+w)^r);
        uint64_t halves[2]={base[0],base[16]};
        Vector128 data; __builtin_memcpy(&data,halves,16);
        __builtin_nontemporal_store(data,reinterpret_cast<Vector128*>(dst+task.n_tile*128+vec*8));
    }
    if(16*(skip+T)<rows)__syncthreadshared();
        return true;
    };
    const int tiles=__builtin_mxc_readfirstlane(int((rows+15)/16));
    int skip=0;
    if(tiles>=2){
        if(!compute(std::integral_constant<int,2>{},0))return false;
        skip=2;
    }
    for(;skip<tiles;++skip)
        if(!compute(std::integral_constant<int,1>{},skip))return false;
    __syncthreads();
    return true;
}
__global__ void micro_down(Micro m) {
    __shared__ CompactLds storage;
    for(int i=blockIdx.x;i<m.nb*20;i+=gridDim.x){
        iso_down(m,storage,i);
        __syncthreads();
    }
}

}
extern "C" int micro4(int up,int nb,int grid,const uint16_t* aa,uint16_t* hh,const float* route,
 const uint64_t* destinations,unsigned* error,const int* meta,const uint8_t* q,const uint8_t* s,mcStream_t stream){
    Projection w=up?Projection{q,s,160*4608,4608,1}:Projection{q,s,72*5120,5120,1};
    Micro m{aa,hh,route,destinations,error,meta,w,nb};
    void* p[]={&m};
    return int(mcLaunchKernel(up?(const void*)micro_up:(const void*)micro_down,dim3(grid?grid:nb*(up?18:20)),dim3(kTileThreads),p,0,stream));
}
#endif
