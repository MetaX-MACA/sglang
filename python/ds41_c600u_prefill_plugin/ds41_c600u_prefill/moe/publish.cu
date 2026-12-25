#include <mcr/mc_runtime.h>
#include <cstdint>

using FourBF = __NATIVE_VECTOR__(4, __bf16);
union BFWord {
    FourBF v;
    uint64_t u;
};

template<bool system_fence, int vectors>
__global__ void route_publish(const __bf16* __restrict__ routes, const __bf16* __restrict__ shared,
                              const uintptr_t* __restrict__ peers, int rank, int n) {
    constexpr int threads = 256;
    constexpr int block = threads * 4 * vectors;
    const int work = blockIdx.x;
    const int dst = ((work / 8) + rank) & 7;
    const int packet = work / 64 * 8 + work % 8;
    auto target = reinterpret_cast<uint64_t*>(peers[dst]) + rank * n / 4;
    #pragma unroll
    for (int v=0; v<vectors; ++v) {
        const int off = packet * block + (threadIdx.x + v * threads)*4;
        if (off < n) {
            const int input = dst*n+off;
            const int row = input/5120;
            const int col = input%5120;
            float accum[4]={0,0,0,0};
            #pragma unroll
            for (int e=0; e<6; ++e) {
                BFWord w;
                w.u = *reinterpret_cast<const uint64_t*>(routes+(row*6+e)*5120+col);
                #pragma unroll
                for (int j=0;j<4;++j) accum[j]+=float(w.v[j]);
            }
            BFWord sh, val;
            sh.u=*reinterpret_cast<const uint64_t*>(shared+input);
            #pragma unroll
            for (int j=0;j<4;++j) {
                __bf16 routed=static_cast<__bf16>(accum[j]*1.5f);
                val.v[j]=static_cast<__bf16>(float(routed)+float(sh.v[j]));
            }
            target[off/4]=val.u;
        }
    }
    if (system_fence) __threadfence_system();
}

namespace wide {
using Word = __NATIVE_VECTOR__(4,unsigned int);
using EightBF = __NATIVE_VECTOR__(8, __bf16);
union BFWord {
    EightBF v;
    Word u;
};

template<bool system_fence, int vectors>
__global__ void route_publish(const __bf16* __restrict__ routes, const __bf16* __restrict__ shared,
                              const uintptr_t* __restrict__ peers, int rank, int n) {
    constexpr int threads = 256;
    constexpr int block = threads * 8 * vectors;
    const int work = blockIdx.x;
    const int dst = ((work / 8) + rank) & 7;
    const int packet = work / 64 * 8 + work % 8;
    auto target = reinterpret_cast<Word*>(peers[dst]) + rank * n / 8;
    #pragma unroll
    for (int v=0; v<vectors; ++v) {
        const int off = packet * block + (threadIdx.x + v * threads)*8;
        if (off < n) {
            const int input = dst*n+off;
            const int row = input/5120;
            const int col = input%5120;
            float accum[8]={};
            #pragma unroll
            for (int e=0; e<6; ++e) {
                BFWord w;
                w.u = *reinterpret_cast<const Word*>(routes+(row*6+e)*5120+col);
                #pragma unroll
                for (int j=0;j<8;++j) accum[j]+=float(w.v[j]);
            }
            BFWord sh, val;
            sh.u=*reinterpret_cast<const Word*>(shared+input);
            #pragma unroll
            for (int j=0;j<8;++j) {
                __bf16 routed=static_cast<__bf16>(accum[j]*1.5f);
                val.v[j]=static_cast<__bf16>(float(routed)+float(sh.v[j]));
            }
            target[off/8]=val.u;
        }
    }
    if (system_fence) __threadfence_system();
}

}
extern "C" int publish_fp4_moe(const __bf16* routes,const __bf16* shared,const uintptr_t* peers,
                           int rank,int count,int config,mcStream_t stream) {
    int vec = (config & 2) ? 2:1;
    const int t = 256*(config==2 ? 8:4)*vec;
    dim3 grid(64*((count+t*8-1)/(t*8)));
    void* args[] = {&routes,&shared,&peers,&rank,&count};
    const void* kernel=nullptr;
    switch(config) {
        case 0: kernel=reinterpret_cast<const void*>(route_publish<false,1>); break;
        case 1: kernel=reinterpret_cast<const void*>(route_publish<true,1>); break;
        case 2: kernel=reinterpret_cast<const void*>(wide::route_publish<false,2>); break;
        case 3: kernel=reinterpret_cast<const void*>(route_publish<true,2>); break;
        default:return -1;
    }
    return static_cast<int>(mcLaunchKernel(kernel,grid,dim3(256),args,0,stream));
}

#if defined(DS41_PREFILL_MX_RELAY) && DS41_PREFILL_MX_RELAY
// Units are 128-bit words. Each source contributes exactly once to each mailbox.
#include <vector>
namespace shard8 {
using Vec=__NATIVE_VECTOR__(4,unsigned int);
using B=__NATIVE_VECTOR__(8,__bf16);
union U {Vec v; B b;};
struct Task{
    Vec *to;
    Vec *staged;
    int input;
    int length;
};
static inline int rank_of(int phys){return phys^((phys>>1)&1);}
static inline int tiles(int rows){return rows*640;}
static inline bool three_rounds(int n, int capacity){
    // The two-round plan needs 9.5 slices. The staggered plan uses eight
    // slices and balances the link traffic better for messages >= 40 MiB.
    return n >= tiles(4096) || 19*n > 16*capacity;
}
struct Plan{
    std::vector<Task> first,second,last;
};
static inline Plan schedule(int r,int n,const std::vector<Vec*>& data,int capacity,const int* physical){
    // n = words per rank. Quarter chunks are exact for every integral row.
    const int step=n/4;
    // The first 8*n words form the final inbox. Use its tail for short messages.
    // For long messages alternate the local and buddy slots.
    // Only their final writes are delayed. Each phase still uses all links.
    const bool compact=three_rounds(n,capacity);
    Plan p;
    int perm[8], inverse[8];
    for(int i=0;i<8;i++){
        perm[i]=physical?physical[i]:rank_of(i);
        inverse[perm[i]]=i;
    }
    auto link=[&](int mask){return inverse[perm[r]^mask];};
    const int buddy=link(1);
    auto staged=[&](int rx,int slot)->Vec* {
        if(!compact)return data[rx]+8*n+slot*step;
        const int writer=(slot&1) ? rx : inverse[perm[rx]^1];
        return data[rx]+writer*n+(slot/2)*step;
    };
    auto add=[&](std::vector<Task>& l, int dest,int q, int rx,int writer, int stage=-1) {
        Vec* target=stage>=0?staged(rx,stage):data[rx]+writer*n+q*step;
        l.push_back({target,nullptr,dest*n+q*step,step});
    };
    if(compact){
        // Each of the three rounds carries two quarters per MX1 and two
        // quarters over the shared PIX path. MX2 carries 3, 4, 3 quarters.
        // PIX q0 uses the relay's buddy[0:3] until round 2 completes.
        // PIX q1 uses self[0:3]. In round 3 the same lane forwards a word
        // then replaces it with its local result, with no cross-block alias.
        for(int j=0;j<3;++j){
            const int a=link(2*j+2), c=link(2*j+3);
            add(p.first,a,0,a,r);
            add(p.first,c,0,buddy,r,2*j);
            add(p.first,a,1,a,r);
            if(j<2)add(p.first,c,2,c,r);
            p.second.push_back({data[a]+buddy*n,staged(r,2*j),0,step});
            add(p.second,c,1,buddy,r,2*j+1);
            add(p.second,a,2,a,r);
            if(j==2)add(p.second,c,2,c,r);
            if(j==0)add(p.second,c,3,c,r);
            if(j==1)add(p.second,buddy,3,buddy,r);
            if(j==2)add(p.second,r,3,r,r);
            p.last.push_back({data[a]+buddy*n+step,staged(r,2*j+1),r*n+j*step,step});
            add(p.last,buddy,j,buddy,r);
            add(p.last,a,3,a,r);
            if(j>0)add(p.last,c,3,c,r);
        }
        return p;
    }
    // Phase 1: directly write 3/4 of each MX1, 1/4 of each PIX.
    // The MX2 buddy stages the first half of every PIX block.
    for(int j=0;j<3;++j){
        int a=link(2*j+2), c=link(2*j+3);
        add(p.first,a,0,a,r);
        add(p.first,c,0,buddy,r,2*j);
        add(p.first,link((j+1)%3*2+2),1,link((j+1)%3*2+2),r);
        add(p.first,c,2,c,r);
        add(p.first,c,1,buddy,r,2*j+1);
        add(p.first,link((j+2)%3*2+2),2,link((j+2)%3*2+2),r);
        if(j<2)add(p.first,r,j,r,r);
    }
    // Phase 2: forward the buddy's half via the three MX1 links while the
    // direct senders populate the other disjoint pieces of the mailbox.
    for(int j=0;j<3;++j){
        int a=link(2*j+2), c=link(2*j+3);
        p.second.push_back({data[a]+(buddy)*n,staged(r,2*j),0,step});
        add(p.second,buddy,j,buddy,r);
        add(p.second,c,3,c,r);
        add(p.second,a,3,a,r);
        p.second.push_back({data[a]+(buddy)*n+step,staged(r,2*j+1),0,step});
        if(j<2)add(p.second,r,j+2,r,r);else add(p.second,buddy,3,buddy,r);
    }
    return p;
}
template<int Width,bool RestoreSelf>
__global__ void post(const Vec* __restrict__ routes,const Vec* __restrict__ shared,
                     const Task* __restrict__ jobs,int n_jobs,int stripe) {
    int block=blockIdx.x;
    int task=(block/stripe)%n_jobs;
    int packet=(block/(stripe*n_jobs))*stripe+(block%stripe);
    const Task job=jobs[task];
    #pragma unroll
    for(int u=0;u<Width;u++){
        const int idx=packet*256*Width+u*256+threadIdx.x;
        if(idx>=job.length)continue;
        U v;
        Vec* target=job.to;
        if constexpr(RestoreSelf){
            if(job.staged){
                const Vec forwarded=__builtin_nontemporal_load(job.staged+idx);
                __builtin_nontemporal_store(forwarded,job.to+idx);
                target=job.staged;
            }
        }
        if(!RestoreSelf && job.staged) v.v=__builtin_nontemporal_load(job.staged+idx);
        else {
            const int off=job.input+idx;
            const int row=off/640;
            const int col=off%640;
            float acc[8]={};
            #pragma unroll
            for(int route=0;route<6;++route){
                U x;x.v=routes[(row*6+route)*640+col];
                #pragma unroll
                for(int j=0;j<8;++j)acc[j]+=float(x.b[j]);
            }
            U sh;sh.v=shared[off];
            #pragma unroll
            for(int j=0;j<8;++j){
                __bf16 r=static_cast<__bf16>(acc[j]*1.5f);
                v.b[j]=static_cast<__bf16>(float(r)+float(sh.b[j]));
            }
        }
        __builtin_nontemporal_store(v.v,target+idx);
    }
    __builtin_mxc_fence(__ATOMIC_RELEASE,"device");
}
// Run in the same stream after each completed producer grid.
static __global__ void flush_writes(){
    __threadfence_system();
}
template<int V,bool F>
static inline int dispatch(mcStream_t stream,const Vec* routes,const Vec* sh,const Task* jobs,int count,int n,int stripe){
    const int np=(n/4+256*V*stripe-1)/(256*V*stripe);
    // Report the result of these launches. A prior allocation failure recorded
    // in the calling thread must not be attributed to this exchange.
    void* args[] = {&routes, &sh, &jobs, &count, &stripe};
    const auto status = mcLaunchKernel(reinterpret_cast<const void*>(post<V,F>),
        dim3(count*np*stripe), dim3(256), args, 0, stream);
    if (status != mcSuccess) return static_cast<int>(status);
    return static_cast<int>(mcLaunchKernel(reinterpret_cast<const void*>(flush_writes),
        dim3(1), dim3(1), nullptr, 0, stream));
}
}

#include <cstring>
namespace shard8 {
static_assert(sizeof(Task)==24);
static constexpr int total_tasks=38;
// At most 32 input quarters plus six forwards. The three-round
// schedule pairs three forwards with self writes. No hot-path allocation.
extern "C" int plan_bytes() { return sizeof(Task)*total_tasks; }
extern "C" int fill_inbox_plan(int rank,int rows,int capacity,const int* phys,
                                 const uintptr_t* recv,Task* out) {
    if(!phys || !recv || !out || rank<0 || rank>=8 || rows<1 ||
       rows>capacity || capacity>6144)return -1;
    std::vector<Vec*> boxes(8);
    unsigned mask=0;
    for(int i=0;i<8;i++){
        if(phys[i]<0 || phys[i]>=8 || !recv[i] || recv[i]%16 || (mask>>phys[i]&1))return -2;
        mask|=1u<<phys[i];
        boxes[i]=reinterpret_cast<Vec*>(recv[i]);
    }
    auto p=schedule(rank,tiles(rows),boxes,tiles(capacity),phys);
    const bool compact=three_rounds(tiles(rows),tiles(capacity));
    if(p.first.size()!=(compact?11:20) || p.second.size()!=(compact?13:18)
       || p.last.size()!=(compact?11:0))return -3;
    for(const auto& list:{&p.first,&p.second,&p.last}){
        if(!list->empty())std::memcpy(out,list->data(),sizeof(Task)*list->size());
        out+=list->size();
    }
    return compact ? 3 : 2;
}
extern "C" int relay_inbox_step(int phase,int rows,int passes,const Vec* x,const Vec* sh,
                                 const Task* plan,int stripe,mcStream_t stream) {
    if((passes!=2 && passes!=3) || phase<0 || phase>=passes || rows<1 || rows>6144
       || stripe<1 || stripe>64 || !x || !sh || !plan)return -1;
    constexpr int long_offsets[]={0,11,24,35};
    constexpr int short_offsets[]={0,20,total_tasks};
    const auto* offsets=passes==3?long_offsets:short_offsets;
    const int start=offsets[phase], end=offsets[phase+1];
    if(phase==2)
        return dispatch<2,true>(stream,x,sh,plan+start,end-start,tiles(rows),stripe);
    return dispatch<2,false>(stream,x,sh,plan+start,end-start,tiles(rows),stripe);
}
} // namespace shard8
#endif
