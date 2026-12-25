#include <mcr/mc_runtime.h>
#include <cstdint>
#include <deep_gemm/impls/paged_mqa_logits.cuh>
// C600-U, xcore1600. The policy and MMA/epilogue primitives are provided
// by the installed DeepGEMM headers. Only valid FP32 scores are defined.
namespace ds41_index {
using namespace maca_tile;
using namespace maca_tile::kernels;
using Policy = Int8MqaPolicy;
struct Params {
    const int8_t* q;
    const int8_t* k;
    const float* w;
    const int* len;
    const int* pages;
    float* out;
    int rows, limit, npage, ps;
    int kstride, wstride, ostride;
};
struct Query {
    INT4 f[2][2];
    FLOAT4 weight[2];
};
struct Key {
    INT4 f[4][2];
    FLOAT4 s;
    __device__ __forceinline__ void read(const Params &a,int id,int lane) {
        const int qd=lane>>4,base=(lane&15)*4;
        // Each page is [64 x 128 INT8 keys][64 FP32 scales].
        const int8_t* p=a.k+int64_t(id)*a.kstride;
        #pragma unroll
        for (int n=0;n<4;n++) {
            #pragma unroll
            for(int g=0;g<2;g++)
                f[n][g]=*reinterpret_cast<const INT4*>(p+128*(base+n)+16*(qd+4*g));
        }
        FLOAT4 sc=FLOAT4{1.f,1.f,1.f,1.f};
        if(!qd) sc=*reinterpret_cast<const FLOAT4*>(p+8192+base*4);
        s=mqa_fold_kv_scale<Policy>(sc);
    }
};
__device__ __forceinline__ FLOAT4 compute(const Query &a,const Key &b) {
    FLOAT2 lo=FLOAT2{0.f,0.f},hi=FLOAT2{0.f,0.f};
    #pragma unroll
    for (int m=0;m<2;m++){
        INT4 acc[4];
        #pragma unroll
        for(int n=0;n<4;n++) {
            INT4 c={0,0,0,0};
            #pragma unroll
            for (int g=0;g<2;g++){
                #pragma unroll
                for(int i=0;i<4;i+=2)c=int8_ops::int8_mma_16x16x32(a.f[m][g][i],a.f[m][g][i+1],b.f[n][g][i],b.f[n][g][i+1],c);
            }
            acc[n]=c;
        }
        #pragma unroll
        for(int e=0;e<4;e++){
            FLOAT2 weight={a.weight[m][e],a.weight[m][e]};
            lo=builtin::pk_fma(mqa_relu_pair<Policy>(acc[0],acc[1],e),weight,lo);
            hi=builtin::pk_fma(mqa_relu_pair<Policy>(acc[2],acc[3],e),weight,hi);
        }
    }
    return reduce_and_scale<FLOAT4,false>(FLOAT4{lo[0],lo[1],hi[0],hi[1]},reinterpret_cast<const float*>(&b.s));
}
// One CTA covers W consecutive logical pages of a four-row group.
// Row order helps reuse, but unrelated page tables are valid as well.
template<int G,int W>
__global__ __launch_bounds__(W*64) void score(Params a) {
    static_assert(G==4 && W==4,"A four-query group and four waves");
    const int lane=threadIdx.x&63,wave=threadIdx.x>>6;
    const int first=blockIdx.y*G;
    const int start=blockIdx.x*W+wave,inc=gridDim.x*W;
    int len[G],high=0;
    #pragma unroll
    for(int i=0;i<G;i++){
        const int row=first+i;
        len[i]=row<a.rows?min(max(a.len[row],0),a.limit):0;
        high=max(high,len[i]);
    }
    if(blockIdx.x*W*64>=high)return;
    // Stage each Q once, then let all waves use the same swizzled tile.
    __shared__ INT4 scratch[G*256];
    __shared__ FLOAT4 wcache[G*8];
    const int u=threadIdx.x;
    #pragma unroll
    for(int j=0;j<G*256;j+=W*64){
        int idx=u+j;
        if(idx<G*256){
            int qr=min(first+idx/256,a.rows-1),row=(idx>>3)&31,c=idx&7;
            scratch[idx ^ (row&7)] = reinterpret_cast<const INT4*>(a.q+qr*4096)[row*8+c];
        }
    }
    if(u<8*G)wcache[u]=reinterpret_cast<const FLOAT4*>(a.w+min(first+u/8,a.rows-1)*a.wstride)[u&7];
    __syncthreads();
    auto dot=[&](const Key&kv,int i,int p){
            Query query;
            #pragma unroll
            for(int m=0;m<2;m++){
                int r=(lane&15)+16*m;
                #pragma unroll
                for(int g=0;g<2;g++)query.f[m][g]=scratch[i*256+r*8+(((lane>>4)+g*4)^(r&7))];
                query.weight[m]=wcache[i*8+m*4+(lane>>4)];
            }
            auto v=compute(query,kv);
            return v;
    };
    for(int p=start;p*64<high;p+=inc) {
        int id[G];
        #pragma unroll
        for(int i=0;i<G;i++){
            int q=(p*64<len[i])?a.pages[(first+i)*a.ps+p]:0;
            id[i]=q;
        }
        Key kv;
        const int col=p*64+(lane&15)*4;
        // Reuse a physical page only if all indices match and the id is valid.
        if(unsigned(id[0])<unsigned(a.npage)&&id[0]==id[1]&&id[0]==id[2]&&id[0]==id[3]){
            kv.read(a,id[0],lane);
            #pragma unroll 1
            for(int i=0;i<G;i++){
                auto v=dot(kv,i,p);
                if(lane<16&&col<len[i])
                    *reinterpret_cast<FLOAT4*>(a.out+int64_t(first+i)*a.ostride+col)=v;
            }
        }else{
            // On a split page, load a key once per run of matching ids.
            // Keep each query's original id and causal upper bound.
            int cached=-1;
            #pragma unroll 1
            for(int i=0;i<G;i++){
                if(p*64>=len[i])continue;
                int task=id[i];
                FLOAT4 v={0.f,0.f,0.f,0.f};
                if(unsigned(task)<unsigned(a.npage)){
                    if (cached != task) {
                        kv.read(a,task,lane);
                        cached=task;
                    }
                    v=dot(kv,i,p);
                }
                if(lane<16&&col<len[i])
                    *reinterpret_cast<FLOAT4*>(a.out+int64_t(first+i)*a.ostride+col)=v;
            }
        }
    }
}
extern "C" int launch(Params* p,int group,int waves,int stripes,mcStream_t stream) {
    if(!p||!p->q||!p->k||!p->w||!p->len||!p->pages||!p->out)return -1;
    if((uintptr_t(p->q)|uintptr_t(p->k)|uintptr_t(p->w)|uintptr_t(p->out))&15)return -1;
    if(p->rows<=0||p->rows>262140||p->limit>16777216||p->ps<=0||int64_t(p->ps)*p->rows>INT32_MAX||int64_t(p->wstride)*p->rows>INT32_MAX||p->npage<1||p->limit<1||p->ostride%4||p->ostride<p->limit||p->kstride<8448||p->kstride%16||
       p->wstride<32||p->wstride%4||int64_t(p->ps)*64<p->limit||stripes<1||stripes>65535)return -1;
    void* v[]={p};
    if(group!=4||waves!=4)return -2;
    return int(mcLaunchKernel(reinterpret_cast<const void*>(score<4,4>),
        dim3(stripes,(p->rows+3)/4),dim3(256),v,0,stream));
}
}
