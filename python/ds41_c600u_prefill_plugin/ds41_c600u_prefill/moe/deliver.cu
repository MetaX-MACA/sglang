#include <cuda_runtime.h>
#include "deepseek_v4/silu_and_mul_masked_post_quant.cuh"
using namespace sglang;
struct alignas(16) Pack { bf16x2_t v[4]; };
__device__ __forceinline__ Pack act(Pack gate,Pack up) {
    Pack out;
    #pragma unroll
    for(int i=0;i<4;++i)
        out.v[i]=device::cast<bf16x2_t>(silu_and_mul<true>(to_bf16x2(gate.v[i]),to_bf16x2(up.v[i]),10.f));
    return out;
}

__global__ void pack_tail(const Pack* tail, Pack* tx, const int* ids, const int* mapping,int n,int rank){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*16)return;
    int row=i/16, slot=i%16, peer=slot/4, j=slot%4;
    Pack z={};
    if ((mapping[ids[row]]&3)==(rank&3)) {
        auto* q=tail+row*32+peer*8+j;
        z=act(q[0],q[4]);
    }
    tx[(peer*n+row)*4+j]=z;
}
__global__ void activate_join(const Pack* head,const Pack* rx, Pack* dest,const int* ids,const int* mp,int n) {
    const int t=threadIdx.x, base=blockIdx.x*8;
    const int row=base+(t>>5), j=t&31;
    if(row<n) {
        auto* q=head+row*64+j;
        dest[row*36+j]=act(q[0],q[32]);
    }
    if(t<32) {
        const int r=base+(t>>2), k=t&3;
        if(r<n) {
            const int owner=mp[ids[r]]&3;
            dest[r*36+32+k]=rx[(owner*n+r)*4+k];
        }
    }
}
extern "C" int act_exchange(int join,void* src,void* rx,void* dest,void* ids,void* mp,int n,int rank,void* stream){
    if(!join)pack_tail<<<(n*16+255)/256,256,0,(cudaStream_t)stream>>>((Pack*)src,(Pack*)dest,(int*)ids,(int*)mp,n,rank);
    else activate_join<<<(n+7)/8,256,0,(cudaStream_t)stream>>>((Pack*)src,(Pack*)rx,(Pack*)dest,(int*)ids,(int*)mp,n);
    return (int)cudaGetLastError();
}
