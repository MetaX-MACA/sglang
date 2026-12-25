#include <mcr/mc_runtime.h>
#include <cstdint>
using Word=__NATIVE_VECTOR__(2,uint64_t);
using BF4=__NATIVE_VECTOR__(8,__bf16);
union Pack { BF4 b; Word raw; };

__device__ __forceinline__ Pack plus(Pack a,Pack b) {
    Pack v;
    #pragma unroll
    for(int k=0;k<8;++k) v.b[k]=static_cast<__bf16>(float(a.b[k])+float(b.b[k]));
    return v;
}
template<bool tree>
__global__ void consume_ordered(const Word* __restrict__ rx,const int* codes,Word* out,int n,int block) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n/8)return;
    Pack sum;
    if(tree) {
        #pragma unroll
        for(int pair=0;pair<4;++pair){
            Pack a,b;
            a.raw=__builtin_nontemporal_load(rx+(pair*2)*n/8+i);
            b.raw=__builtin_nontemporal_load(rx+(pair*2+1)*n/8+i);
            Pack val=plus(a,b);
            sum=pair==0?val:plus(sum,val);
        }
    } else {
        int code=codes[i*8/block];
        sum.raw=__builtin_nontemporal_load(rx+(code&7)*n/8+i);
        #pragma unroll
        for(int j=1;j<8;++j) {
            Pack v;
            v.raw=__builtin_nontemporal_load(rx+((code>>(3*j))&7)*n/8+i);
            sum=plus(sum,v);
        }
    }
    out[i]=sum.raw;
}
extern "C" int ordered_read(const Word* rx,const int* codes,Word* out,int n,int block,int tree,mcStream_t stream){
    if(n%8 || (!tree && block%8)) return -1;
    const void* k=tree?reinterpret_cast<const void*>(consume_ordered<true>):reinterpret_cast<const void*>(consume_ordered<false>);
    void* args[]={&rx,&codes,&out,&n,&block};
    return int(mcLaunchKernel(k,dim3((n/8+255)/256),dim3(256),args,0,stream));
}
extern "C" int arena_alloc(void** ptr,size_t bytes,int kind) {
    unsigned flag=kind==1?(unsigned)mcDeviceMallocWriteCoherence:kind==2?(unsigned)mcDeviceMallocFinegrained:(unsigned)mcDeviceMallocDefault;
    return int(mcExtMallocWithFlags(ptr,bytes,flag));
}
